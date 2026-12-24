"""Handing out questions, taking answers and approving rounds.

Each function is one database transaction. The caller passes the connection.
"""

import random
from typing import LiteralString

from api.db import Connection, Row, one
from api.rules import CHECK_EVERY, MOST, NEED, decide, fuller, trusted
from brain.answers import is_near_miss, is_right
from worker import queue

HANDOUT_LOCK = 7002
MOST_HELD = 60  # by one network at once. A full classroom fits.


class Refused(Exception):
    """Something the visitor or I tried isn't allowed. The message is for them."""

    def __init__(self, message: str, status: int = 409):
        super().__init__(message)
        self.status = status


def answered_today(conn: Connection, browser: str) -> int:
    return one(
        conn,
        "SELECT count(*) AS n FROM answers WHERE browser_id = %s AND created_at > now() - interval '1 day'",
        [browser],
    )["n"]


OPEN: LiteralString = """q.id IN (SELECT question_id FROM assignments a JOIN rounds r ON r.id = a.round_id
          WHERE a.status = 'open' AND r.status = 'collecting')"""


def find_question(
    conn: Connection,
    browser: str,
    network: tuple[str, int],
    which: LiteralString,
    places: int,
    order: LiteralString,
) -> Row | None:
    """A question with a free place that this person hasn't answered.

    network is their scrambled address and how many places it may take.

    It counts the people on every question once, in one go. My first version
    counted them again for each question, and that was the first thing to break
    in the load test. which and order are only ever written by me, a few lines
    down, so nothing a visitor sends ends up inside the query text.
    """
    return conn.execute(
        f"""
        WITH people AS (
            SELECT question_id, count(*) AS n FROM (
                SELECT question_id FROM answers
                UNION ALL
                SELECT question_id FROM handouts WHERE expires_at > now()) busy
            GROUP BY question_id),
        neighbours AS (
            SELECT question_id, count(*) AS n FROM (
                SELECT question_id FROM ip_hits WHERE ip_hash = %s
                UNION ALL
                SELECT question_id FROM handouts WHERE ip_hash = %s AND expires_at > now()) same
            GROUP BY question_id)
        SELECT q.id, q.text, q.category
        FROM questions q LEFT JOIN people p ON p.question_id = q.id
        LEFT JOIN neighbours b ON b.question_id = q.id
        WHERE {which} AND coalesce(p.n, 0) < %s AND coalesce(b.n, 0) < %s
          AND NOT EXISTS (SELECT FROM answers WHERE question_id = q.id AND browser_id = %s)
        ORDER BY coalesce(p.n, 0) {order}, random() LIMIT 1
        """,
        [network[0], network[0], places, network[1], browser],
    ).fetchone()


def next_question(
    conn: Connection, browser: str, ip_hash: str, places_per_network: int = 1
) -> Row | None:
    """Pick a question for this person and hold it for them for ten minutes."""
    # Refreshing the page gives back the same question.
    held = conn.execute(
        """SELECT q.id, q.text, q.category FROM handouts h JOIN questions q ON q.id = h.question_id
           WHERE h.browser_id = %s AND h.expires_at > now() LIMIT 1""",
        [browser],
    ).fetchone()
    if held:
        return held

    # One person at a time through this door. Otherwise two people could both
    # see four of five places taken and both take the last one. It holds for a
    # couple of milliseconds, and the load test says how many people that allows.
    conn.execute("SELECT pg_advisory_xact_lock(%s)", [HANDOUT_LOCK])

    # Browser ids are free to make up. Without this, one script could hold every
    # place on every question and nobody else would get asked anything.
    holding = one(
        conn,
        "SELECT count(*) AS n FROM handouts WHERE ip_hash = %s AND expires_at > now()",
        [ip_hash],
    )["n"]
    if holding >= MOST_HELD:
        raise Refused("Your network is holding a lot of questions. Try again in ten minutes.", 429)

    network = (ip_hash, places_per_network)
    row = None
    given = answered_today(conn, browser)
    if given % CHECK_EVERY == CHECK_EVERY - 1:
        row = conn.execute(
            """SELECT id, text, category FROM questions q WHERE set = 'check'
               AND NOT EXISTS (SELECT FROM answers WHERE question_id = q.id AND browser_id = %s)
               ORDER BY random() LIMIT 1""",
            [browser],
        ).fetchone()
    # Open questions come first, the ones with the fewest people on top, so
    # every question gets its second answer soon.
    if row is None:
        row = find_question(conn, browser, network, OPEN, MOST, "ASC")
    # If nothing is open but people are here, collect answers for questions that
    # might get picked later. They sit unused until that happens, and then the
    # round fills up right away. Without this, a busy hour would turn most
    # visitors away, since only a few questions are open at once.
    if row is None:
        row = find_question(conn, browser, network, "q.set = 'pool'", NEED, "DESC")
    # Everything has two answers already. More can still break a disagreement,
    # and it beats sending someone away.
    if row is None:
        row = find_question(conn, browser, network, "q.set = 'pool'", MOST, "ASC")
    if row is None:
        return None
    conn.execute(
        """INSERT INTO handouts VALUES (%s, %s, %s, now() + interval '10 minutes')
           ON CONFLICT (question_id, browser_id) DO UPDATE SET expires_at = EXCLUDED.expires_at""",
        [row["id"], browser, ip_hash],
    )
    return row


def submit(conn: Connection, browser: str, question_id: str, text: str, limit: int) -> Row:
    """Save an answer. Returns what this person gets to see in return."""
    if answered_today(conn, browser) >= limit:
        raise Refused("That's your limit for today. Thank you! Come back tomorrow.", 429)
    held = conn.execute(
        """DELETE FROM handouts WHERE question_id = %s AND browser_id = %s
           AND expires_at > now() RETURNING ip_hash""",
        [question_id, browser],
    ).fetchone()
    if not held:
        raise Refused("That question timed out or you already answered it. Here's another.")

    # This lock comes before anything that points at the question. The load test
    # found out why: two answers to it at once each held a weaker lock and waited
    # for the other.
    question = one(conn, "SELECT set, tries FROM questions WHERE id = %s FOR UPDATE", [question_id])
    others = conn.execute(
        "SELECT text FROM answers WHERE question_id = %s", [question_id]
    ).fetchall()
    conn.execute(
        "INSERT INTO ip_hits (ip_hash, question_id) VALUES (%s, %s)", [held["ip_hash"], question_id]
    )
    is_check = question["set"] == "check"
    check_right = None
    if is_check:
        gold = one(conn, "SELECT answers FROM gold_answers WHERE question_id = %s", [question_id])[
            "answers"
        ]
        # A surname is fine here. This is about spotting people who aren't trying.
        check_right = is_right(text, gold) or is_near_miss(text, gold)
    saved = conn.execute(
        """INSERT INTO answers (question_id, browser_id, text, is_check, check_right)
           VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING id""",
        [question_id, browser, text, is_check, check_right],
    ).fetchone()
    if not saved:
        raise Refused("You already answered that one.")
    if not is_check:
        settle(conn, question_id)
    return {
        "answered_today": answered_today(conn, browser),
        # What the model said when it was asked ten times, and how many people
        # said the same as you. Neither says which answer is right.
        "tries": question["tries"] or [],
        "with_you": sum(text != "" and fuller(o["text"], text) is not None for o in others),
    }


def limit_network(conn: Connection, ip_hash: str, limit: int) -> None:
    # One at a time per network, or thirty answers at once could all see room.
    conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", [ip_hash])
    hits = one(
        conn,
        """SELECT count(*) AS n FROM ip_hits
           WHERE ip_hash = %s AND created_at > now() - interval '24 hours'""",
        [ip_hash],
    )["n"]
    if hits >= limit:
        raise Refused("There have been a lot of answers from your network today.", 429)


def settle(conn: Connection, question_id: str) -> None:
    """See if enough people agree, and send a finished round to me for review."""
    # Locking the question makes two answers to it take turns, so the second
    # one always sees the first.
    conn.execute("SELECT 1 FROM questions WHERE id = %s FOR UPDATE", [question_id])
    rows = conn.execute(
        """SELECT a.text, (SELECT coalesce(array_agg(check_right), '{}') FROM answers
                           WHERE browser_id = a.browser_id AND is_check) AS checks
           FROM answers a WHERE question_id = %s ORDER BY a.id""",
        [question_id],
    ).fetchall()
    # An untrusted answer still uses up a place, but it can't agree with anyone.
    status, answer = decide([r["text"] if trusted(r["checks"]) else "" for r in rows])
    if status == "open":
        return
    conn.execute(
        """UPDATE assignments a SET status = %s, answer = %s FROM rounds r
           WHERE r.id = a.round_id AND r.status = 'collecting'
             AND a.question_id = %s AND a.status = 'open'""",
        [status, answer, question_id],
    )
    send_finished_rounds_to_review(conn)


def send_finished_rounds_to_review(conn: Connection) -> None:
    # Two people can finish the last two questions at the same moment. Each
    # would see the other's question as still open, and the round would hang
    # forever. Locking the rounds first makes the second one wait and look again.
    conn.execute("SELECT id FROM rounds WHERE status = 'collecting' ORDER BY id FOR UPDATE")
    conn.execute(
        """UPDATE rounds r SET status = 'review' WHERE status = 'collecting'
           AND NOT EXISTS (SELECT FROM assignments WHERE round_id = r.id AND status = 'open')"""
    )


def approve(conn: Connection, round_id: int, reject: list[str]) -> None:
    """Saves the approval and the training job together, so there's never one without the other."""
    round = conn.execute(
        "SELECT status FROM rounds WHERE id = %s FOR UPDATE", [round_id]
    ).fetchone()
    if not round:
        raise Refused("There's no round with that number.", 404)
    if round["status"] != "review":
        raise Refused(f"This round is {round['status']}, so there's nothing to approve.")
    conn.execute(
        "UPDATE assignments SET status = 'dropped' WHERE round_id = %s AND question_id = ANY(%s)",
        [round_id, reject],
    )
    conn.execute("UPDATE rounds SET status = 'training' WHERE id = %s", [round_id])
    queue.add(conn, round_id, "train")


def start_run(conn: Connection, mode: str) -> None:
    """Round 0 for each side. It has no lessons and only measures the original model."""
    for arm in ("own", "random"):
        round = conn.execute(
            """INSERT INTO rounds (mode, arm, number, status) VALUES (%s, %s, 0, 'training')
               ON CONFLICT DO NOTHING RETURNING id""",
            [mode, arm],
        ).fetchone()
        if round:
            queue.add(conn, round["id"], "train")


def clear_run(conn: Connection) -> None:
    """Forget every answer and round. Only ever used on the demo."""
    if conn.execute("SELECT 1 FROM rounds WHERE mode = 'public' LIMIT 1").fetchone():
        raise Refused("The public run has started, so I won't delete anything.")
    conn.execute("TRUNCATE answers, handouts, rounds, big_answers RESTART IDENTITY CASCADE")


def vote(conn: Connection, browser: str, ip_hash: str, question_id: str, choice: int) -> dict:
    """One vote on a big question. Returns how people and the model split."""
    question = conn.execute(
        "SELECT choices, model_split FROM big_questions WHERE id = %s", [question_id]
    ).fetchone()
    if not question or not 0 <= choice < len(question["choices"]):
        raise Refused("There's no such choice.", 404)
    conn.execute(
        "INSERT INTO big_answers VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
        [question_id, browser, choice],
    )
    conn.execute("INSERT INTO ip_hits (ip_hash) VALUES (%s)", [ip_hash])
    counts = conn.execute(
        "SELECT choice, count(*) AS n FROM big_answers WHERE question_id = %s GROUP BY choice",
        [question_id],
    ).fetchall()
    people = [0] * len(question["choices"])
    for row in counts:
        people[row["choice"]] = row["n"]
    return {"people": people, "model": question["model_split"]}


def big_questions(conn: Connection) -> list[Row]:
    rows = conn.execute("SELECT id, text, choices FROM big_questions ORDER BY id").fetchall()
    random.shuffle(rows)
    return rows
