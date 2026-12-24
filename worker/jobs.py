"""The two kinds of work: choosing a round of questions, and training on one.

The slow part (the model) runs with no transaction open. Then everything gets
saved in one transaction, together with marking the job done.
"""

import time
from pathlib import Path

from api.config import Config
from api.db import Connection, Pool, Row, as_trainer, one
from api.game import send_finished_rounds_to_review, settle
from brain.answers import is_right
from brain.interface import Brain, Example, Question
from brain.training import build_rows, load_settings, scramble, train_once
from brain.uncertainty import pick_random
from worker import queue

TRIES = 20  # how often each asked question is tried before and after


def get_round(conn: Connection, round_id: int) -> Row:
    return one(conn, "SELECT * FROM rounds WHERE id = %s", [round_id])


def newest_adapter(conn: Connection, round: Row, config: Config) -> Path | None:
    row = conn.execute(
        """SELECT adapter_key FROM rounds WHERE mode = %s AND arm = %s AND status = 'done'
           AND number < %s ORDER BY number DESC LIMIT 1""",
        [round["mode"], round["arm"], round["number"]],
    ).fetchone()
    return config.adapters / row["adapter_key"] if row and row["adapter_key"] else None


def choose(db: Pool, brain: Brain, config: Config, job: Row) -> None:
    started = time.monotonic()
    with db.connection() as conn:
        round = get_round(conn, job["round_id"])
        adapter = newest_adapter(conn, round, config)
        # Each side only skips what it asked itself. If both sides want the same
        # question, people answer it once and both sides use the answers.
        rows = conn.execute(
            """SELECT id, text, category FROM questions q WHERE set = 'pool' AND NOT EXISTS
                 (SELECT FROM assignments a JOIN rounds r ON r.id = a.round_id
                  WHERE a.question_id = q.id AND r.mode = %s AND r.arm = %s)
               ORDER BY id""",
            [round["mode"], round["arm"]],
        ).fetchall()
    pool = [Question(**r) for r in rows]
    seed = round["number"]
    if round["arm"] == "own":
        ids = brain.choose(pool, config.round_size, seed=seed, adapter=adapter)
    else:
        ids = pick_random(pool, config.round_size, seed=seed)

    with db.connection() as conn:
        queue.finish(conn, job, time.monotonic() - started)
        # Both sides can want the same questions. Locking them in the same order
        # makes one side wait, where a different order could leave both stuck.
        conn.execute(
            "SELECT 1 FROM questions WHERE id = ANY(%s) ORDER BY id FOR UPDATE", [sorted(ids)]
        )
        for id in ids:
            conn.execute(
                "INSERT INTO assignments (round_id, question_id) VALUES (%s, %s)", [round["id"], id]
            )
        conn.execute("UPDATE rounds SET status = 'collecting' WHERE id = %s", [round["id"]])
        for id in sorted(ids):
            settle(conn, id)  # the other side may already have answers for it
        send_finished_rounds_to_review(conn)


def train(db: Pool, brain: Brain, config: Config, job: Row) -> None:
    started = time.monotonic()
    settings = load_settings(brain.name)

    # This connection can't read the right answers. Training only ever sees what
    # people agreed on, even if people got it wrong.
    with as_trainer(db) as conn:
        round = get_round(conn, job["round_id"])
        lessons = [
            Example(r["text"], r["answer"])
            for r in conn.execute(
                """SELECT q.text, a.answer FROM assignments a JOIN rounds r ON r.id = a.round_id
                   JOIN questions q ON q.id = a.question_id
                   WHERE r.mode = %s AND r.arm = %s AND r.number <= %s
                     AND a.status IN ('agreed', 'trained')
                   ORDER BY r.number, q.id""",
                [round["mode"], round["arm"], round["number"]],
            )
        ]
        known = [
            Example(r["text"], r["model_answer"])
            for r in conn.execute(
                "SELECT text, model_answer FROM questions WHERE set = 'replay' ORDER BY id"
            )
        ]
        texts = [
            r["text"]
            for r in conn.execute("SELECT text FROM questions WHERE set = 'pool' ORDER BY id")
        ]
    adapter = control = None
    if lessons:
        adapter = train_once(brain, build_rows(lessons, known, settings), settings, config.adapters)
        nonsense = build_rows(scramble(lessons), known, settings)
        control = train_once(brain, nonsense, settings, config.adapters)
        config.saved()
    moved = {}
    if adapter:
        before = brain.features(texts[:200])
        after = brain.features(texts[:200], adapter)
        scrambled = brain.features(texts[:200], control)
        # A feature that isn't in the list was off, so it counts as zero.
        moved = {
            f: (after.get(f, 0) - before.get(f, 0), scrambled.get(f, 0) - before.get(f, 0))
            for f in before.keys() | after.keys()
        }

    # Scoring is a separate step with normal rights, and it needs the answers.
    with db.connection() as conn:
        questions = conn.execute(
            """SELECT q.id, q.reworded_text AS text, g.answers, EXISTS
                 (SELECT FROM assignments a JOIN rounds r ON r.id = a.round_id
                  WHERE a.question_id = q.id AND r.mode = %s) AS asked
               FROM questions q JOIN gold_answers g ON g.question_id = q.id
               WHERE q.set IN ('pool', 'known') ORDER BY q.id""",
            [round["mode"]],
        ).fetchall()
    best = brain.answer([q["text"] for q in questions], adapter)
    # Round 0 tries every question 20 times, since I can't know yet which ones
    # will be asked. Later rounds only need the ones that were.
    often = [q for q in questions if q["asked"] or round["number"] == 0]
    tries = brain.sample([q["text"] for q in often], TRIES, adapter)
    counts = {
        q["id"]: sum(is_right(t, q["answers"]) for t in each)
        for q, each in zip(often, tries, strict=True)
    }

    with db.connection() as conn:
        # First, because it stops here if this job isn't mine any more.
        queue.finish(conn, job, time.monotonic() - started)
        with conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO scores VALUES (%s, %s, %s, %s)",
                [
                    (round["id"], q["id"], is_right(b, q["answers"]), counts.get(q["id"]))
                    for q, b in zip(questions, best, strict=True)
                ],
            )
            cursor.executemany(
                "INSERT INTO features VALUES (%s, %s, %s, %s, %s)",
                [(round["id"], *f, *changes) for f, changes in moved.items() if changes != (0, 0)],
            )
        conn.execute(
            "UPDATE assignments SET status = 'trained' WHERE round_id = %s AND status = 'agreed'",
            [round["id"]],
        )
        conn.execute(
            "UPDATE rounds SET status = 'done', done_at = now(), adapter_key = %s WHERE id = %s",
            [adapter.name if adapter else None, round["id"]],
        )
        if round["number"] < config.rounds:
            following = one(
                conn,
                """INSERT INTO rounds (mode, arm, number, status)
                   VALUES (%s, %s, %s, 'choosing') RETURNING id""",
                [round["mode"], round["arm"], round["number"] + 1],
            )
            queue.add(conn, following["id"], "choose")


KINDS = {"choose": choose, "train": train}
