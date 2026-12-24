"""The one small file everyone's results page reads.

It's built at most once every ten seconds however many people are watching.
Nothing in here may reveal a right answer. Lessons only show up after their
round is trained, and they show what people said, not what the dataset says.
"""

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from api.config import Config
from api.db import Connection, Row, one
from brain.answers import is_right

KEEP_SECONDS = 10


def checks_file(brain: str) -> Path:
    return Path(f"results/checks-{brain}.json")


def build(conn: Connection, config: Config) -> Row:
    rounds = conn.execute(
        """SELECT r.id, r.arm, r.number, r.status, r.done_at,
                  count(a.*) AS questions,
                  count(a.*) FILTER (WHERE a.status <> 'open') AS settled
           FROM rounds r LEFT JOIN assignments a ON a.round_id = r.id
           WHERE r.mode = %s GROUP BY r.id ORDER BY r.number, r.arm""",
        [config.mode],
    ).fetchall()

    # Net facts gained over the pool, against round 0 of the same side.
    progress = conn.execute(
        """
        SELECT r.arm, r.number,
               count(*) FILTER (WHERE s.greedy_right AND NOT z.greedy_right AND q.set = 'pool') AS gained,
               count(*) FILTER (WHERE z.greedy_right AND NOT s.greedy_right AND q.set = 'pool') AS lost,
               count(*) FILTER (WHERE z.greedy_right AND NOT s.greedy_right AND q.set = 'known') AS known_lost,
               count(*) FILTER (WHERE z.greedy_right AND q.set = 'known') AS known_total,
               (SELECT count(*) FROM assignments a JOIN rounds e ON e.id = a.round_id
                WHERE e.mode = r.mode AND e.arm = r.arm AND e.number <= r.number) AS asked
        FROM rounds r
        JOIN rounds base ON base.mode = r.mode AND base.arm = r.arm AND base.number = 0
        JOIN scores s ON s.round_id = r.id
        JOIN scores z ON z.round_id = base.id AND z.question_id = s.question_id
        JOIN questions q ON q.id = s.question_id
        WHERE r.mode = %s AND r.status = 'done'
        GROUP BY r.id ORDER BY r.number, r.arm
        """,
        [config.mode],
    ).fetchall()

    lessons = conn.execute(
        """
        SELECT q.text, q.category, a.answer, r.arm, r.number,
               z.times_right_of_20 AS before, s.times_right_of_20 AS after,
               (SELECT count(*) FROM answers WHERE question_id = q.id AND text <> '') AS people
        FROM assignments a
        JOIN rounds r ON r.id = a.round_id
        JOIN questions q ON q.id = a.question_id
        JOIN rounds base ON base.mode = r.mode AND base.arm = r.arm AND base.number = 0
        JOIN scores s ON s.round_id = r.id AND s.question_id = q.id
        JOIN scores z ON z.round_id = base.id AND z.question_id = q.id
        WHERE r.mode = %s AND a.status = 'trained'
        ORDER BY r.done_at DESC, q.id LIMIT 20
        """,
        [config.mode],
    ).fetchall()

    crowd = conn.execute(
        """SELECT DISTINCT ON (q.id) a.answer, g.answers FROM assignments a
           JOIN rounds r ON r.id = a.round_id JOIN questions q ON q.id = a.question_id
           JOIN gold_answers g ON g.question_id = q.id
           WHERE r.mode = %s AND a.status = 'trained'""",
        [config.mode],
    ).fetchall()
    # Things it was sure about and got wrong: the same answer ten times out of
    # ten, and not the right one. Uncertainty can't catch these. The examples
    # wait until their round is over, so nobody sees one before answering it.
    sure = one(
        conn,
        """SELECT count(*) AS n FROM questions q JOIN scores s ON s.question_id = q.id
           JOIN rounds r ON r.id = s.round_id
           WHERE r.mode = %s AND r.arm = 'own' AND r.number = 0
             AND q.set = 'pool' AND q.start_uncertainty = 0 AND NOT s.greedy_right""",
        [config.mode],
    )["n"]
    sure_examples = conn.execute(
        """SELECT DISTINCT q.id, q.text, q.model_answer, a.answer FROM questions q
           JOIN assignments a ON a.question_id = q.id JOIN rounds r ON r.id = a.round_id
           JOIN rounds base ON base.mode = r.mode AND base.arm = r.arm AND base.number = 0
           JOIN scores z ON z.round_id = base.id AND z.question_id = q.id
           WHERE r.mode = %s AND a.status = 'trained' AND q.start_uncertainty = 0
             AND NOT z.greedy_right AND q.model_answer IS NOT NULL
             AND NOT EXISTS (SELECT FROM assignments WHERE question_id = q.id AND status = 'open')
           ORDER BY q.id LIMIT 5""",
        [config.mode],
    ).fetchall()
    totals = one(
        conn, "SELECT count(*) AS answers, count(DISTINCT browser_id) AS people FROM answers"
    )

    checks = checks_file(config.brain)
    return {
        "mode": config.mode,
        "brain": config.brain,
        "answers": totals["answers"],
        "people": totals["people"],
        "round_size": config.round_size,
        "rounds_per_side": config.rounds,
        "rounds": [
            {
                **r,
                "done_at": r["done_at"] and r["done_at"].isoformat(),
                # Nobody gets told which side is asking until it's over.
                "arm": r["arm"] if r["status"] == "done" else None,
            }
            for r in rounds
        ],
        "progress": progress,
        "lessons": lessons,
        "sure_and_wrong": {"total": sure, "examples": sure_examples},
        "crowd": {
            "right": sum(is_right(c["answer"], c["answers"]) for c in crowd),
            "total": len(crowd),
        },
        "checks": json.loads(checks.read_text("utf-8")) if checks.exists() else None,
    }


def build_brain(conn: Connection, config: Config) -> list[Row]:
    """For each trained round, the features that moved more than nonsense moved them."""
    rounds = conn.execute(
        "SELECT id, arm, number FROM rounds WHERE mode = %s AND status = 'done' AND number > 0 ORDER BY id",
        [config.mode],
    ).fetchall()
    for r in rounds:
        r["moved"] = conn.execute(
            """SELECT layer, feature_id AS id, round(change::numeric, 3)::float AS change,
                      round(control_change::numeric, 3)::float AS control
               FROM features WHERE round_id = %s AND abs(change) > abs(control_change)
               ORDER BY abs(change) - abs(control_change) DESC LIMIT 60""",
            [r["id"]],
        ).fetchall()
        r["lessons"] = conn.execute(
            """SELECT q.text, a.answer FROM assignments a JOIN questions q ON q.id = a.question_id
               WHERE a.round_id = %s AND a.status = 'trained' ORDER BY q.id""",
            [r["id"]],
        ).fetchall()
    return rounds


class Cached:
    """Remember a result for a few seconds, and only let one request rebuild it."""

    def __init__(self, make: Callable[[], Any], seconds: float = KEEP_SECONDS):
        self.make, self.seconds = make, seconds
        self.value: Any = None
        self.made = 0.0
        self.lock = threading.Lock()

    def get(self) -> Any:
        if self.value is None or time.monotonic() - self.made > self.seconds:
            # If someone else is already rebuilding, the old copy is fine.
            if self.lock.acquire(blocking=self.value is None):
                try:
                    if self.value is None or time.monotonic() - self.made > self.seconds:
                        self.value, self.made = self.make(), time.monotonic()
                finally:
                    self.lock.release()
        return self.value
