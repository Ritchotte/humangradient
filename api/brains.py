"""Pick the model named in the settings."""

import random

from api.config import Config
from api.db import Pool
from brain.interface import Brain


def load_brain(config: Config, db: Pool) -> Brain:
    if config.brain == "gemma":
        # Imported here so the site itself never needs PyTorch.
        from brain.gemma import GemmaBrain

        return GemmaBrain()

    from brain.fake import FakeBrain

    # The pretend model has to be handed some right answers to pretend it knows
    # them. That's fine for a demo, and the real one gets nothing from here.
    with db.connection() as conn:
        rows = conn.execute(
            """SELECT q.text, q.reworded_text, q.set, g.answers[1] AS answer
               FROM questions q JOIN gold_answers g ON g.question_id = q.id ORDER BY q.id"""
        ).fetchall()
    knows = {
        r["text"]: r["answer"]
        for r in rows
        if r["set"] != "pool" or random.Random(r["text"]).random() < 0.35
    }
    return FakeBrain(
        knows,
        guesses=[r["answer"] for r in rows],
        rewordings={r["reworded_text"]: r["text"] for r in rows},
        seconds=2,
    )
