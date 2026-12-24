"""Time a little of everything, then guess how long the rehearsal takes.

    python -m experiment.time_one --brain gemma --dollars-per-second 0.00023

Run this before anything long. It needs the questions from build_pool, and it
saves nothing.
"""

import argparse
import tempfile
import time
from pathlib import Path

from brain.interface import Example, Settings
from brain.training import build_rows
from experiment import files
from experiment.baseline import load_brain

QUESTIONS = 64
LESSONS = 20

# What the full rehearsal adds up to: 3 arms, 10 starts, 10 rounds of 10.
ROUNDS = 3 * 10 * 10
SCORED = ROUNDS * 800  # the pool and the known facts, after every round
CHOSEN = 10 * sum(500 - 10 * r for r in range(10))  # ten tries each, only its own picks
LESSONS_TRAINED = 3 * 10 * sum(10 * r for r in range(1, 11))


def timed(what: str, do) -> float:
    started = time.monotonic()
    do()
    seconds = time.monotonic() - started
    print(f"{what}: {seconds:.1f} s", flush=True)
    return seconds


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--brain", choices=["fake", "gemma"], default="fake")
    parser.add_argument("--dollars-per-second", type=float, default=0)
    args = parser.parse_args()

    gold = files.load_gold()
    questions = files.load_questions()[:QUESTIONS]
    texts = [q.text for q in questions]
    examples = [Example(q.text, gold[q.id][0]) for q in questions]
    rows = build_rows(examples[:LESSONS], examples[LESSONS:], Settings())

    brain = load_brain(args.brain)
    brain.answer(texts[:8])  # the first call is always slow, so it doesn't count
    answering = timed(f"{QUESTIONS} answers", lambda: brain.answer(texts))
    sampling = timed(f"{QUESTIONS} questions, ten tries each", lambda: brain.sample(texts, 10))
    with tempfile.TemporaryDirectory() as folder:
        training = timed(
            f"training on {LESSONS} lessons",
            lambda: brain.train(rows, Path(folder) / "adapter", Settings()),
        )

    total = (
        answering / QUESTIONS * (SCORED + CHOSEN)  # the cheater answers what's left of the pool
        + sampling / QUESTIONS * CHOSEN
        + training / LESSONS * LESSONS_TRAINED
    )
    print(f"\nThe whole rehearsal would take about {total / 3600:.1f} hours on one of these.")
    if args.dollars_per_second:
        print(f"That's about ${total * args.dollars_per_second:.0f}.")


if __name__ == "__main__":
    main()
