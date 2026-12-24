"""Time a little of everything, then guess how long the long steps take.

    python -m experiment.time_one --brain gemma --dollars-per-second 0.00024

Run this before anything long. It needs the questions from build_pool, and it
saves nothing.
"""

import argparse
import tempfile
import time
from pathlib import Path

from brain.interface import Brain, Example, Settings
from brain.training import build_rows
from experiment import files, tune
from experiment.baseline import load_brain

QUESTIONS = 64
LESSONS = 20

# What the full rehearsal adds up to: 3 arms, 10 starts, 10 rounds of 10.
ROUNDS = 3 * 10 * 10
SCORED = ROUNDS * 800  # the pool and the known facts, after every round
CHOSEN = 10 * sum(500 - 10 * r for r in range(10))  # ten tries each, only its own picks
LESSONS_TRAINED = 3 * 10 * sum(10 * r for r in range(1, 11))
# The rehearsal with wrong lessons does 3 starts where the main one does 10.
WITH_WRONG_LESSONS = 1.3


def timed(what: str, do) -> float:
    started = time.monotonic()
    do()
    seconds = time.monotonic() - started
    print(f"{what}: {seconds:.1f} s", flush=True)
    return seconds


def estimate(brain: Brain) -> dict[str, float]:
    """Seconds for each long step."""
    gold = files.load_gold()
    everything = files.load_questions()
    questions = everything[:QUESTIONS]
    texts = [q.text for q in questions]
    examples = [Example(q.text, gold[q.id][0]) for q in questions]
    rows = build_rows(examples[:LESSONS], examples[LESSONS:], Settings())

    brain.answer(texts[:8])  # the first call is always slow, so it doesn't count
    answer = timed(f"{QUESTIONS} answers", lambda: brain.answer(texts)) / QUESTIONS
    sample = (
        timed(f"{QUESTIONS} questions, ten tries each", lambda: brain.sample(texts, 10)) / QUESTIONS
    )
    reword = timed(f"{QUESTIONS} rewordings", lambda: brain.reword(texts)) / QUESTIONS
    with tempfile.TemporaryDirectory() as folder:
        training = timed(
            f"training on {LESSONS} lessons",
            lambda: brain.train(rows, Path(folder) / "adapter", Settings()),
        )
    # These lessons came with one known fact each. More known facts take longer.
    fact = training / (LESSONS * 2)

    asking = answer * (SCORED + CHOSEN) + sample * CHOSEN  # the cheater answers what's left
    trainings = len(tune.LEARNING_RATES) * tune.LESSONS * sum(1 + k for k in tune.KNOWN_PER_NEW)
    return {
        "baseline": len(everything) * (answer + sample + reword),
        "tune": fact * trainings + answer * 9 * 400,
        "rehearsal": WITH_WRONG_LESSONS * (asking + fact * 2 * LESSONS_TRAINED),
        # Tuning might pick five known facts for every new one.
        "slow rehearsal": WITH_WRONG_LESSONS * (asking + fact * 6 * LESSONS_TRAINED),
    }


def show(seconds: dict[str, float], dollars_per_second: float) -> None:
    for step, time_needed in seconds.items():
        print(f"{step}: {time_needed / 3600:.1f} hours, ${time_needed * dollars_per_second:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--brain", choices=["fake", "gemma"], default="fake")
    parser.add_argument("--dollars-per-second", type=float, default=0)
    args = parser.parse_args()
    show(estimate(load_brain(args.brain)), args.dollars_per_second)


if __name__ == "__main__":
    main()
