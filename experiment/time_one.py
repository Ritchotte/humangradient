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
from brain.training import build_rows, load_settings
from experiment import files, mistakes, tune
from experiment.baseline import load_brain

QUESTIONS = 64
LESSONS = 20

# What the full rehearsal adds up to: 3 arms, 10 starts, 10 rounds of 10.
STARTS, ARMS = 10, 3
ROUNDS = STARTS * ARMS * 10
SCORED = ROUNDS * 800  # a pool and the known facts, after every round
CHOSEN = STARTS * sum(500 - 10 * r for r in range(10))  # ten tries each, only its own picks
LESSONS_TRAINED = STARTS * ARMS * sum(10 * r for r in range(1, 11))
# With wrong lessons it's one arm. And each start trains once on facts it already knew.
WITH_WRONG_LESSONS = 1 / ARMS
PRACTICE = STARTS * 100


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
    # Training takes as long as there are lessons, known facts and passes.
    settings = load_settings(brain.name)
    fact = training / (LESSONS * (1 + Settings().known_per_new) * Settings().passes)

    def lessons(count: int, known: int = settings.known_per_new) -> float:
        return fact * count * (1 + known) * settings.passes

    asking = answer * (SCORED + CHOSEN) + sample * CHOSEN  # unknown answers what's left
    rehearsal = asking + lessons(LESSONS_TRAINED)
    return {
        "baseline": len(everything) * (answer + sample + reword),
        "tune": sum(
            fact * count * (1 + s.known_per_new) * s.passes
            for s, count in tune.FULL + tune.SHORT + tune.CLOSE + tune.LAST
        )
        + answer * 900 * len(tune.VERSIONS),
        "rehearsal": rehearsal + lessons(PRACTICE),
        "rehearsal with wrong lessons": rehearsal * WITH_WRONG_LESSONS,
        "confident mistakes": mistakes.seconds(answer, sample, lessons),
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
