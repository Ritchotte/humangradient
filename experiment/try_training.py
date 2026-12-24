"""Look for training that teaches without breaking what the model knew.

    python -m experiment.try_training --brain gemma

The first run learned 10 of 10 new facts and forgot 14 of 39 old ones. This tries
gentler ways, so tune.py starts from settings that have a chance. It also checks
that the original model answers the same before and after training.

I ran it before the sets were split the way they are now, so some of its questions
can be in a pool. It only decided which settings tune.py tries. It asks the model all the questions first if that isn't done.
"""

import argparse
import json
import random
from dataclasses import asdict, replace
from itertools import product

from brain.answers import is_right
from brain.interface import Brain, Example, Settings
from brain.training import build_rows, train_once
from experiment import baseline, files
from experiment.baseline import load_brain
from experiment.files import Fact

LESSONS, REPLAY, KNOWN = 20, 100, 150


def line_up(facts: dict[str, Fact], seed=0) -> tuple[list[Fact], list[Fact]]:
    """What it got wrong and what it got right, last in line first."""
    line = sorted(facts.values(), key=lambda f: f.id)
    random.Random(seed).shuffle(line)
    line.reverse()
    right = [f for f in line if is_right(f.best, f.gold)]
    wrong = [f for f in line if not is_right(f.best, f.gold)]
    return wrong, right


def changed(brain: Brain, texts: list[str], first: list[str]) -> int:
    return sum(a != b for a, b in zip(first, brain.answer(texts), strict=True))


def weights(brain) -> list[float]:
    """One number for each block of weights, to see if training touched the original."""
    model = getattr(brain, "model", None)
    return [w.double().sum().item() for w in model.state_dict().values()] if model else []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brain", choices=["fake", "gemma"], default="fake")
    args = parser.parse_args()
    brain = load_brain(args.brain)
    # It needs everything the model knows. This only asks what hasn't been asked yet.
    answers = files.baseline_file(args.brain)
    baseline.run(brain, files.load_questions(), files.load_gold(), answers)
    wrong, right = line_up(files.load_facts(args.brain))
    new, replay, known = wrong[:LESSONS], right[:REPLAY], right[REPLAY : REPLAY + KNOWN]

    texts = [f.reworded for f in known]
    weights_before = weights(brain)
    first = brain.answer(texts)
    print(f"Asked twice, before any training: {changed(brain, texts, first)} of {KNOWN} changed")
    had = [f for f, said in zip(known, first, strict=True) if is_right(said, f.gold)]

    lessons = [Example(f.text, f.gold[0]) for f in new]
    mixed = [Example(f.text, f.best) for f in replay]
    tried = []
    for rate, passes, per_new in product((5e-5, 1e-4, 3e-4), (3, 6), (1, 5)):
        settings = replace(Settings(), learning_rate=rate, passes=passes, known_per_new=per_new)
        rows = build_rows(lessons, mixed, settings)
        adapter = train_once(brain, rows, settings, files.ADAPTERS)
        after = brain.answer([f.reworded for f in new + had], adapter)
        ok = [is_right(said, f.gold) for said, f in zip(after, new + had, strict=True)]
        learned, kept = sum(ok[:LESSONS]) / LESSONS, sum(ok[LESSONS:]) / len(had)
        print(
            f"rate {rate:g}, {passes} passes, {per_new} known per new: "
            f"learned {learned:.0%}, forgot {1 - kept:.0%} of {len(had)}",
            flush=True,
        )
        tried.append(asdict(settings) | {"learned": learned, "forgot": round(1 - kept, 3)})
    print(f"Asked again, after all of it: {changed(brain, texts, first)} of {KNOWN} changed")
    print(f"The original weights are the same: {weights(brain) == weights_before}")
    path = files.RESULTS / f"try-training-{args.brain}.json"
    path.write_text(json.dumps(tried, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
