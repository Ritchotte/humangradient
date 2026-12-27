"""Turn the finished pool into a file the site can load.

python -m experiment.export --brain gemma
python -m api.seed data/site-gemma.json
"""

import argparse
import json
import random

from brain.answers import clean, group_same
from brain.interface import Brain
from brain.training import load_settings
from brain.uncertainty import uncertainty
from experiment import files, more_facts
from experiment.baseline import load_brain
from experiment.files import Fact

TRIES = 100


def count_tries(samples: list[str]) -> list[dict]:
    """What the site shows after someone answers: each thing it said, most often first."""
    groups = sorted(group_same(samples), key=len, reverse=True)
    return [{"text": group[0][:60], "times": len(group)} for group in groups]


def site_questions(brain: Brain, facts: dict[str, Fact], sets: dict[str, list[str]]) -> list[dict]:
    rows = []
    replay = more_facts.practice_ids(brain.name, sets, facts, load_settings(brain.name))
    for name, ids in (("pool", sets["pool"]), ("known", sets["known"]), ("replay", replay)):
        for id in ids:
            f = facts[id]
            row = {
                "id": id,
                "text": f.text,
                "reworded_text": f.reworded,
                "category": f.category,
                "set": name,
                "answers": f.gold,
                "model_answer": f.best,
                # What it got wrong in more_facts.py never had its ten tries.
                "start_uncertainty": round(uncertainty(f.samples), 3) if f.samples else None,
                "tries": count_tries(f.samples),
            }
            rows.append(row)
    checks = files.load_checks()
    tries = brain.sample([q["text"] for q in checks], 10)
    return rows + [q | {"tries": count_tries(said)} for q, said in zip(checks, tries, strict=True)]


def which_choice(answer: str, choices: list[str]) -> int | None:
    """The one choice it named, or None if that isn't clear."""
    said = f" {clean(answer)} "
    named = [i for i, choice in enumerate(choices) if f" {clean(choice)} " in said]
    return named[0] if len(named) == 1 else None


def model_split(brain: Brain, text: str, choices: list[str]) -> list[int]:
    """Ask 100 times with the choices in a new order each time, so order can't decide it."""
    asked = []
    for i in range(TRIES):
        order = random.Random(f"{text} {i}").sample(choices, len(choices))
        asked.append(f"{text} Pick one of these and repeat it exactly: {'; '.join(order)}")
    picks = [which_choice(tries[0], choices) for tries in brain.sample(asked, 1)]
    counts = [picks.count(i) for i in range(len(choices))]
    clear = sum(counts)
    print(f"{text} {clear} of {TRIES} answers were clear")
    if clear == 0:
        return counts
    # Out of 100 again. Rounding down can leave a few over, and those go to the
    # choices that lost the most by it.
    exact = [100 * c / clear for c in counts]
    split = [int(e) for e in exact]
    for i in sorted(range(len(split)), key=lambda i: split[i] - exact[i])[: 100 - sum(split)]:
        split[i] += 1
    return split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brain", choices=["fake", "gemma"], default="fake")
    args = parser.parse_args()
    if args.brain == "gemma" and not files.CHECKS.exists():
        raise SystemExit(f"Write your own check questions in {files.CHECKS} first.")
    brain = load_brain(args.brain)
    big = json.loads(files.DEMO.read_text(encoding="utf-8"))["big_questions"]
    site = {
        "about": "Facts from Mintaka (Sen et al., 2022, CC BY 4.0).",
        "questions": site_questions(
            brain, files.load_all_facts(args.brain), files.load_sets(args.brain)
        ),
        "big_questions": [
            q | {"model_split": model_split(brain, q["text"], q["choices"])} for q in big
        ],
    }
    path = files.DATA / f"site-{args.brain}.json"
    path.write_text(json.dumps(site, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {len(site['questions'])} questions in {path}")


if __name__ == "__main__":
    main()
