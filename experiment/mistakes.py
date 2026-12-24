"""Is a confident mistake easier to fix? CONFIDENT_MISTAKES.md has the rules.

python -m experiment.mistakes pick --brain gemma      pair them up and write the reading sheet
python -m experiment.mistakes run --brain gemma       teach them, needs a GPU
python -m experiment.mistakes report --brain gemma

In between, every question in the sheet gets a yes or no in the keep column.
"""

import argparse
import csv
import json
import random
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from statistics import mean

from brain.answers import clean, is_dont_know, is_near_miss, is_right, same_answer
from brain.interface import Brain, Example
from brain.training import build_rows, load_settings, train_once
from brain.uncertainty import uncertainty
from experiment import files
from experiment.baseline import is_real_rewording, load_brain
from experiment.build_pool import near_copies
from experiment.checks import average_and_range, verdict
from experiment.files import Fact
from experiment.rehearse import add_line

GROUPS = ("sure", "unsure")
PAIRS_TO_READ, PAIRS_NEEDED, BLOCK = 100, 60, 20
UNSURE_FROM = 1.4
PASSES, REPEATS = (1, 2, 3), 3
SMALLEST_DIFFERENCE = 15  # in 100


def usable_mistake(fact: Fact) -> bool:
    said = clean(fact.best)
    return not (
        any(is_right(answer, fact.gold) for answer in [fact.best, *fact.samples])
        or is_near_miss(fact.best, fact.gold)
        or is_dont_know(fact.best)
        or f" {said} " in f" {clean(fact.text)} "
    )


def distance(a: Fact, b: Fact) -> float:
    """How far apart two questions are in length. An answer's length matters more."""
    return abs(len(a.gold[0]) - len(b.gold[0])) + abs(len(a.text) - len(b.text)) / 5


def make_pairs(facts: list[Fact], count: int, seed=0) -> list[dict[str, str]]:
    line = sorted((f for f in facts if usable_mistake(f)), key=lambda f: f.id)
    random.Random(seed).shuffle(line)
    sure = [f for f in line if uncertainty(f.samples) == 0]
    unsure = [f for f in line if uncertainty(f.samples) >= UNSURE_FROM]
    print(f"{len(sure)} sure and {len(unsure)} unsure mistakes to choose from")
    pairs: list[dict[str, str]] = []
    for fact in sure:
        partners = [f for f in unsure if f.category == fact.category]
        if len(pairs) == count or not partners:
            continue
        partner = min(partners, key=lambda f: distance(fact, f))
        unsure.remove(partner)
        pairs.append({"sure": fact.id, "unsure": partner.id})
    return pairs


def pick(brain: str) -> None:
    facts, sheet = files.load_facts(brain), sheet_file(brain)
    if sheet.exists():
        raise SystemExit(f"{sheet} is there already. Delete it first if you really want new pairs.")
    copies = near_copies({f.id: f.text for f in facts.values()}, files.load_gold())
    pairs = make_pairs([f for f in facts.values() if f.id not in copies], PAIRS_TO_READ)
    pairs_path = files.mistake_pairs_file(brain)
    pairs_path.write_text(json.dumps(pairs, indent=1), encoding="utf-8")
    write_sheet(facts, pairs, sheet)
    print(f"Paired {len(pairs)}. Now check {sheet} and fill in keep.")


def sheet_file(brain: str) -> Path:
    return files.DATA / f"mistakes-to-read-{brain}.csv"


def write_sheet(facts: dict[str, Fact], pairs: list[dict[str, str]], path: Path) -> None:
    """In a mixed order, with nothing in it about the groups or what the model said."""
    ids = sorted(id for pair in pairs for id in pair.values())
    random.Random(1).shuffle(ids)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "question", "right_answers", "keep"])
        for id in ids:
            fact = facts[id]
            writer.writerow([id, fact.text, " / ".join(fact.gold), ""])


def kept_pairs(brain: str, facts: dict[str, Fact]) -> list[dict[str, str]]:
    """Both questions got a yes, and both have a real rewording to test with."""
    with open(sheet_file(brain), encoding="utf-8", newline="") as f:
        keep = {row["id"]: row["keep"].strip().lower() for row in csv.DictReader(f)}
    unread = [id for id, word in keep.items() if word not in ("yes", "no")]
    if unread:
        raise SystemExit(f"{len(unread)} questions in the sheet don't have a yes or no yet.")
    pairs = json.loads(files.mistake_pairs_file(brain).read_text(encoding="utf-8"))

    def good(id: str) -> bool:
        return keep[id] == "yes" and id in facts and is_real_rewording(facts[id].reworded)

    kept = [pair for pair in pairs if all(good(id) for id in pair.values())]
    print(f"{len(kept)} of {len(pairs)} pairs are left")
    return kept


def blocks(pairs: list[dict[str, str]]) -> list[list[dict[str, str]]]:
    """About 20 pairs each, dealt out like cards so the sizes are nearly the same."""
    count = max(1, round(len(pairs) / BLOCK))
    return [pairs[i::count] for i in range(count)]


def run(brain: Brain, facts: dict[str, Fact], sets: dict, pairs: list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    done = files.read_jsonl(path) if path.exists() else []
    known = sets["known"]
    everyone = [id for pair in pairs for id in pair.values()]
    if not done:
        ids = everyone + known
        said = brain.answer([facts[i].reworded for i in ids])
        add_line(path, {"group": "before", "said": dict(zip(ids, said, strict=True))})
    finished = {(r["repeat"], r["block"], r["group"], r["passes"]) for r in done if "block" in r}

    for repeat in range(REPEATS):
        for number, block in enumerate(blocks(pairs)):
            # Both groups get the same known facts, so the lessons are the only difference.
            replay = [Example(facts[i].text, facts[i].best) for i in sets["replay"]]
            random.Random(f"{repeat} {number}").shuffle(replay)
            for group in GROUPS:
                ids = [pair[group] for pair in block]
                random.Random(repeat).shuffle(ids)
                lessons = [Example(facts[i].text, facts[i].gold[0]) for i in ids]
                for passes in PASSES:
                    if (repeat, number, group, passes) in finished:
                        continue
                    settings = replace(load_settings(brain.name), passes=passes)
                    rows = build_rows(lessons, replay, settings)
                    adapter = train_once(brain, rows, settings, files.ADAPTERS)
                    said = brain.answer([facts[i].reworded for i in ids + known], adapter)
                    tries = {}
                    if passes == PASSES[-1]:
                        texts = [facts[i].reworded for i in ids]
                        tries = dict(zip(ids, brain.sample(texts, 10, adapter), strict=True))
                    add_line(
                        path,
                        {
                            "repeat": repeat,
                            "block": number,
                            "group": group,
                            "passes": passes,
                            "said": dict(zip(ids + known, said, strict=True)),
                            "tries": tries,
                        },
                    )
                    right = sum(is_right(said[i], facts[id].gold) for i, id in enumerate(ids))
                    print(
                        f"repeat {repeat}, block {number}, {group}, {passes} passes: "
                        f"fixed {right} of {len(ids)}",
                        flush=True,
                    )
                    shutil.rmtree(adapter, ignore_errors=True)


def results(facts: dict[str, Fact], known: list[str], pairs: list, rows: list[dict]) -> dict:
    def right(row: dict, id: str) -> bool:
        return is_right(row["said"][id], facts[id].gold)

    before = next(r for r in rows if r["group"] == "before")
    counted = [p for p in pairs if not any(right(before, id) for id in p.values())]

    def fixed(id: str, passes: tuple[int, ...] = PASSES) -> float:
        marks = [right(r, id) for r in rows if r.get("passes") in passes and id in r["said"]]
        return 100 * mean(marks)

    gaps = [fixed(p["sure"]) - fixed(p["unsure"]) for p in counted]
    middle, low, high = average_and_range(gaps)
    last = [r for r in rows if r.get("passes") == PASSES[-1]]

    def lost(group: str) -> float:
        losses = [
            sum(right(before, i) and not right(r, i) for i in known)
            for r in last
            if r["group"] == group
        ]
        return round(mean(losses), 1)

    def came_back(group: str) -> float:
        ids = {p[group] for p in counted}
        old = [
            same_answer(said, facts[id].best)
            for r in last
            for id, tries in r["tries"].items()
            if id in ids
            for said in tries
        ]
        return round(100 * mean(old), 1)

    return {
        "pairs": len(counted),
        "enough_pairs": len(counted) >= PAIRS_NEEDED,
        "fixed_in_100": {g: round(mean(fixed(p[g]) for p in counted), 1) for g in GROUPS},
        "by_passes": {
            g: [round(mean(fixed(p[g], (n,)) for p in counted), 1) for n in PASSES] for g in GROUPS
        },
        "difference": round(middle, 1),
        "low": round(low, 1),
        "high": round(high, 1),
        "verdict": verdict(
            middle,
            low,
            high,
            SMALLEST_DIFFERENCE,
            "confident mistakes are easier to fix",
            "confident mistakes are harder to fix",
        ),
        "known_facts_lost": {g: lost(g) for g in GROUPS},
        "old_mistake_in_100_tries": {g: came_back(g) for g in GROUPS},
    }


def seconds(answer: float, sample: float, lessons: Callable[[int], float]) -> float:
    """What a run takes, for time_one. lessons() is for three passes, and this does 1, 2 and 3."""
    groups = REPEATS * PAIRS_TO_READ / BLOCK * len(GROUPS)
    asking = len(PASSES) * 320 * answer + BLOCK * sample
    return groups * (lessons(BLOCK) * sum(PASSES) / PASSES[-1] + asking)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=["pick", "run", "report"])
    parser.add_argument("--brain", choices=["fake", "gemma"], default="fake")
    args = parser.parse_args()
    if args.step == "pick":
        pick(args.brain)
        return
    if args.brain == "gemma" and not files.rewordings_file().exists():
        raise SystemExit("Get good rewordings first: python -m experiment.reword")
    facts, sets = files.load_facts(args.brain), files.load_sets(args.brain)
    pairs, path = kept_pairs(args.brain, facts), files.mistakes_file(args.brain)
    if args.step == "run":
        if len(pairs) < PAIRS_NEEDED:
            print(f"Careful: the plan needs {PAIRS_NEEDED} pairs.")
        run(load_brain(args.brain), facts, sets, pairs, path)
    found = results(facts, sets["known"], pairs, files.read_jsonl(path))
    summary = files.RESULTS / f"mistakes-{args.brain}.json"
    summary.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
