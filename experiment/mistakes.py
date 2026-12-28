"""Is a confident mistake easier to fix? CONFIDENT_MISTAKES.md has the rules.

python -m experiment.mistakes pick --brain gemma      pair them up and write the reading sheet
python -m experiment.mistakes run --brain gemma       teach them, needs a GPU
python -m experiment.mistakes report --brain gemma

In between, every question in the sheet gets a yes or no in the keep column, and the
finished rows go into checked_mistakes.csv.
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
from experiment import files, more_facts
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


def marked_right(answer: str, fact: Fact) -> bool:
    """also_right only counts when it's the whole answer. "Harris" is fine for Kamala
    Harris, but "Ed Harris" isn't."""
    return is_right(answer, fact.gold) or clean(answer) in map(clean, fact.also_right)


def usable_mistake(fact: Fact) -> bool:
    said = clean(fact.best)
    return not (
        any(marked_right(answer, fact) for answer in [fact.best, *fact.samples])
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


def pick(brain: str, count: int) -> None:
    """Pairs up to this many. Asking for more later keeps the first ones and adds a sheet."""
    facts, old = files.load_facts(brain), files.load_mistake_pairs(brain)
    copies = near_copies({f.id: f.text for f in facts.values()}, files.load_gold())
    pairs = make_pairs([f for f in facts.values() if f.id not in copies], count)
    if pairs[: len(old)] != old or len(pairs) == len(old):
        raise SystemExit(f"There are {len(old)} pairs already, and this wouldn't add to them.")
    sheet = files.DATA / f"mistakes-to-read-{brain}-from-{len(old) + 1}.csv"
    # Without a good rewording it can't be tested, so there's no point checking it.
    to_check = [
        pair
        for pair in pairs[len(old) :]
        if all(is_real_rewording(facts[id].reworded) for id in pair.values())
    ]
    write_sheet(facts, to_check, sheet)
    pairs_path = files.mistake_pairs_file(brain)
    pairs_path.write_text(json.dumps(pairs, indent=1), encoding="utf-8")
    print(f"Paired {len(pairs)}, {len(to_check)} new ones to check. They're in {sheet}.")
    print(f"Fill in keep and add the rows to {files.CHECKED}.")


def write_sheet(facts: dict[str, Fact], pairs: list[dict[str, str]], path: Path) -> None:
    """In a mixed order, with nothing in it about the groups or what the model said."""
    ids = sorted(id for pair in pairs for id in pair.values())
    random.Random(1).shuffle(ids)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "question", "right_answers", "also_right", "keep"])
        for id in ids:
            writer.writerow([id, facts[id].text, " / ".join(facts[id].gold), "", ""])


def read_checked(facts: dict[str, Fact]) -> tuple[dict[str, Fact], set[str]]:
    """The facts with their corrected answers, and which questions got a yes."""
    with open(files.CHECKED, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    keep = {row["id"]: row["keep"].strip().lower() for row in rows}
    unread = [id for id, word in keep.items() if word not in ("yes", "no")]
    if unread:
        raise SystemExit(f"{len(unread)} checked questions don't have a yes or no yet.")

    def answers(cell: str) -> list[str]:
        return [answer.strip() for answer in cell.split(" / ") if answer.strip()]

    corrected = {
        row["id"]: replace(
            facts[row["id"]],
            gold=answers(row["right_answers"]),
            also_right=answers(row["also_right"]),
        )
        for row in rows
        if row["id"] in facts
    }
    return facts | corrected, {id for id, word in keep.items() if word == "yes"}


def kept_pairs(brain: str, facts: dict[str, Fact], yes: set[str]) -> list[dict[str, str]]:
    """Both got a yes, are still mistakes, and have a real rewording to test with."""

    def good(id: str) -> bool:
        return (
            id in yes
            and id in facts
            and usable_mistake(facts[id])
            and is_real_rewording(facts[id].reworded)
        )

    pairs = files.load_mistake_pairs(brain)
    kept = [pair for pair in pairs if all(good(id) for id in pair.values())]
    print(f"{len(kept)} of {len(pairs)} pairs are left")
    return kept


def blocks(pairs: list[dict[str, str]]) -> list[list[dict[str, str]]]:
    """About 20 pairs each, dealt out like cards so the sizes are nearly the same."""
    count = max(1, round(len(pairs) / BLOCK))
    return [pairs[i::count] for i in range(count)]


def run(brain: Brain, facts: dict[str, Fact], sets: dict, pairs: list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    note = files.tuning_note(brain.name)
    done = files.read_jsonl(path) if path.exists() else []
    known = sets["known"]
    everyone = [id for pair in pairs for id in pair.values()]
    if not done:
        ids = everyone + known
        said = brain.answer([facts[i].reworded for i in ids])
        add_line(path, {"group": "before", **note, "said": dict(zip(ids, said, strict=True))})
    finished = {(r["repeat"], r["block"], r["group"], r["passes"]) for r in done if "block" in r}

    for repeat in range(REPEATS):
        for number, block in enumerate(blocks(pairs)):
            # Both groups get the same known facts, so the lessons are the only difference.
            replay = more_facts.practice(brain.name, sets, facts, load_settings(brain.name))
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
                            **note,
                            "said": dict(zip(ids + known, said, strict=True)),
                            "tries": tries,
                        },
                    )
                    right = sum(marked_right(said[i], facts[id]) for i, id in enumerate(ids))
                    print(
                        f"repeat {repeat}, block {number}, {group}, {passes} passes: "
                        f"fixed {right} of {len(ids)}",
                        flush=True,
                    )
                    shutil.rmtree(adapter, ignore_errors=True)


def results(facts: dict[str, Fact], known: list[str], pairs: list, rows: list[dict]) -> dict:
    def right(row: dict, id: str) -> bool:
        return marked_right(row["said"][id], facts[id])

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


def without_held_mistakes(
    brain: str, facts: dict[str, Fact], sets: dict, pairs: list[dict[str, str]]
) -> list[dict[str, str]]:
    """Leaves out pairs where an old mistake is also an answer the training holds in place.
    That's more of the sure ones, so it could make them look harder to fix."""
    ids = more_facts.practice_ids(brain, sets, facts, load_settings(brain))
    held = {clean(facts[i].best) for i in ids}
    return [p for p in pairs if not any(clean(facts[i].best) in held for i in p.values())]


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
    parser.add_argument("--pairs", type=int, default=PAIRS_TO_READ, help="for pick")
    args = parser.parse_args()
    if args.step == "pick":
        pick(args.brain, args.pairs)
        return
    if args.brain == "gemma" and not files.rewordings_file().exists():
        raise SystemExit("Get good rewordings first: python -m experiment.reword")
    if args.brain == "gemma" and not files.settings_file("gemma").exists():
        raise SystemExit("Freeze the training settings first: python -m experiment.tune")
    facts, sets = files.load_all_facts(args.brain), files.load_sets(args.brain)
    facts, yes = read_checked(facts)
    pairs, path = kept_pairs(args.brain, facts, yes), files.mistakes_file(args.brain)
    if args.step == "run":
        if len(pairs) < PAIRS_NEEDED:
            print(f"Careful: the plan needs {PAIRS_NEEDED} pairs.")
        run(load_brain(args.brain), facts, sets, pairs, path)
    rows = files.read_jsonl(path)
    found = files.tuning_note(args.brain) | results(facts, sets["known"], pairs, rows)
    fewer = without_held_mistakes(args.brain, facts, sets, pairs)
    if len(fewer) > 1:
        again = results(facts, sets["known"], fewer, rows)
        kept = ("pairs", "difference", "low", "high")
        found["without_held_mistakes"] = {k: again[k] for k in kept}
    summary = files.RESULTS / f"mistakes-{args.brain}.json"
    summary.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
