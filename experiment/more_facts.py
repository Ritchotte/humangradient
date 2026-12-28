"""More facts it already knows, to practise on and to measure forgetting with.

    python -m experiment.more_facts ask --brain gemma
    python -m experiment.more_facts reword --brain gemma

The first tuning forgot 10% to 12% whatever the settings were. It had only 189 different
old facts to practise on, so they came round again and again, and only 109 to measure
forgetting with.

ask goes through questions that nothing else here uses: the rest of Mintaka, and the kinds
I left out of the pool because the answers go out of date. Those are fine to practise on,
since training only repeats what it says already. reword writes the scoring wording for
the ones it knows well. After that, build_pool split deals them out.
"""

import argparse
import json
from collections.abc import Iterable
from dataclasses import asdict

from brain.answers import clean, is_right
from brain.interface import Brain, Example, Settings
from brain.training import HELD_OUT
from experiment import files
from experiment.baseline import load_brain
from experiment.build_pool import gold_answers, near_copies, why_not
from experiment.files import Fact
from experiment.reword import BATCH, Writer, reword

ONLY_PRACTICE = {"superlative", "difference"}
TRIES = 10


def to_ask() -> list[dict]:
    """New questions, without the ones that nearly copy a question I already have."""
    rows = []
    for part in ("train", "dev", "test"):
        for row in json.loads(files.mintaka_file(part).read_text(encoding="utf-8")):
            same_kind = part != "train" and why_not(row) is None
            if same_kind or why_not(row, ONLY_PRACTICE) is None:
                rows.append(
                    {
                        "id": row["id"],
                        "text": row["question"].strip(),
                        "category": row["category"],
                        "gold": gold_answers(row),
                        "can_measure": same_kind,
                    }
                )
    questions = {q.id: q.text for q in files.load_questions()}
    gold = files.load_gold() | {r["id"]: r["gold"] for r in rows}
    texts = questions | {r["id"]: r["text"] for r in rows}
    copies = near_copies(texts, gold, first=questions.keys())
    return [r for r in rows if r["id"] not in copies]


def ask(brain: Brain, rows: list[dict]) -> list[dict]:
    """Its answer to each, and ten tries at the ones it got right."""
    answers = brain.answer([r["text"] for r in rows])
    rows = [r | {"best": best, "samples": []} for r, best in zip(rows, answers, strict=True)]
    right = [r for r in rows if is_right(r["best"], r["gold"])]
    tries = brain.sample([r["text"] for r in right], TRIES)
    for row, samples in zip(right, tries, strict=True):
        row["samples"] = samples
    return rows


def known_well(row: dict) -> bool:
    return sum(is_right(s, row["gold"]) for s in row["samples"]) >= 0.9 * TRIES


def with_rewordings(ask_writer, rows: list[dict]) -> list[Fact]:
    """The ones it got right. Only what can measure forgetting needs a real rewording."""
    right = [r for r in rows if is_right(r["best"], r["gold"])]
    measure = [r for r in right if r["can_measure"] and known_well(r)]
    better: dict[str, str] = {}
    for i in range(0, len(measure), BATCH):
        group = measure[i : i + BATCH]
        new = reword(ask_writer, [r["text"] for r in group], [r["gold"] for r in group])
        better |= {r["id"]: n["reworded"] for r, n in zip(group, new, strict=True)}
        print(f"{i + len(group)} of {len(measure)} reworded", flush=True)
    return [
        Fact(
            r["id"],
            r["text"],
            r["category"],
            r["gold"],
            better.get(r["id"], HELD_OUT.format(q=r["text"])),
            r["best"],
            r["samples"],
        )
        for r in right
    ]


def wide(brain: str, sets: dict[str, list[str]], facts: dict[str, Fact]) -> list[str]:
    """Everything asked here that can be held still in training, right or wrong.

    For holding the model still, not for teaching. Nothing in it has the same answer as a
    fact that gets measured, or the measuring would be too kind.
    """
    path = files.more_asked_file(brain)
    if not path.exists():
        return sets["replay"]
    measured = {clean(a) for i in sets["forgetting"] + sets["known"] for a in facts[i].gold}
    return [
        r["id"]
        for r in files.read_jsonl(path)
        if r["best"] and not measured & {clean(a) for a in [*r["gold"], r["best"]]}
    ]


def practice_ids(
    brain: str, sets: dict[str, list[str]], facts: dict[str, Fact], settings: Settings
) -> list[str]:
    """What gets mixed into training with these settings."""
    return wide(brain, sets, facts) if settings.close_on == "wide" else sets["replay"]


def practice(
    brain: str,
    sets: dict[str, list[str]],
    facts: dict[str, Fact],
    settings: Settings,
    taught: Iterable[str] = (),
) -> list[Example]:
    """The same as examples, without any whose answer is an old mistake on a taught question.

    Training keeps these answers in place. The more sure it was of a mistake, the more often
    that answer is in here, so leaving them in would favour teaching it what it's unsure of.
    """
    old = {clean(facts[i].best) for i in taught if not is_right(facts[i].best, facts[i].gold)}
    ids = practice_ids(brain, sets, facts, settings)
    return [Example(facts[i].text, facts[i].best) for i in ids if clean(facts[i].best) not in old]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=["ask", "reword"])
    parser.add_argument("--brain", choices=["fake", "gemma"], default="fake")
    args = parser.parse_args()
    asked, found = files.more_asked_file(args.brain), files.more_facts_file(args.brain)
    if args.step == "ask":
        rows = ask(load_brain(args.brain), to_ask())
        files.write_jsonl(asked, rows)
        right = [r for r in rows if r["samples"]]
        measure = sum(r["can_measure"] and known_well(r) for r in right)
        print(f"Asked {len(rows):,}. Right: {len(right):,}. Could measure forgetting: {measure}")
    else:
        facts = with_rewordings(Writer().ask, files.read_jsonl(asked))
        files.write_jsonl(found, [asdict(f) for f in facts])
        print(f"Saved {len(facts):,} facts in {found}")


if __name__ == "__main__":
    main()
