"""The offline rehearsal. The dataset's answers stand in for people.

    python -m experiment.rehearse --brain fake --starts 2 --rounds 3
    python -m experiment.rehearse --brain gemma
    python -m experiment.rehearse --brain gemma --starts 3 --wrong 0.2
    python -m experiment.rehearse --brain gemma --only 4

Three arms, each from several random starts:

    own      picks what it's least sure about
    random   picks at random
    cheater  only picks what it really gets wrong, to show the most that's possible

Every round is saved, so I can stop it and run the same command to carry on.
"""

import argparse
import json
import random
import shutil
import time
from pathlib import Path

from brain.answers import is_right
from brain.interface import Brain, Example, Question
from brain.training import build_rows, load_settings, train_once
from brain.uncertainty import pick_random
from experiment import files
from experiment.baseline import load_brain
from experiment.files import Fact

ARMS = ("own", "random", "cheater")
PER_ROUND = 10


class Rehearsal:
    def __init__(self, brain: Brain, facts: dict[str, Fact], sets: dict[str, list[str]], wrong=0.0):
        self.brain, self.facts, self.sets, self.wrong = brain, facts, sets, wrong
        self.settings = load_settings(brain.name)
        self.replay = [Example(facts[i].text, facts[i].best) for i in sets["replay"]]
        self.scored = sets["pool"] + sets["known"]
        self.before = self.score(None)

    def score(self, adapter: Path | None) -> dict[str, bool]:
        """What it gets right, in wordings it never trained on."""
        best = self.brain.answer([self.facts[i].reworded for i in self.scored], adapter)
        return {i: is_right(b, self.facts[i].gold) for i, b in zip(self.scored, best, strict=True)}

    def pick(self, arm: str, start: int, number: int, asked: list[str], adapter: Path | None):
        left = [i for i in self.sets["pool"] if i not in set(asked)]
        # The real model draws its random numbers per batch of questions. A new
        # order gives new batches, so every start gets its own luck.
        random.Random(f"{start} {number}").shuffle(left)
        pool = [Question(i, self.facts[i].text, self.facts[i].category) for i in left]
        seed = start * 1000 + number
        if arm == "own":
            return self.brain.choose(pool, PER_ROUND, seed=seed, adapter=adapter)
        if arm == "cheater":
            best = self.brain.answer([q.text for q in pool], adapter)
            pool = [
                q for q, b in zip(pool, best, strict=True) if not is_right(b, self.facts[q.id].gold)
            ]
        return pick_random(pool, PER_ROUND, seed=seed)

    def taught(self, start: int, id: str) -> str:
        """The right answer, or a wrong one some of the time, like real people."""
        fact, luck = self.facts[id], random.Random(f"{start} {id}")
        if luck.random() >= self.wrong:
            return fact.gold[0]
        others = [
            f.gold[0] for f in self.facts.values() if f.category == fact.category and f.id != id
        ]
        return luck.choice(others)

    def train(self, start: int, asked: list[str]) -> Path:
        lessons = [Example(self.facts[i].text, self.taught(start, i)) for i in asked]
        rows = build_rows(lessons, self.replay, self.settings)
        return train_once(self.brain, rows, self.settings, files.ADAPTERS)

    def measure(self, adapter: Path, asked: list[str]) -> dict:
        after, pool, known = self.score(adapter), self.sets["pool"], self.sets["known"]
        return {
            "gained": sum(after[i] and not self.before[i] for i in pool),
            "lost": sum(self.before[i] and not after[i] for i in pool),
            "known_lost": sum(self.before[i] and not after[i] for i in known),
            "known_total": sum(self.before[i] for i in known),
            "lessons_right": sum(after[i] for i in asked),
        }

    def play(self, arm: str, start: int, rounds: int, path: Path, saved: list[dict]) -> None:
        asked = [id for row in saved for id in row["picked"]]
        adapter = self.train(start, asked) if asked and len(saved) < rounds else None
        for number in range(len(saved) + 1, rounds + 1):
            began = time.monotonic()
            picked = self.pick(arm, start, number, asked, adapter)
            asked += picked
            previous, adapter = adapter, self.train(start, asked)
            row = {
                "arm": arm,
                "start": start,
                "round": number,
                "asked": len(asked),
                "picked": picked,
                **self.measure(adapter, asked),
                "seconds": round(time.monotonic() - began, 1),
            }
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(
                f"start {start}, {arm}, {len(asked)} asked: "
                f"{row['gained']} gained, {row['lost']} lost, {row['seconds']} s",
                flush=True,
            )
            # An add-on is around 20 MB and there are hundreds. If I ever need
            # an old one again, the same lessons make the same one.
            if previous:
                shutil.rmtree(previous, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--brain", choices=["fake", "gemma"], default="fake")
    parser.add_argument("--starts", type=int, default=10)
    parser.add_argument("--only", type=int, help="do just this start, to share them out")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--wrong", type=float, default=0, help="share of wrong lessons, like 0.2")
    args = parser.parse_args()

    if args.brain == "gemma" and not files.settings_file("gemma").exists():
        raise SystemExit("Freeze the training settings first: python -m experiment.tune")
    rehearsal = Rehearsal(
        load_brain(args.brain),
        files.load_facts(args.brain),
        files.load_sets(args.brain),
        args.wrong,
    )
    # All arms of one start before the next start, so stopping early still
    # leaves complete comparisons.
    for start in range(args.starts) if args.only is None else [args.only]:
        path = files.rehearsal_file(args.brain, start, args.wrong)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = files.read_jsonl(path) if path.exists() else []
        for arm in args.arms:
            saved = [r for r in rows if r["arm"] == arm]
            rehearsal.play(arm, start, args.rounds, path, saved)


if __name__ == "__main__":
    main()
