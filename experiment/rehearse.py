"""The offline rehearsal. The dataset's answers stand in for people.

    python -m experiment.rehearse --brain fake --starts 2 --rounds 3
    python -m experiment.rehearse --brain gemma
    python -m experiment.rehearse --brain gemma --wrong 0.2 --arms own
    python -m experiment.rehearse --brain gemma --only 4

Three arms, each from several random starts with their own questions:

    own      picks what it's least sure about
    random   picks at random
    unknown  picks at random from what it gets wrong

Own against random shows if doubt finds more gaps. That's nearly settled before any
training, because doubt goes with being wrong. Own against unknown is the fair fight:
both teach it things it doesn't know, so only the choice of gaps is different.

Each start also trains once on nothing but facts it already knew. What gets lost there
is the price of training itself.

Every round is saved, so I can stop it and run the same command to carry on.
"""

import argparse
import json
import random
import shutil
import time
from dataclasses import replace
from pathlib import Path

from brain.answers import is_right
from brain.interface import Brain, Example, Question
from brain.training import build_rows, load_settings, train_once
from brain.uncertainty import pick_random, pick_round, signal_quality, uncertainty
from experiment import files, more_facts
from experiment.baseline import load_brain
from experiment.files import Fact

ARMS = ("own", "random", "unknown")
PER_ROUND = 10


def add_line(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


class Rehearsal:
    """One start: its own pool, and the 300 known facts every start shares."""

    def __init__(self, brain: Brain, facts: dict[str, Fact], sets: dict, start: int, wrong=0.0):
        self.brain, self.facts, self.start, self.wrong = brain, facts, start, wrong
        self.pool, self.known = sets["starts"][start], sets["known"]
        self.settings, self.note = load_settings(brain.name), files.tuning_note(brain.name)
        self.known_facts = [Example(facts[i].text, facts[i].best) for i in sets["replay"]]
        # Every arm of a start gets the same ones.
        self.practice_with = more_facts.practice(brain.name, sets, facts, self.settings, self.pool)
        self.first_said = self.ask(None)
        self.before = self.mark(self.first_said)

    def ask(self, adapter: Path | None) -> dict[str, str]:
        """Its answers to everything that's scored, in wordings it never trained on."""
        ids = self.pool + self.known
        said = self.brain.answer([self.facts[i].reworded for i in ids], adapter)
        return dict(zip(ids, said, strict=True))

    def mark(self, said: dict[str, str]) -> dict[str, bool]:
        return {i: is_right(answer, self.facts[i].gold) for i, answer in said.items()}

    def pick(self, arm: str, number: int, asked: list[str], adapter: Path | None):
        """The ids it picks, and for its own picks how unsure it was about each question."""
        left = [i for i in self.pool if i not in set(asked)]
        # The real model draws its random numbers per batch of questions. A new
        # order gives new batches, so every start gets its own luck.
        random.Random(f"{self.start} {number}").shuffle(left)
        pool = [Question(i, self.facts[i].text, self.facts[i].category) for i in left]
        texts = [q.text for q in pool]
        seed = self.start * 1000 + number
        if arm == "own":
            tries = self.brain.sample(texts, 10, adapter)
            doubt = {q.id: uncertainty(t) for q, t in zip(pool, tries, strict=True)}
            return pick_round(pool, doubt, PER_ROUND, seed=seed), doubt
        if arm == "unknown":
            best = self.brain.answer(texts, adapter)
            pool = [
                q for q, b in zip(pool, best, strict=True) if not is_right(b, self.facts[q.id].gold)
            ]
        return pick_random(pool, PER_ROUND, seed=seed), {}

    def taught(self, id: str) -> str:
        """The right answer, or a wrong one some of the time, like real people."""
        fact, luck = self.facts[id], random.Random(f"{self.start} {id}")
        if luck.random() >= self.wrong:
            return fact.gold[0]
        others = [
            f.gold[0] for f in self.facts.values() if f.category == fact.category and f.id != id
        ]
        return luck.choice(others)

    def train(self, asked: list[str]) -> Path:
        lessons = [Example(self.facts[i].text, self.taught(i)) for i in asked]
        rows = build_rows(lessons, self.practice_with, self.settings)
        return train_once(self.brain, rows, self.settings, files.ADAPTERS)

    def practice(self, asked: int) -> Path:
        """As much training as that many questions would take, with nothing new in it."""
        if self.settings.stay_close:
            # Facts it knows in place of the lessons, and the rest as always.
            line = list(self.known_facts)
            random.Random(self.start).shuffle(line)
            old = [line[i % len(line)] for i in range(asked)]
            rows = build_rows(old, self.practice_with, self.settings)
            return train_once(self.brain, rows, self.settings, files.ADAPTERS)
        count = asked * (1 + self.settings.known_per_new)
        old = [self.known_facts[i % len(self.known_facts)] for i in range(count)]
        random.Random(self.start).shuffle(old)
        rows = build_rows(old, [], replace(self.settings, known_per_new=0))
        return train_once(self.brain, rows, self.settings, files.ADAPTERS)

    def measure(self, after: dict[str, bool], asked: list[str]) -> dict:
        gaps = [i for i in asked if not self.before[i]]
        return {
            "gaps": len(gaps),
            "gaps_learned": sum(after[i] for i in gaps),
            "gained": sum(after[i] and not self.before[i] for i in self.pool),
            "lost": sum(self.before[i] and not after[i] for i in self.pool),
            "known_lost": sum(self.before[i] and not after[i] for i in self.known),
            "known_total": sum(self.before[i] for i in self.known),
        }

    def play(self, arm: str, rounds: int, path: Path, answers: Path, saved: list[dict]) -> None:
        asked = [id for row in saved for id in row["picked"]]
        adapter = self.train(asked) if asked and len(saved) < rounds else None
        now = self.mark(self.ask(adapter)) if adapter else self.before
        for number in range(len(saved) + 1, rounds + 1):
            began = time.monotonic()
            picked, doubt = self.pick(arm, number, asked, adapter)
            right_now = [now[i] for i in doubt]
            both = len(set(right_now)) == 2  # the score needs some it knows and some it doesn't
            quality = round(signal_quality(list(doubt.values()), right_now), 3) if both else None
            asked += picked
            previous, adapter = adapter, self.train(asked)
            said = self.ask(adapter)
            now = self.mark(said)
            row = {
                "arm": arm,
                "start": self.start,
                "round": number,
                "asked": len(asked),
                "picked": picked,
                **self.measure(now, asked),
                **self.note,
                "signal": quality,
                "seconds": round(time.monotonic() - began, 1),
            }
            # The answers go first. If it stops in between, the round runs again
            # and the later line counts.
            add_line(
                answers, {"arm": arm, "round": number, **self.note, "said": said, "doubt": doubt}
            )
            add_line(path, row)
            print(
                f"start {self.start}, {arm}, {len(asked)} asked: {row['gaps']} were gaps, "
                f"{row['gaps_learned']} learned, {row['lost'] + row['known_lost']} lost, "
                f"{row['seconds']} s",
                flush=True,
            )
            # An add-on is around 20 MB and there are hundreds. If I ever need
            # an old one again, the same lessons make the same one.
            if previous:
                shutil.rmtree(previous, ignore_errors=True)

    def play_practice(self, rounds: int, path: Path, answers: Path) -> None:
        asked = rounds * PER_ROUND
        said = self.ask(self.practice(asked))
        add_line(
            answers,
            {"arm": "practice", "round": rounds, **self.note, "said": said, "doubt": {}},
        )
        row = {
            "arm": "practice",
            "start": self.start,
            "round": rounds,
            "asked": asked,
            "picked": [],
            **self.note,
        }
        add_line(path, row | self.measure(self.mark(said), []))

    def check_the_original(self, answers: Path) -> None:
        """Ask the untrained model again at the end. Any change here is noise, not learning."""
        said = self.ask(None)
        changed = sum(said[i] != self.first_said[i] for i in said)
        add_line(
            answers,
            {"arm": "original", "round": 0, **self.note, "said": said, "changed": changed},
        )
        print(f"start {self.start}: {changed} of {len(said)} answers changed with no training")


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
    brain = load_brain(args.brain)
    facts, sets = files.load_all_facts(args.brain), files.load_sets(args.brain)
    # All arms of one start before the next start, so stopping early still
    # leaves complete comparisons.
    for start in range(args.starts) if args.only is None else [args.only]:
        path = files.rehearsal_file(args.brain, start, args.wrong)
        answers = files.answers_file(args.brain, start, args.wrong)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = files.read_jsonl(path) if path.exists() else []
        rehearsal = Rehearsal(brain, facts, sets, start, args.wrong)
        if not answers.exists():
            first = {"arm": "original", "round": 0, **rehearsal.note}
            add_line(answers, first | {"said": rehearsal.first_said})
        for arm in args.arms:
            saved = [r for r in rows if r["arm"] == arm]
            rehearsal.play(arm, args.rounds, path, answers, saved)
        if not args.wrong and not any(r["arm"] == "practice" for r in rows):
            rehearsal.play_practice(args.rounds, path, answers)
        rehearsal.check_the_original(answers)


if __name__ == "__main__":
    main()
