"""A pretend model, so everything runs on any laptop in seconds.

It says nothing about how a real model behaves. It only has to be repeatable
and act roughly right: steady on what it "knows", scattered on what it doesn't,
sometimes sure of itself and wrong, and able to learn, forget and crash.
"""

import json
import random
import time
from pathlib import Path

from brain.interface import Brain, Example, Features, Settings

REWORDED = "Put another way: "
LAYERS = (13, 17)
FEATURES_PER_LAYER = 400


class FakeBrain(Brain):
    name = "fake"

    def __init__(
        self,
        knows: dict[str, str],
        guesses: list[str],
        rewordings: dict[str, str] | None = None,
        seed=0,
        seconds=0.0,
    ):
        """knows is question -> answer for what it gets right from the start.

        guesses are answers it picks from when it doesn't know. rewordings maps
        another wording to the original, since it can't really read.
        """
        self.knows = knows
        self.guesses = sorted(set(guesses))
        self.rewordings = rewordings or {}
        self.seed = seed
        self.seconds = seconds  # how long training pretends to take
        self.failures = 0  # how many times training should crash

    # Seeding from the question text gives the same behaviour on every run and
    # in any order. Python's own hash() changes between runs, so I don't use it.
    def _random(self, *parts) -> random.Random:
        return random.Random(f"{self.seed} {parts}")

    def _original(self, text: str) -> str:
        return self.rewordings.get(text, text.removeprefix(REWORDED))

    def reword(self, texts):
        return [REWORDED + text for text in texts]

    def _best(self, text: str, adapter: Path | None) -> tuple[str, float]:
        """Its favourite answer and how often it sticks to it."""
        text = self._original(text)
        if adapter:
            saved = json.loads((adapter / "fake.json").read_text(encoding="utf-8"))
            if text in saved["learned"]:
                return saved["learned"][text], 0.85
            if text in saved["forgot"]:
                return self._random("forgot", text).choice(self.guesses), 0.3
        if text in self.knows:
            return self.knows[text], 0.9
        rng = self._random("wrong", text)
        return rng.choice(self.guesses), rng.choice([0.1, 0.3, 1.0])

    def answer(self, texts, adapter=None):
        return [self._best(text, adapter)[0] for text in texts]

    def sample(self, texts, n, adapter=None):
        results = []
        for text in texts:
            best, steady = self._best(text, adapter)
            rng = self._random("sample", text, adapter.name if adapter else "")
            results.append(
                [best if rng.random() < steady else rng.choice(self.guesses) for _ in range(n)]
            )
        return results

    def train(self, rows: list[Example], folder: Path, settings: Settings) -> None:
        time.sleep(self.seconds)
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError("The pretend model was told to fail")
        lessons = {self._original(r.text): r.answer for r in rows if r.teach}
        learned = {t: a for t, a in lessons.items() if self._random("learn", t, a).random() < 0.9}
        forgot = [
            t
            for t in self.knows
            if t not in lessons and self._random("forget", t, len(lessons)).random() < 0.03
        ]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "fake.json").write_text(
            json.dumps({"learned": learned, "forgot": forgot}), encoding="utf-8"
        )

    def weaken(self, adapter: Path, strength: float, folder: Path) -> None:
        saved = json.loads((adapter / "fake.json").read_text(encoding="utf-8"))
        learned = {
            t: a for t, a in saved["learned"].items() if self._random("weak", t).random() < strength
        }
        forgot = [t for t in saved["forgot"] if self._random("weak", t).random() < strength]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "fake.json").write_text(
            json.dumps({"learned": learned, "forgot": forgot}), encoding="utf-8"
        )

    def features(self, texts, adapter=None) -> Features:
        values = {
            (layer, i): self._random("feature", layer, i).random()
            for layer in LAYERS
            for i in range(FEATURES_PER_LAYER)
        }
        if adapter:
            saved = json.loads((adapter / "fake.json").read_text(encoding="utf-8"))
            for text, answer in saved["learned"].items():
                rng = self._random("moved", text, answer)
                for _ in range(5):
                    values[rng.choice(LAYERS), rng.randrange(FEATURES_PER_LAYER)] += rng.gauss(0, 1)
        return values
