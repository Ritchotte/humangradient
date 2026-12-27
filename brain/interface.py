"""The line between the project and whatever model is behind it.

Everything else talks to a Brain and never to a real model directly. That is
why the whole project runs and gets tested on a laptop with no GPU.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from brain.uncertainty import pick_round, uncertainty


@dataclass(frozen=True)
class Question:
    """A question as the model and the public see it.

    There is no right answer in here on purpose. Right answers live somewhere
    else, so code that only needs questions can't leak them.
    """

    id: str
    text: str
    category: str


@dataclass(frozen=True)
class Example:
    """One thing to learn: a question and the answer people agreed on."""

    text: str
    answer: str
    # Not in the printed form, because the training seed comes from that. So the same rows
    # get the same start and order with these on or off.
    teach: bool = field(default=True, repr=False)  # learn this answer
    keep: bool = field(default=False, repr=False)  # stay close to the original model here


@dataclass(frozen=True)
class Settings:
    """The best of the twelve I tried on Dec 24, 2026. tune.py decides, then freezes them."""

    learning_rate: float = 5e-5
    known_per_new: int = 5
    rank: int = 8
    passes: int = 3
    wordings: int = 8
    strength: float = 1.0  # below 1, a trained add-on is turned down before it's used
    stay_close: float = 0.0  # how much moving away from the original model costs, 0 is nothing
    close_on: str = "practice"  # where that counts: practice, everything or wide


# (layer, feature number) -> how active that feature was
Features = dict[tuple[int, int], float]


class Brain(ABC):
    """What every model has to do.

    adapter is the folder of a trained add-on. None means the original model.
    """

    name: str

    @abstractmethod
    def answer(self, texts: list[str], adapter: Path | None = None) -> list[str]:
        """The model's single best answer to each question. No randomness."""

    @abstractmethod
    def sample(self, texts: list[str], n: int, adapter: Path | None = None) -> list[list[str]]:
        """n answers to each question, with randomness, to see if they agree."""

    @abstractmethod
    def reword(self, texts: list[str]) -> list[str]:
        """The same questions in other words. Used for scoring, never for training."""

    @abstractmethod
    def train(self, rows: list[Example], folder: Path, settings: Settings) -> None:
        """Train a new add-on from the original model and save it in folder."""

    @abstractmethod
    def weaken(self, adapter: Path, strength: float, folder: Path) -> None:
        """Save a copy of an add-on in folder that changes the model by only this share."""

    @abstractmethod
    def features(self, texts: list[str], adapter: Path | None = None) -> Features:
        """How active each inside feature is on average over these questions."""

    def choose(
        self,
        pool: list[Question],
        k: int = 10,
        max_per_category: int = 2,
        samples: int = 10,
        seed: int = 0,
        adapter: Path | None = None,
    ) -> list[str]:
        """The ids of the k questions this model is least sure about."""
        answers = self.sample([q.text for q in pool], samples, adapter)
        scores = {q.id: uncertainty(a) for q, a in zip(pool, answers, strict=True)}
        return pick_round(pool, scores, k, max_per_category, seed)
