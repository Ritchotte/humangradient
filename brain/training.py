"""Turning agreed answers into training rows, and never training the same thing twice."""

import hashlib
import json
import os
import shutil
import uuid
from dataclasses import asdict, replace
from pathlib import Path

from brain.interface import Brain, Example, Settings

# Change this when a change to the training code should make old add-ons stale.
CODE_VERSION = 2


# The same fact asked eight ways, so it learns the fact and not one sentence.
# The wording used for scoring is never in here.
WORDINGS = [
    "{q}",
    "Question: {q}",
    "Quick question. {q}",
    "Trivia time! {q}",
    "Can you tell me this? {q}",
    "{q} Keep it short.",
    "I'm doing a quiz. {q}",
    "Someone just asked me: {q}",
]

# For scoring only, when the model couldn't reword a question well itself.
HELD_OUT = "Here's one for you. {q}"


def build_rows(
    lessons: list[Example], known: list[Example], settings: Settings | None = None
) -> list[Example]:
    """Every lesson in several wordings, mixed with facts it already knows.

    The known facts are there to limit forgetting. They come from their own set,
    never from the ones used to measure forgetting.
    """
    settings = settings or Settings()
    wanted = len(lessons) * settings.known_per_new
    mixed = [known[i % len(known)] for i in range(wanted)] if known else []
    return [
        Example(wording.format(q=example.text), example.answer)
        for example in lessons + mixed
        for wording in WORDINGS[: settings.wordings]
    ]


def load_settings(brain: str) -> Settings:
    """The tuned settings once they're frozen, or my starting guesses before that."""
    path = Path(f"results/settings-{brain}.json")
    return (
        Settings(**json.loads(path.read_text("utf-8"))["chosen"]) if path.exists() else Settings()
    )


def scramble(lessons: list[Example]) -> list[Example]:
    """Same questions, answers moved along by one. Training on nonsense.

    Whatever this changes inside the model is what any training would change,
    so the brain view only shows features that moved more than this.
    """
    answers = [e.answer for e in lessons]
    return [Example(e.text, a) for e, a in zip(lessons, answers[1:] + answers[:1], strict=True)]


def run_key(rows: list[Example], brain: Brain, settings: Settings) -> str:
    """The same answers, settings, model and code always give the same key."""
    used = asdict(settings)
    if settings.strength == 1:
        del used["strength"]  # so add-ons from before this setting keep their key
    everything = {
        "rows": [asdict(r) for r in rows],
        "settings": used,
        "brain": brain.name,
        "code": CODE_VERSION,
    }
    return hashlib.sha256(json.dumps(everything, sort_keys=True).encode()).hexdigest()[:24]


def train_once(brain: Brain, rows: list[Example], settings: Settings, folder: Path) -> Path:
    """Train, or reuse the result if this exact training already finished.

    It trains in a temporary folder and renames it at the end. A rename happens
    all at once, so a crash can never leave a half finished add-on that looks done.
    """
    finished = folder / run_key(rows, brain, settings)
    if finished.exists():
        return finished
    folder.mkdir(parents=True, exist_ok=True)
    unfinished = folder / f"unfinished-{uuid.uuid4().hex}"
    try:
        if settings.strength == 1:
            brain.train(rows, unfinished, settings)
        else:
            full = train_once(brain, rows, replace(settings, strength=1), folder)
            brain.weaken(full, settings.strength, unfinished)
        os.rename(unfinished, finished)
    except OSError:
        # Another worker finished the same training first. Its result is the same.
        if not finished.exists():
            raise
    finally:
        shutil.rmtree(unfinished, ignore_errors=True)
    return finished
