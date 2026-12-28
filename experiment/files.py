"""Where things are saved, and how to read and write them."""

import json
from dataclasses import dataclass, field
from pathlib import Path

from brain.interface import Question
from brain.training import HELD_OUT

DATA = Path("data")  # downloaded or built, not in git
RESULTS = Path("results")  # every run, good and bad

QUESTIONS = DATA / "questions.jsonl"  # no right answers in this one
GOLD = DATA / "gold_answers.jsonl"
DROPPED = Path("experiment/dropped.csv")
CHECKED = Path("experiment/checked_mistakes.csv")  # the finished sheets for mistakes.py
ADAPTERS = DATA / "adapters"
DEMO = Path("api/data/demo.json")
CHECKS = DATA / "checks.json"  # not in git, see load_checks()


def mintaka_file(part: str) -> Path:
    return DATA / f"mintaka_{part}.json"


# The brain's name is in these file names so pretend results can never be
# mixed up with real ones.
def baseline_file(brain: str) -> Path:
    return RESULTS / f"baseline-{brain}.jsonl"


def rewordings_file() -> Path:
    return RESULTS / "rewordings.jsonl"


def more_asked_file(brain: str) -> Path:
    return RESULTS / f"more-asked-{brain}.jsonl"


def more_facts_file(brain: str) -> Path:
    return RESULTS / f"more-facts-{brain}.jsonl"


def pool_file(brain: str) -> Path:
    return DATA / f"pool-{brain}.json"


def review_file(brain: str) -> Path:
    return DATA / f"review-{brain}.csv"


def rehearsal_file(brain: str, start: int, wrong: float = 0) -> Path:
    """One file for each start, so several machines can each do one."""
    noisy = f"-wrong{round(wrong * 100)}" if wrong else ""
    return RESULTS / f"rehearsal-{brain}{noisy}" / f"start-{start}.jsonl"


def answers_file(brain: str, start: int, wrong: float = 0) -> Path:
    """What it said to every question, every round. Everything else can be worked out again."""
    return rehearsal_file(brain, start, wrong).with_name(f"answers-{start}.jsonl")


def load_rehearsal(brain: str, wrong: float = 0) -> list[dict]:
    folder = rehearsal_file(brain, 0, wrong).parent
    return [row for file in sorted(folder.glob("start-*.jsonl")) for row in read_jsonl(file)]


def mistake_pairs_file(brain: str) -> Path:
    return DATA / f"mistake-pairs-{brain}.json"


def load_mistake_pairs(brain: str) -> list[dict[str, str]]:
    path = mistake_pairs_file(brain)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def mistakes_file(brain: str) -> Path:
    return RESULTS / f"mistakes-{brain}.jsonl"


def settings_file(brain: str) -> Path:
    return RESULTS / f"settings-{brain}.json"


def tuning_note(brain: str) -> dict[str, str]:
    """Goes on every result made with settings that didn't pass tuning. Empty if they did."""
    path = settings_file(brain)
    note = json.loads(path.read_text("utf-8")).get("careful") if path.exists() else None
    return {"careful": note} if note else {}


def tries_file(brain: str) -> Path:
    return RESULTS / f"tune-{brain}.jsonl"


def checks_file(brain: str) -> Path:
    return RESULTS / f"checks-{brain}.json"


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def load_questions() -> list[Question]:
    return [Question(**row) for row in read_jsonl(QUESTIONS)]


def load_gold() -> dict[str, list[str]]:
    return {row["id"]: row["answers"] for row in read_jsonl(GOLD)}


@dataclass(frozen=True)
class Fact:
    """Everything known about one question, joined from the three files."""

    id: str
    text: str
    category: str
    gold: list[str]
    reworded: str
    best: str
    samples: list[str]
    also_right: list[str] = field(default_factory=list)  # only the confident-mistake test has these


def load_baseline(brain: str) -> list[dict]:
    """Its answers. The scoring wordings come from reword.py once that has run."""
    rows = read_jsonl(baseline_file(brain))
    if brain == "fake" or not rewordings_file().exists():
        return rows
    better = {row["id"]: row["reworded"] for row in read_jsonl(rewordings_file())}
    return [row | {"reworded": better[row["id"]]} for row in rows if row["id"] in better]


def load_facts(brain: str) -> dict[str, Fact]:
    gold = load_gold()
    asked = {row["id"]: row for row in load_baseline(brain)}
    return {
        q.id: Fact(
            q.id,
            q.text,
            q.category,
            gold[q.id],
            asked[q.id]["reworded"],
            asked[q.id]["best"],
            asked[q.id]["samples"],
        )
        for q in load_questions()
        if q.id in asked
    }


def load_more_facts(brain: str) -> dict[str, Fact]:
    """What more_facts.py found. Only for practice and for measuring forgetting."""
    path = more_facts_file(brain)
    return {row["id"]: Fact(**row) for row in read_jsonl(path)} if path.exists() else {}


def load_all_facts(brain: str) -> dict[str, Fact]:
    """With everything more_facts.py asked, also what it got wrong. Those have the plain
    frame for a rewording, so they never get scored."""
    path = more_asked_file(brain)
    asked = {
        r["id"]: Fact(
            r["id"],
            r["text"],
            r["category"],
            r["gold"],
            HELD_OUT.format(q=r["text"]),
            r["best"],
            r["samples"],
        )
        for r in (read_jsonl(path) if path.exists() else [])
    }
    return load_facts(brain) | asked | load_more_facts(brain)


def load_sets(brain: str) -> dict:
    return json.loads(pool_file(brain).read_text(encoding="utf-8"))


def load_checks() -> list[dict]:
    """The easy questions used to spot people who aren't trying.

    The demo's are in this repository for anyone to read, so the public run needs
    its own in data/checks.json, written the same way.
    """
    file = CHECKS if CHECKS.exists() else DEMO
    questions = json.loads(file.read_text(encoding="utf-8"))["questions"]
    return [q for q in questions if q["set"] == "check"]
