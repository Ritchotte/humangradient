"""The rules people's answers go through. No database in here, so they're easy to test."""

import re
import unicodedata
from pathlib import Path

from brain.answers import clean, is_dont_know

NEED = 2  # two people agreeing settles a question
MOST = 5  # and I never ask more than this many
MAX_LENGTH = 60
CHECK_EVERY = 5  # one question in five is one I know the answer to

LINK = re.compile(r"https?:|www\.|\w\.(com|net|org|io|ru|xyz)\b|@", re.IGNORECASE)
NOT = {"not", "never", "no", "isnt", "or", "than", "wasnt"}
BLOCKED = {
    line.strip()
    for line in (Path(__file__).parent / "blocked_words.txt").read_text("utf-8").splitlines()
    if line.strip() and not line.startswith("#")
}


def fuller(a: str, b: str) -> str | None:
    """If two people mean the same answer, the more complete one. Otherwise None.

    "Obama" and "Barack Obama" match, since a last name is how people say it. It
    has to end the same way: "George Washington" isn't "George Washington Carver",
    and "definitely not Paris" isn't "Paris".
    """
    short, long = sorted([clean(a), clean(b)], key=len)
    if short == long:
        return a
    extra = long.removesuffix(f" {short}").split()
    if long.endswith(f" {short}") and len(short) >= 4 and len(extra) <= 2:
        if not NOT & set(extra):
            return max(a, b, key=len)
    return None


def decide(answers: list[str]) -> tuple[str, str | None]:
    """'agreed' with the answer, 'dropped', or still 'open'.

    The plan was to ask three people and see if two agree. Stopping as soon as
    two agree gives the same decision, since a third person can't outvote them.
    So the third only gets asked when the first two disagree.
    """
    different: list[str] = []
    for answer in answers[:MOST]:
        if is_dont_know(answer):
            continue
        for other in different:
            if agreed := fuller(other, answer):
                return "agreed", agreed
        different.append(answer)
    return ("dropped" if len(answers) >= MOST else "open"), None


def trusted(checks: list[bool]) -> bool:
    """Someone who misses most of the check questions stops counting."""
    return len(checks) < 2 or sum(checks) * 2 >= len(checks)


def problem_with(text: str) -> str | None:
    """Why an answer can't be accepted, in words for the visitor."""
    # Control characters and broken halves of emoji. Postgres refuses some of them.
    if any(unicodedata.category(c) in ("Cc", "Cs") for c in text):
        return "There's a character in there I can't read."
    if len(text) > MAX_LENGTH:
        return f"Keep it under {MAX_LENGTH} characters."
    if LINK.search(text):
        return "No links or addresses, please."
    if BLOCKED & set(clean(text).split()):
        return "Try that again without the swearing."
    if not clean(text):
        return "Type an answer, or press I don't know."
    return None
