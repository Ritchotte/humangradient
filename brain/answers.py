"""Decide when two answers are the same answer.

These are plain text rules, not a second AI model. They're fast, they give the
same result every time, and I can explain any decision they make.
"""

import re
import unicodedata

DONT_KNOW = {
    "",
    "i dont know",
    "dont know",
    "unknown",
    "not sure",
    "im not sure",
    "no idea",
}


# People's first names that come in two versions.
SHORT_NAMES = {
    "ben": "benjamin",
    "bill": "william",
    "bob": "robert",
    "dan": "daniel",
    "dave": "david",
    "ed": "edward",
    "jim": "james",
    "joe": "joseph",
    "mike": "michael",
    "ted": "theodore",
    "tim": "timothy",
    "tom": "thomas",
}


def clean(text: str) -> str:
    """'The Beatles!' and 'beatles' both become 'beatles'."""
    # Split accented letters into letter + accent, then drop the accents.
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.casefold().replace("&", " and ")
    text = re.sub(r"['’.]", "", text)  # J.R.R. becomes jrr, don't becomes dont
    text = re.sub(r"[^\w]+|_", " ", text).strip()
    without_article = re.sub(r"^(the|a|an) ", "", text)
    return without_article


def is_dont_know(text: str) -> bool:
    return clean(text) in DONT_KNOW


def contains(longer: str, shorter: str) -> bool:
    """True if shorter appears in longer as whole words. Both must be cleaned.

    Very short answers are skipped. The movie "It" is inside far too many
    sentences to count as a match.
    """
    return len(shorter) >= 4 and f" {shorter} " in f" {longer} "


def is_right(answer: str, right_answers: list[str]) -> bool:
    """Strict: the full right answer has to be in there.

    "Kentwood, Louisiana" counts for "Kentwood". "Washington" does not count
    for "George Washington", because it could mean something else.
    """
    given = clean(answer)
    return any(
        given == right or contains(given, right) for right in map(clean, right_answers) if right
    ) or any(same_name(answer, right) or given == subtitle(right) for right in right_answers)


def same_name(a: str, b: str) -> bool:
    """ "Joseph R. Biden" is Joe Biden. "George H.W. Bush" isn't George W. Bush."""
    one, other = clean(a).split(), clean(b).split()
    if len(one) < 2 or len(other) < 2:
        return False
    for words in (one, other):
        words[0] = SHORT_NAMES.get(words[0], words[0])
    # An initial can be missing on one side, but two different ones are two people.
    return one == other or without_initials(one) == other or one == without_initials(other)


def without_initials(words: list[str]) -> list[str]:
    # A single i, v or x in the middle is a number, like in "Peter I of Russia".
    middle = [w for w in words[1:-1] if len(w) > 1 or w in "ivx"]
    return [words[0], *middle, words[-1]]


def subtitle(title: str) -> str | None:
    """ "The Wind Waker" out of "The Legend of Zelda: The Wind Waker"."""
    last = clean(title.partition(":")[2])
    return last if " " in last else None


def is_near_miss(answer: str, right_answers: list[str]) -> bool:
    """Marked wrong, but it is part of the right answer. Worth a look by hand."""
    given = clean(answer)
    return not is_right(answer, right_answers) and any(
        contains(clean(right), given) for right in right_answers
    )


def same_answer(a: str, b: str) -> bool:
    """Looser than is_right, and it works in both directions.

    Here I'm only asking whether the model agrees with itself, so "Obama" and
    "Barack Obama" should count as one answer and not as disagreement.
    """
    a, b = clean(a), clean(b)
    return a == b or contains(a, b) or contains(b, a)


def group_same(answers: list[str]) -> list[list[str]]:
    """Put matching answers together.

    Each "I don't know" gets a group of its own. If they were grouped, ten of
    them would look like a model that's completely sure.
    """
    groups: list[list[str]] = []
    for answer in answers:
        if not is_dont_know(answer):
            # Compare with the first answer in each group, as the semantic
            # entropy paper does.
            match = next(
                (g for g in groups if not is_dont_know(g[0]) and same_answer(answer, g[0])),
                None,
            )
            if match is not None:
                match.append(answer)
                continue
        groups.append([answer])
    return groups
