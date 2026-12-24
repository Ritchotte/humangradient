"""How unsure the model is, which questions it should ask, and whether to trust that."""

import random
from math import log

from brain.answers import group_same


def uncertainty(answers: list[str]) -> float:
    """Semantic entropy, counted from repeated answers to one question.

    0 means every answer was the same. With 10 answers the most it can be is
    log(10), about 2.3, when all ten are different.
    """
    shares = [len(group) / len(answers) for group in group_same(answers)]
    # log(1/p) is the same as -log(p), and it avoids returning -0.0.
    return sum(p * log(1 / p) for p in shares)


def pick_round(pool, scores: dict[str, float], k=10, max_per_category=2, seed=0) -> list[str]:
    """The k most uncertain questions, with a limit per category.

    The shuffle matters. With 10 answers there are only a few possible scores,
    so lots of questions tie for the top. Without the shuffle, ties would go to
    whatever comes first in the file.
    """
    shuffled = sorted(pool, key=lambda q: q.id)
    random.Random(seed).shuffle(shuffled)
    ranked = sorted(shuffled, key=lambda q: scores[q.id], reverse=True)
    return _take(ranked, k, max_per_category)


def pick_random(pool, k=10, max_per_category=2, seed=0) -> list[str]:
    """The control. Same category limit, so uncertainty is the only difference."""
    shuffled = sorted(pool, key=lambda q: q.id)
    random.Random(seed).shuffle(shuffled)
    return _take(shuffled, k, max_per_category)


def _take(ordered, k: int, max_per_category: int) -> list[str]:
    taken: list[str] = []
    per_category: dict[str, int] = {}
    for question in ordered:
        if len(taken) == k:
            break
        if per_category.get(question.category, 0) < max_per_category:
            taken.append(question.id)
            per_category[question.category] = per_category.get(question.category, 0) + 1
    if len(taken) < k:
        raise ValueError(
            f"Only {len(taken)} of {k} questions fit the limit of {max_per_category} per category."
        )
    return taken


def signal_quality(scores: list[float], was_right: list[bool]) -> float:
    """Can uncertainty tell what the model knows from what it doesn't?

    Take one question it got wrong and one it got right. This is how often the
    wrong one has the higher uncertainty, with a tie counting as half. 0.5 is a
    coin flip and 1.0 is perfect. The usual name for it is AUROC.
    """
    wrong = [s for s, right in zip(scores, was_right, strict=True) if not right]
    right = [s for s, right in zip(scores, was_right, strict=True) if right]
    if not wrong or not right:
        raise ValueError("Need at least one right and one wrong answer.")
    wins = sum((w > r) + 0.5 * (w == r) for w in wrong for r in right)
    return wins / (len(wrong) * len(right))
