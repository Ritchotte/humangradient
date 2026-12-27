"""The plain rules: cleanup, matching, uncertainty and picking."""

from math import log

import pytest

from brain.answers import clean, group_same, is_near_miss, is_right, same_answer
from brain.interface import Question
from brain.uncertainty import pick_random, pick_round, signal_quality, uncertainty


@pytest.mark.parametrize(
    "messy, tidy",
    [
        ("  The Beatles! ", "beatles"),
        ("Beyoncé", "beyonce"),
        ("J.R.R. Tolkien", "jrr tolkien"),
        ("Simon & Garfunkel", "simon and garfunkel"),
        ("Assassin’s Creed", "assassins creed"),
        ("The", "the"),  # nothing left if the article went too
    ],
)
def test_clean(messy, tidy):
    assert clean(messy) == tidy


def test_right_when_the_full_answer_is_in_there():
    assert is_right("Kentwood, Louisiana", ["Kentwood"])
    assert is_right("get to work", ["Get To Work", "The Sims 4: Get to Work"])


def test_part_of_the_answer_is_a_near_miss_and_not_right():
    assert not is_right("Washington", ["George Washington"])
    assert is_near_miss("Washington", ["George Washington"])


def test_matches_whole_words_only():
    assert not is_right("Romania", ["Oman"])


def test_short_answers_have_to_match_exactly():
    assert is_right("It", ["It"])
    assert not is_right("I think it is Carrie", ["It"])


@pytest.mark.parametrize(
    "answer, right, same",
    [
        ("Joseph R. Biden", "Joe Biden", True),
        ("Franklin D. Roosevelt", "Franklin Roosevelt", True),
        ("James Patterson", "James R. Patterson", True),
        ("George H.W. Bush", "George W. Bush", False),
        ("John F. Kennedy", "Robert F. Kennedy", False),
        ("Peter I of Russia", "Peter of Russia", False),
        ("Hunter Biden", "Joe Biden", False),
        ("Biden", "Joe Biden", False),
        ("The Wind Waker", "The Legend of Zelda: The Wind Waker", True),
        ("The Wind Waker 2", "The Legend of Zelda: The Wind Waker", False),
        ("The Legend of Zelda", "The Legend of Zelda: The Wind Waker", False),
        ("Echoes", "Metroid Prime 2: Echoes", False),
    ],
)
def test_other_ways_to_write_the_same_name(answer, right, same):
    assert is_right(answer, [right]) == same


def test_an_empty_answer_is_never_right():
    assert not is_right("", ["Dune"])
    assert not is_near_miss("", ["Dune"])


def test_same_answer_works_both_ways():
    assert same_answer("Obama", "Barack Obama")
    assert same_answer("Barack Obama", "Obama")


def test_uncertainty_is_zero_when_every_answer_agrees():
    assert uncertainty(["Dune", "dune", "Dune."]) == 0


def test_uncertainty_is_highest_when_every_answer_differs():
    assert uncertainty(["Rome", "Paris", "Oslo", "Lima"]) == pytest.approx(log(4))


def test_uncertainty_of_an_even_split():
    assert uncertainty(["Rome", "Rome", "Oslo", "Oslo"]) == pytest.approx(log(2))


def test_always_saying_i_dont_know_counts_as_unsure():
    assert len(group_same(["I don't know"] * 4)) == 4
    assert uncertainty(["I don't know"] * 4) == pytest.approx(log(4))


def pool(size, categories):
    return [
        Question(f"q{i:02}", f"question {i}", categories[i % len(categories)]) for i in range(size)
    ]


def test_picks_the_most_uncertain():
    questions = pool(8, ["music", "books", "movies", "sports"])
    scores = {q.id: i for i, q in enumerate(questions)}
    assert pick_round(questions, scores, k=3) == ["q07", "q06", "q05"]


def test_category_limit():
    questions = pool(12, ["music", "music", "books"])
    picked = pick_round(questions, {q.id: 1.0 for q in questions}, k=4)
    category = {q.id: q.category for q in questions}
    assert sorted(category[i] for i in picked) == ["books", "books", "music", "music"]


def test_ties_are_broken_by_the_seed_and_not_the_file_order():
    questions = pool(30, ["a", "b", "c", "d", "e"])
    tied = {q.id: 2.3 for q in questions}
    first = pick_round(questions, tied, seed=1)
    assert first == pick_round(list(reversed(questions)), tied, seed=1)
    assert first != pick_round(questions, tied, seed=2)


def test_random_picks_follow_the_same_limit():
    questions = pool(20, ["a", "b", "c"])
    picked = pick_random(questions, k=6)
    assert len(set(picked)) == 6
    with pytest.raises(ValueError):
        pick_random(questions, k=7)


def test_signal_quality():
    assert signal_quality([2, 2, 0, 0], [False, False, True, True]) == 1.0
    assert signal_quality([1, 1, 1, 1], [False, False, True, True]) == 0.5
    assert signal_quality([0, 2], [False, True]) == 0.0
