"""What happens to people's answers."""

import pytest

from api.rules import decide, problem_with, trusted


@pytest.mark.parametrize(
    "answers, result",
    [
        ([], ("open", None)),
        (["Dune"], ("open", None)),
        (["Dune", "dune!"], ("agreed", "Dune")),
        (["Obama", "Barack Obama"], ("agreed", "Barack Obama")),
        (["Dune", "Alien", "Dune"], ("agreed", "Dune")),
        (["Paris", "Definitely not Paris, it is Lyon"], ("open", None)),
        (["Paris", "not Paris"], ("open", None)),
        (["George Washington", "George Washington Carver"], ("open", None)),
        (["Dune", "Alien", "Jaws", "Up"], ("open", None)),
        (["Dune", "Alien", "Jaws", "Coco", "Heat"], ("dropped", None)),
        (["", "", "Dune"], ("open", None)),
        (["", "", "", "", ""], ("dropped", None)),  # nobody knows isn't agreement
        (["i don't know", "I dont know"], ("open", None)),
    ],
)
def test_decide(answers, result):
    assert decide(answers) == result


def test_stopping_at_two_never_changes_the_decision():
    """The plan said ask three first. The answer has to be the same either way."""
    from itertools import product

    for three in product(["Dune", "Alien", "Jaws", ""], repeat=3):
        early = decide(list(three[:2]))
        if early[0] == "agreed":
            assert decide(list(three)) == early


def test_missing_most_checks_loses_trust():
    assert trusted([])
    assert trusted([False])  # one miss can happen to anyone
    assert trusted([True, False])
    assert not trusted([False, False])
    assert not trusted([True, False, False])


@pytest.mark.parametrize(
    "text", ["x" * 61, "see www.example.com", "me@example.com", "oh shit", "  !!"]
)
def test_refused_answers(text):
    assert problem_with(text)


@pytest.mark.parametrize("text", ["K2", "Beyoncé", "The Beatles", "Dr. Dre", "7"])
def test_accepted_answers(text):
    assert problem_with(text) is None
