"""Building training rows, and never training the same thing twice."""

import pytest

from brain.fake import FakeBrain
from brain.interface import Example
from brain.training import WORDINGS, Settings, build_rows, run_key, scramble, train_once

LESSONS = [Example("Who?", "Ann"), Example("Where?", "Oslo")]
KNOWN = [Example("What?", "Tea")]


@pytest.fixture
def brain():
    return FakeBrain({"What?": "Tea"}, ["Ann", "Oslo", "Tea", "Rome"])


def test_rows_mix_in_known_facts():
    rows = build_rows(LESSONS, KNOWN, Settings(known_per_new=1))
    assert len(rows) == (2 + 2) * 8
    assert rows[0] == Example("Who?", "Ann")


def test_wordings_are_all_different_and_keep_the_question():
    assert len(set(WORDINGS)) == 8
    assert all("{q}" in w for w in WORDINGS)


def test_scramble_moves_every_answer():
    assert scramble(LESSONS) == [Example("Who?", "Oslo"), Example("Where?", "Ann")]


def test_the_key_changes_with_anything_that_matters(brain):
    rows = build_rows(LESSONS, KNOWN)
    key = run_key(rows, brain, Settings())
    assert key == run_key(rows, brain, Settings())
    assert key != run_key(rows[1:], brain, Settings())
    assert key != run_key(rows, brain, Settings(learning_rate=1e-4))


def test_the_key_from_before_strength_existed_still_works(brain):
    # Worked out with the code as it was on Dec 27, 2026.
    assert run_key(LESSONS, brain, Settings()) == "da0eebec7832a7795a5d740f"
    assert run_key(LESSONS, brain, Settings(strength=0.5)) != "da0eebec7832a7795a5d740f"


def test_staying_close_on_practice_teaches_only_the_lessons():
    known = [Example(f"Question {i}?", f"Answer {i}") for i in range(5)]
    rows = build_rows(LESSONS, known, Settings(known_per_new=10, stay_close=1))
    taught, held = [r for r in rows if r.teach], [r for r in rows if r.keep]
    assert {r.answer for r in taught} == {"Ann", "Oslo"} and len(taught) == 2 * 8
    assert len(held) == 2 * 10 * 8 and len(taught) + len(held) == len(rows)
    assert len(set(held)) == 5 * 8  # every question in every wording


def test_staying_close_on_everything_still_teaches_everything():
    settings = Settings(stay_close=1, close_on="everything")
    rows = build_rows(LESSONS, KNOWN, settings)
    assert all(r.teach and r.keep for r in rows)
    assert [(r.text, r.answer) for r in rows] == [
        (r.text, r.answer) for r in build_rows(LESSONS, KNOWN)
    ]


def test_turning_one_down_uses_the_training_that_is_there(brain, tmp_path):
    rows = build_rows(LESSONS, KNOWN)
    full = train_once(brain, rows, Settings(), tmp_path)
    brain.failures = 1  # a second training would crash now
    half = train_once(brain, rows, Settings(strength=0.5), tmp_path)
    assert half != full and len(list(tmp_path.iterdir())) == 2


def test_the_same_training_only_happens_once(brain, tmp_path):
    rows = build_rows(LESSONS, KNOWN)
    first = train_once(brain, rows, Settings(), tmp_path)
    brain.failures = 1  # a second training would crash now
    assert train_once(brain, rows, Settings(), tmp_path) == first


def test_a_crash_leaves_nothing_that_looks_finished(brain, tmp_path):
    brain.failures = 1
    with pytest.raises(RuntimeError):
        train_once(brain, build_rows(LESSONS, KNOWN), Settings(), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_two_workers_finishing_together_share_one_result(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    slow = FakeBrain({}, ["Ann"], seconds=0.2)
    with ThreadPoolExecutor(2) as both:
        results = list(
            both.map(lambda _: train_once(slow, LESSONS, Settings(), tmp_path), range(2))
        )
    assert results[0] == results[1]
    assert len(list(tmp_path.iterdir())) == 1


def test_the_seed_doesnt_change_with_staying_close():
    # Training is seeded from the printed rows, so these have to look the same.
    assert repr(Example("Who?", "Ann", keep=True)) == "Example(text='Who?', answer='Ann')"
