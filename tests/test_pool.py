"""Filtering the dataset, the three sets, and stopping halfway through a run."""

import json

import pytest

from brain.answers import is_right
from brain.fake import FakeBrain
from brain.interface import Question
from brain.training import HELD_OUT
from experiment import baseline
from experiment.build_pool import make_sets, near_copies, why_not


def pretend_brain(questions, gold):
    """Knows the first 1,200 of 2,000."""
    return FakeBrain(
        {q.text: gold[q.id][0] for q in questions[:1200]}, [gold[q.id][0] for q in questions]
    )


def row(question, answer="Peter Jackson", type="generic", kind="entity"):
    return {
        "question": question,
        "complexityType": type,
        "answer": {
            "answerType": kind,
            "mention": answer,
            "answer": [{"name": "Q1", "label": {"en": answer}}],
        },
    }


@pytest.mark.parametrize(
    "example, reason",
    [
        (row("Who directed the first Lord of the Rings movie?"), None),
        (row("Who is the 39th president?", "Jimmy Carter"), None),
        (row("Who is the governor of New Jersey?", "Phil Murphy"), "job that changes hands"),
        (row("Who is the current mayor of Paris?"), "dated wording"),
        (row("Are there five Twilight books?", type="yesno"), "question type"),
        (row("How many moons does Mars have?", kind="numerical"), "not one named answer"),
        (row("What is the first Twilight movie?", "Twilight"), "answer is in the question"),
        (row("What is the full title?", "x" * 61), "answer too long"),
    ],
)
def test_filter(example, reason):
    assert why_not(example) == reason


@pytest.fixture
def world():
    """2,000 made-up questions and a pretend model's answers to them."""
    questions = [Question(f"q{i:04}", f"question {i}", "books") for i in range(2000)]
    gold = {q.id: [f"answer number {i}"] for i, q in enumerate(questions)}
    brain = pretend_brain(questions, gold)
    texts = [q.text for q in questions]
    rows = [
        {"id": q.id, "best": best, "samples": tries, "reworded": f"What about {q.text}?"}
        for q, best, tries in zip(questions, brain.answer(texts), brain.sample(texts, 10))
    ]
    return questions, gold, brain, rows


def everything_in(sets):
    return sets["pool"] + sets["tune"] + sets["known"] + sets["replay"]


def test_sets_have_the_right_size_and_never_overlap(world):
    _, gold, _, rows = world
    sets = make_sets(rows, gold, dropped=set())
    assert [len(sets[s]) for s in ("pool", "tune", "known", "replay")] == [500, 240, 300, 50]
    assert len(set(everything_in(sets))) == 1090
    best = {r["id"]: r["best"] for r in rows}
    # 1,200 of the 2,000 are known, so every pool is 60% known too.
    for pool in [sets["pool"], *sets["starts"]]:
        assert len(set(pool)) == 500
        assert sum(is_right(best[i], gold[i]) for i in pool) == 300
        assert not set(pool) & set(sets["tune"] + sets["known"] + sets["replay"])


def test_the_known_half_of_tuning_is_known_well(world):
    _, gold, _, rows = world
    best = {r["id"]: r["best"] for r in rows}
    # Half of what it got right was luck: right in only six of ten tries.
    lucky = {r["id"] for r in rows[::2] if is_right(r["best"], gold[r["id"]])}
    rows = [
        r | {"samples": [r["best"]] * 6 + ["something else"] * 4} if r["id"] in lucky else r
        for r in rows
    ]
    sets = make_sets(rows, gold, set())
    known = [i for i in sets["tune"] if is_right(best[i], gold[i])]
    assert len(known) == 120 and not set(known) & lucky
    assert set(sum(sets["starts"], [])) & lucky  # the pools still have them


def test_every_start_gets_its_own_questions(world):
    _, gold, _, rows = world
    starts = make_sets(rows, gold, set(), pool_size=100)["starts"]
    assert len(starts) == 10
    assert len(set(starts[0]) & set(starts[1])) < 25


def test_dropping_a_question_only_replaces_that_question(world):
    _, gold, _, rows = world
    before = make_sets(rows, gold, set())
    bad = min(before["pool"])
    after = make_sets(rows, gold, {bad})
    assert set(before["pool"]) - set(after["pool"]) == {bad}
    assert len(set(after["pool"]) - set(before["pool"])) == 1
    for fixed in ("tune", "known", "replay"):
        assert after[fixed] == before[fixed]


def test_only_replay_can_have_a_question_with_no_real_rewording(world):
    _, gold, _, rows = world
    rows = [
        r | {"reworded": HELD_OUT.format(q="Who?")} if i % 5 == 0 else r for i, r in enumerate(rows)
    ]
    plain = {r["id"] for r in rows[::5]}
    sets = make_sets(rows, gold, set())
    assert set(sets["replay"]) <= plain
    assert not plain & set(sets["pool"] + sets["tune"] + sets["known"] + sum(sets["starts"], []))


def test_near_copies_are_left_out_once():
    questions = {
        "a": "Who directed the first Lord of the Rings movie?",
        "b": "Who directed the first Lord of the Rings film?",
        "c": "Who directed the third Lord of the Rings movie in 2003 with Elijah Wood?",
        "d": "Who directed the first Lord of the Rings movies?",
        "e": "Which director was born in Wellington?",
    }
    gold = {id: ["Peter Jackson"] for id in questions} | {"d": ["Ralph Bakshi"]}
    assert near_copies(questions, gold) == {"b"}


def test_a_small_baseline_stops_with_a_clear_message(world):
    _, gold, _, rows = world
    with pytest.raises(SystemExit, match="only"):
        make_sets(rows[:300], gold, set())


def test_a_stopped_run_picks_up_where_it_left_off(world, tmp_path):
    questions, gold, brain, _ = world
    path = tmp_path / "baseline.jsonl"
    baseline.run(brain, questions[:20], gold, path)
    baseline.run(brain, questions[:50], gold, path)
    saved = [json.loads(line)["id"] for line in path.read_text().splitlines()]
    assert saved == [q.id for q in questions[:50]]


def test_the_model_never_sees_a_right_answer():
    assert set(Question.__dataclass_fields__) == {"id", "text", "category"}


def test_fake_brain_is_repeatable(world):
    questions, _, brain, _ = world
    again = FakeBrain(brain.knows, brain.guesses)
    assert brain.choose(questions, k=2) == again.choose(questions, k=2)
