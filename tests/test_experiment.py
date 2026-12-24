"""The rehearsal, tuning and checks, run on a small made-up world."""

import json

import pytest

from brain.fake import FakeBrain
from brain.interface import Example, Question, Settings
from brain.training import HELD_OUT, WORDINGS, build_rows
from brain.uncertainty import uncertainty
from experiment import baseline, checks, files, first_run, try_training, tune
from experiment.build_pool import make_sets
from experiment.export import model_split, site_questions, which_choice
from experiment.rehearse import Rehearsal


@pytest.fixture
def small(tmp_path, monkeypatch):
    """1,000 questions, 400 of them known, split into small sets."""
    monkeypatch.setattr(files, "ADAPTERS", tmp_path / "adapters")
    questions = [Question(f"q{i:03}", f"question {i}?", f"group {i % 8}") for i in range(1000)]
    gold = {q.id: [f"answer number {i}"] for i, q in enumerate(questions)}
    brain = FakeBrain(
        {q.text: gold[q.id][0] for q in questions[:400]}, [g[0] for g in gold.values()]
    )
    path = tmp_path / "baseline.jsonl"
    baseline.run(brain, questions, gold, path)
    rows = files.read_jsonl(path)
    said = {r["id"]: r for r in rows}
    facts = {
        q.id: files.Fact(
            q.id,
            q.text,
            q.category,
            gold[q.id],
            said[q.id]["reworded"],
            said[q.id]["best"],
            said[q.id]["samples"],
        )
        for q in questions
    }
    sets = make_sets(rows, gold, set(), pool_size=100, tune_size=50, known_size=60)
    return brain, facts, sets


# Wordings


@pytest.mark.parametrize(
    "reworded, usable",
    [
        ("In 1990, which Tim Burton film came out?", True),
        ("Which Tim Burton film came out?", False),  # lost the year
        ("In 1990, which film came out?", False),  # lost the name
        ("What film did Tim Burton release in 1990?", True),
        ("Did Tim Burton make Edward Scissorhands in 1990?", False),  # gives it away
        ("Tim Burton released a film in 1990", False),  # not a question
        ("What film did Tim Burton make in 1990?", False),  # not reworded at all
        ("", False),
    ],
)
def test_held_out_wording(reworded, usable):
    text = "What film did Tim Burton make in 1990?"
    result = baseline.held_out(text, reworded, ["Edward Scissorhands"])
    assert result == (reworded if usable else HELD_OUT.format(q=text))


def test_the_scoring_wording_is_never_trained_on():
    assert HELD_OUT not in WORDINGS
    rows = build_rows([Example("Who?", "Ann")], [])
    assert HELD_OUT.format(q="Who?") not in {r.text for r in rows}


# Rehearsal


def test_a_stopped_rehearsal_ends_up_the_same(small, tmp_path):
    def play(path, *stops):
        for rounds in stops:
            saved = files.read_jsonl(path) if path.exists() else []
            Rehearsal(*small).play("own", 0, rounds, path, saved)
        return [{**row, "seconds": 0} for row in files.read_jsonl(path)]

    straight = play(tmp_path / "a.jsonl", 4)
    stopped = play(tmp_path / "b.jsonl", 2, 4)
    assert straight == stopped
    assert [r["asked"] for r in straight] == [10, 20, 30, 40]


@pytest.mark.parametrize("arm", ["own", "random", "cheater"])
def test_every_arm_only_asks_new_questions_from_the_pool(small, tmp_path, arm):
    Rehearsal(*small).play(arm, 1, 3, tmp_path / "r.jsonl", [])
    picked = [i for r in files.read_jsonl(tmp_path / "r.jsonl") for i in r["picked"]]
    assert len(set(picked)) == 30
    assert set(picked) <= set(small[2]["pool"])


def test_the_cheater_only_asks_what_it_gets_wrong(small):
    rehearsal = Rehearsal(*small)
    picked = rehearsal.pick("cheater", 0, 1, [], None)
    assert not any(rehearsal.before[i] for i in picked)


def test_about_a_fifth_of_the_lessons_can_be_wrong(small):
    brain, facts, sets = small
    rehearsal = Rehearsal(brain, facts, sets, wrong=0.2)
    wrong = sum(rehearsal.taught(0, i) != f.gold[0] for i, f in facts.items())
    assert 0.15 < wrong / len(facts) < 0.25


# Tuning


def test_tuning_never_touches_the_pool_or_the_known_set(small, monkeypatch):
    brain, facts, sets = small
    seen = []
    real = brain.train

    def spy(rows, folder, settings):
        seen.extend(r.text for r in rows)
        real(rows, folder, settings)

    monkeypatch.setattr(brain, "train", spy)
    tune.try_settings(brain, facts, sets, Settings())
    off_limits = {facts[i].text for i in sets["pool"] + sets["known"]}
    assert seen and not off_limits & set(seen)


def test_the_winner_learns_enough_and_forgets_least():
    def tried(learned, forgot):
        return {"learned": learned, "forgot": forgot}

    assert tune.choose([tried(0.95, 0.1), tried(0.82, 0.02), tried(0.5, 0)]) == tried(0.82, 0.02)
    assert tune.choose([tried(0.5, 0)]) is None


# Checks


def rows(own, random, lost=1, known_lost=0):
    return [
        {
            "arm": arm,
            "start": start,
            "asked": 100,
            "gained": gained + lost,
            "lost": lost,
            "known_lost": known_lost,
            "known_total": 100,
        }
        for arm, nets in (("own", own), ("random", random))
        for start, gained in enumerate(nets)
    ]


def test_the_range_matches_a_worked_example():
    # 1 to 5: average 3, standard deviation 1.581, t = 2.776, so 3 plus or minus 1.963
    middle, low, high = checks.average_and_range([1, 2, 3, 4, 5])
    assert (middle, round(low, 3), round(high, 3)) == (3, 1.037, 4.963)


@pytest.mark.parametrize(
    "own, random, verdict",
    [
        ([30, 31, 32], [20, 21, 20], "its own picks taught it more"),
        ([30, 10, 25], [20, 21, 20], "no clear benefit"),
        ([20, 21, 20], [30, 31, 32], "random picks taught it more"),
    ],
)
def test_verdicts(own, random, verdict):
    assert checks.check_benefit(checks.last_rounds(rows(own, random)))["verdict"] == verdict


def test_damage_rules():
    def passes(**kwargs):
        arms = checks.last_rounds(rows([5, 5], [5, 5], **kwargs))
        return checks.check_damage(list(arms["own"].values()))["passes"]

    assert passes(known_lost=5)
    assert not passes(known_lost=6)
    losing = checks.last_rounds(rows([-3, -3], [5, 5]))
    assert not checks.check_damage(list(losing["own"].values()))["passes"]


# Export


def test_exported_facts_carry_what_the_site_needs(small):
    brain, facts, sets = small
    site = site_questions(brain, facts, sets)
    by_set = {}
    for q in site:
        by_set.setdefault(q["set"], []).append(q)
    assert len(by_set["pool"]) == 100
    assert len(by_set["check"]) == 10
    assert all(q["model_answer"] for q in by_set["replay"])
    for q in by_set["pool"] + by_set["check"]:  # nothing may give a check question away
        assert sum(guess["times"] for guess in q["tries"]) == 10
    first = by_set["pool"][0]
    assert first["start_uncertainty"] == round(uncertainty(facts[first["id"]].samples), 3)
    json.dumps(site)


def test_reading_a_choice_out_of_an_answer():
    choices = ["Yes, one day", "No, nothing has a soul"]
    assert which_choice("1. Yes, one day.", choices) == 0
    assert which_choice("Maybe", choices) is None
    assert which_choice("Yes, one day or No, nothing has a soul", choices) is None


def test_splits_add_up_to_100(capsys):
    class Undecided(FakeBrain):
        def sample(self, texts, n, adapter=None):
            return [[["red", "blue", "green", "no idea"][i % 4]] for i in range(len(texts))]

    split = model_split(Undecided({}, ["x"]), "Which color?", ["red", "blue", "green"])
    assert sum(split) == 100
    assert max(split) - min(split) <= 1


# The first run


@pytest.fixture
def first(small):
    """200 answers, the way first_run gets them."""
    brain, facts, _ = small
    questions = [Question(f.id, f.text, f.category) for f in facts.values()][300:500]
    gold = {f.id: f.gold for f in facts.values()}
    rows = [
        {"id": q.id, "best": f.best, "samples": f.samples, "reworded": f.reworded}
        for q in questions
        for f in [facts[q.id]]
    ]
    return brain, questions, rows, gold


def test_the_first_run_goes_on_when_all_is_well(first):
    brain, questions, rows, gold = first
    assert first_run.check_baseline(questions, rows, gold, 4715) == []
    assert first_run.check_teaching(brain, questions, rows, gold) == []


def test_the_first_run_says_why_it_stops(first, monkeypatch):
    brain, questions, rows, gold = first
    empty = [r | {"best": "", "samples": [""] * 10} for r in rows]
    problems = " ".join(first_run.check_baseline(questions, empty, gold, 4715))
    assert "200 answers were empty" in problems and "knows too little" in problems

    monkeypatch.setattr(
        brain, "train", lambda rows, folder, settings: FakeBrain.train(brain, [], folder, settings)
    )
    assert "only learned" in first_run.check_teaching(brain, questions, rows, gold)[0]


def test_trying_out_training_stays_away_from_the_pool(small):
    _, facts, sets = small
    wrong, right = try_training.line_up(facts)
    used = {f.id for f in wrong[:20] + right[:50]}
    assert not used & (set(sets["pool"]) | set(sets["tune"]) | set(sets["known"]))
