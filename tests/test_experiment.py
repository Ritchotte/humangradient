"""The rehearsal, tuning and checks, run on a small made-up world."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from brain.answers import is_right
from brain.fake import FakeBrain
from brain.interface import Example, Question, Settings
from brain.training import HELD_OUT, WORDINGS, build_rows
from brain.uncertainty import uncertainty
from experiment import (
    baseline,
    checks,
    export,
    files,
    first_run,
    mistakes,
    rehearse,
    reword,
    try_training,
    tune,
)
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


@pytest.mark.parametrize(
    "text, reworded, usable",
    [
        ("What is the third longest river?", "Which river comes third in length?", True),
        ("What is the third longest river?", "What are the three longest rivers?", False),
        ("Who was the first emperor?", "Could you list the initial rulers?", False),
        ("Who was the 18th US president?", "Who was the third US president?", False),
        ("Who was the 18th US president?", "Who was the United States' 18th president?", True),
        (
            "Who was the 30th president of the United States?",
            "Who was the US's 30th president?",
            True,
        ),
        ("What is Tupac's first album?", "What was the first album by Tupac?", True),
        ("What is the 4th longest river?", "Which river is the fourth longest?", True),
        ("Who led Peru?", "Who was the leader of Peru from 1921 to 1923?", False),
    ],
)
def test_a_rewording_keeps_its_place_in_line(text, reworded, usable):
    assert (baseline.held_out(text, reworded, ["Nobody"]) == reworded) == usable


def test_better_rewordings_replace_the_first_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "RESULTS", tmp_path)
    row = {"id": "a", "best": "x", "samples": ["x"], "reworded": "old?"}
    files.write_jsonl(files.baseline_file("gemma"), [row])
    assert files.load_baseline("gemma") == [row]
    files.write_jsonl(files.rewordings_file(), [{"id": "a", "reworded": "new?"}])
    assert files.load_baseline("gemma")[0]["reworded"] == "new?"


def test_the_scoring_wording_is_never_trained_on():
    assert HELD_OUT not in WORDINGS
    rows = build_rows([Example("Who?", "Ann")], [])
    assert HELD_OUT.format(q="Who?") not in {r.text for r in rows}


# Rehearsal


def play(small, folder, arm="own", rounds=(3,), start=0):
    """Its rounds and its answers, with a stop between each number of rounds."""
    folder.mkdir()
    path, answers = folder / "rounds.jsonl", folder / "answers.jsonl"
    for until in rounds:
        saved = files.read_jsonl(path) if path.exists() else []
        Rehearsal(*small, start).play(arm, until, path, answers, saved)
    return [{**row, "seconds": 0} for row in files.read_jsonl(path)], files.read_jsonl(answers)


def test_a_stopped_rehearsal_ends_up_the_same(small, tmp_path):
    straight = play(small, tmp_path / "a", rounds=(4,))
    stopped = play(small, tmp_path / "b", rounds=(2, 4))
    assert straight == stopped
    assert [r["asked"] for r in straight[0]] == [10, 20, 30, 40]


@pytest.mark.parametrize("arm", ["own", "random", "unknown"])
def test_every_arm_only_asks_new_questions_from_its_own_pool(small, tmp_path, arm):
    rows, _ = play(small, tmp_path / "a", arm, start=1)
    picked = [i for r in rows for i in r["picked"]]
    assert len(set(picked)) == 30
    assert set(picked) <= set(small[2]["starts"][1])


def test_the_unknown_arm_only_asks_what_it_gets_wrong(small):
    rehearsal = Rehearsal(*small, 0)
    picked, _ = rehearsal.pick("unknown", 1, [], None)
    assert not any(rehearsal.before[i] for i in picked)


def test_the_saved_answers_are_enough_to_work_out_every_number_again(small, tmp_path):
    _, facts, _ = small
    rows, answers = play(small, tmp_path / "a")
    rehearsal = Rehearsal(*small, 0)
    asked = []
    for row, line in zip(rows, answers, strict=True):
        asked += row["picked"]
        again = rehearsal.measure(rehearsal.mark(line["said"]), asked)
        assert again == {name: row[name] for name in again}
        assert set(row["picked"]) <= line["doubt"].keys()
    assert row["gaps"] == sum(not rehearsal.before[i] for i in asked)


def test_practice_teaches_nothing_new_and_takes_as_long(small):
    brain, facts, sets = small
    seen = []
    brain.train = lambda rows, folder, settings: (
        seen.append(rows),
        FakeBrain.train(brain, rows, folder, settings),
    )
    rehearsal = Rehearsal(*small, 0)
    rehearsal.practice(20)
    rehearsal.train(sets["starts"][0][:20])
    assert len(seen[0]) == len(seen[1])
    replay = {facts[i].text for i in sets["replay"]}
    assert all(any(text in row.text for text in replay) for row in seen[0][:50])


@pytest.fixture
def held_still(small, tmp_path, monkeypatch):
    """The small world, with settings that hold the model still on 30 other questions."""
    brain, facts, sets = small
    monkeypatch.setattr(files, "RESULTS", tmp_path)
    monkeypatch.setattr(files, "load_facts", lambda brain: facts)
    asked = [
        {
            "id": f"w{i}",
            "text": f"other question {i}?",
            "category": "group 1",
            "gold": [f"right {i}"],
            "best": f"guess {i}",
            "samples": [],
            "can_measure": False,
        }
        for i in range(30)
    ]
    files.write_jsonl(files.more_asked_file("fake"), asked)
    settings = Settings(stay_close=1, close_on="wide", passes=1)
    for module in (rehearse, export, mistakes):
        monkeypatch.setattr(module, "load_settings", lambda name: settings)
    seen: list[list[Example]] = []
    real = brain.train

    def spy(rows, folder, settings):
        seen.append(rows)
        real(rows, folder, settings)

    monkeypatch.setattr(brain, "train", spy)
    return brain, files.load_all_facts("fake"), sets, seen


def test_the_rehearsal_holds_the_model_still_on_the_other_questions(held_still):
    brain, facts, sets, seen = held_still
    rehearsal = Rehearsal(brain, facts, sets, 0)
    asked = sets["starts"][0][:20]
    rehearsal.train(asked)
    rehearsal.practice(20)
    for rows, taught in zip(seen, (asked, sets["replay"]), strict=True):
        texts = [facts[i].text for i in taught]
        assert all(any(t in r.text for t in texts) for r in rows if r.teach)
        assert {r.answer for r in rows if r.keep} == {f"guess {i}" for i in range(30)}
        assert not any(r.teach and r.keep for r in rows)
    assert len(seen[0]) == len(seen[1])


def test_the_rehearsal_holds_no_old_mistake_from_its_pool(held_still):
    brain, facts, sets, seen = held_still
    pool = sets["starts"][0]
    wrong = next(i for i in pool if not is_right(facts[i].best, facts[i].gold))
    known = next(i for i in pool if is_right(facts[i].best, facts[i].gold))
    # A mistake goes. A right answer that's the same as another question's can stay.
    said = {wrong: "Guess 3!", known: "guess 4"}
    facts = {i: replace(f, best=said.get(i, f.best)) for i, f in facts.items()}
    facts[known] = replace(facts[known], gold=["guess 4"])
    rehearsal = Rehearsal(brain, facts, sets, 0)
    rehearsal.train(pool[:10])
    rehearsal.train(pool[-10:])
    rehearsal.practice(10)
    assert len(seen) == 3
    for rows in seen:
        assert {r.answer for r in rows if r.keep} == {f"guess {i}" for i in range(30)} - {"guess 3"}


def test_the_confident_mistake_test_holds_the_model_still_too(held_still, tmp_path):
    brain, facts, sets, seen = held_still
    wrong = [i for i in sets["pool"] if not facts[i].best == facts[i].gold[0]]
    pairs = [{"sure": wrong[0], "unsure": wrong[1]}]
    mistakes.run(brain, facts, sets, pairs, tmp_path / "mistakes.jsonl")
    assert seen
    for rows in seen:
        assert {r.answer for r in rows if r.teach} <= {facts[i].gold[0] for i in wrong[:2]}
        assert all(r.answer.startswith("guess") for r in rows if r.keep)
        assert any(r.keep for r in rows)


def test_no_old_mistake_is_held_in_place(held_still, tmp_path):
    brain, facts, sets, seen = held_still
    # The same answers as two of the other questions, one in each group.
    said = {"q001": "guess 3", "q002": "Guess 4!"}
    facts = {i: replace(f, best=said.get(i, f.best)) for i, f in facts.items()}
    mistakes.run(brain, facts, sets, [{"sure": "q001", "unsure": "q002"}], tmp_path / "run.jsonl")
    kept = {f"guess {i}" for i in range(30)} - {"guess 3", "guess 4"}
    assert seen
    for rows in seen:
        assert {r.answer for r in rows if r.keep} == kept


def test_the_site_gets_the_other_questions(held_still):
    brain, facts, sets, _ = held_still
    replay = [q for q in site_questions(brain, facts, sets) if q["set"] == "replay"]
    assert {q["id"] for q in replay} == {f"w{i}" for i in range(30)}
    assert all(q["model_answer"].startswith("guess") for q in replay)


def test_about_a_fifth_of_the_lessons_can_be_wrong(small):
    _, facts, _ = small
    rehearsal = Rehearsal(*small, 0, wrong=0.2)
    wrong = sum(rehearsal.taught(i) != f.gold[0] for i, f in facts.items())
    assert 0.15 < wrong / len(facts) < 0.25


# Tuning


def test_tuning_never_trains_on_what_gets_scored_later(small, monkeypatch):
    brain, facts, sets = small
    seen = []
    real = brain.train

    def spy(rows, folder, settings):
        seen.extend(r.text for r in rows)
        real(rows, folder, settings)

    monkeypatch.setattr(brain, "train", spy)
    tune.try_settings(brain, facts, sets, Settings(), 20)
    off_limits = {facts[i].text for i in sets["pool"] + sets["known"] + sets["forgetting"]}
    assert seen and not off_limits & set(seen)


def test_the_winner_learns_enough_and_forgets_least(small):
    _, facts, _ = small
    half = set(list(facts)[:100])

    def tried(learned, lost, lessons=100):
        after = {
            id: "wrong" if i < lost else facts[id].gold[0] for i, id in enumerate(sorted(half))
        }
        return {"learned": learned, "after": after | {"q999": "no"}, "lessons": lessons}

    good, too_much, too_little = tried(0.82, 2), tried(0.95, 6), tried(0.5, 0)
    assert tune.choose([too_much, tried(0.95, 5), good, too_little], facts, half) == good
    assert tune.choose([too_much, too_little], facts, half) is None
    assert tune.choose([tried(1, 0, lessons=50)], facts, half) is None  # only there to look at


def test_tuning_measures_forgetting_on_its_own_facts(small):
    brain, facts, sets = small
    result = tune.try_settings(brain, facts, sets, Settings(), 10)
    taught = result["after"].keys() - set(sets["forgetting"])
    assert len(taught) == result["lessons"] == 10
    assert result["old"] == len(result["after"]) - 10 == len(sets["forgetting"])
    with pytest.raises(SystemExit, match="Only 25"):
        tune.try_settings(brain, facts, sets, Settings(), 100)


# Checks


def rows(own, rival, lost=1, known_lost=0):
    """What each start learned from 100 gaps, for its own picks and for the other two arms."""
    return [
        {
            "arm": arm,
            "start": start,
            "asked": 100,
            "gaps": 100 if arm != "random" else 60,
            "gaps_learned": learned,
            "gained": learned,
            "lost": lost,
            "known_lost": known_lost,
            "known_total": 100,
        }
        for arm, each in (("own", own), ("random", rival), ("unknown", rival))
        for start, learned in enumerate(each)
    ]


def test_the_range_matches_a_worked_example():
    # 1 to 5: average 3, standard deviation 1.581, t = 2.776, so 3 plus or minus 1.963
    middle, low, high = checks.average_and_range([1, 2, 3, 4, 5])
    assert (middle, round(low, 3), round(high, 3)) == (3, 1.037, 4.963)


@pytest.mark.parametrize(
    "own, unknown, verdict",
    [
        ([90, 91, 92], [80, 81, 80], "its own picks taught it more"),
        ([80, 81, 80], [90, 91, 92], "its own picks taught it less"),
        ([90, 91, 90], [89, 91, 90], "no difference that matters"),
        ([90, 60, 85], [80, 81, 80], "can't tell"),
        ([83, 84, 85], [80, 81, 82], "no difference that matters"),  # real, but under 5
    ],
)
def test_verdicts(own, unknown, verdict):
    found = checks.check_benefit(checks.last_rounds(rows(own, unknown)), smallest=5)
    assert found["learned_per_100_gaps"]["verdict"] == verdict
    assert found["gaps_per_100_asked"]["difference"] == 40


def test_the_real_rehearsal_waits_for_frozen_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "RESULTS", tmp_path)
    monkeypatch.setattr("sys.argv", ["rehearse", "--brain", "gemma"])
    with pytest.raises(SystemExit, match="settings"):
        rehearse.main()


def test_the_smallest_win_is_the_one_in_the_rules():
    rules = Path("experiment/FAILURE_RULES.md").read_text(encoding="utf-8")
    assert f"**The smallest win that matters is {checks.SMALLEST_WIN} facts in 100.**" in rules


def test_damage_rules():
    def passes(**kwargs):
        arms = checks.last_rounds(rows([5, 5], [5, 5], **kwargs))
        return checks.check_damage(list(arms["own"].values()))["passes"]

    assert passes(known_lost=5)
    assert not passes(known_lost=6)
    assert not passes(lost=8)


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
    assert not used & set(sets["tune"] + sets["known"])


# Rewording


def test_a_rewording_has_to_pass_both_checks():
    texts = ["Who wrote Emma?", "Who wrote Dune?", "Who wrote Heidi?"]
    written = ["Emma was written by whom?", "What is a good book?", "Whose book is Heidi?"]
    replies = iter([written, ["Yes.", "yes", "No"]])
    result = reword.reword(lambda prompts, length: next(replies), texts, [["A"], ["B"], ["C"]])
    assert [r["reworded"] for r in result] == [
        written[0],
        HELD_OUT.format(q=texts[1]),
        HELD_OUT.format(q=texts[2]),
    ]
    assert [r["written"] for r in result] == written


def test_the_ones_to_read_are_real_rewordings(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(files, "RESULTS", tmp_path)
    ids = ["first", "second", "third"]
    questions = [Question(id, "What was it?", "history") for id in ids]
    monkeypatch.setattr(files, "load_questions", lambda: questions)
    texts = ["Better wording?", HELD_OUT.format(q="Not reworded?"), "Another wording?"]
    rows = [{"id": i, "reworded": t} for i, t in zip(ids, texts, strict=True)]
    files.write_jsonl(files.rewordings_file(), rows)
    reword.show_some()
    shown = capsys.readouterr().out
    assert ids[0] in shown and ids[2] in shown and ids[1] not in shown


def test_the_two_halves_share_nothing(small):
    _, _, sets = small
    pick_on, check_on = tune.halves(sets)
    assert not pick_on & check_on and pick_on | check_on == set(sets["forgetting"])


@pytest.mark.parametrize("wrong_in_check, freezes", [(0, True), (2, False)])
def test_tuning_carries_on_and_checks_the_winner(
    small, tmp_path, monkeypatch, wrong_in_check, freezes
):
    _, facts, sets = small
    monkeypatch.setattr(files, "RESULTS", tmp_path)
    monkeypatch.setattr(files, "load_facts", lambda brain: facts)
    monkeypatch.setattr(files, "load_sets", lambda brain: sets)
    monkeypatch.setattr(tune, "load_brain", lambda name: None)
    monkeypatch.setattr("sys.argv", ["tune"])
    wrong = set(sorted(tune.halves(sets)[1])[:wrong_in_check])
    after = {i: "wrong" if i in wrong else facts[i].gold[0] for i in sets["forgetting"]}
    calls = []

    def one_try(brain, facts, sets, settings, lessons):
        calls.append(settings)
        if len(calls) == 3:
            raise KeyboardInterrupt
        counts = {"lessons": lessons, "learned": 0.9, "forgot": 0.04, "lost": 1, "old": 25}
        return {"settings": asdict(settings), **counts, "after": after}

    monkeypatch.setattr(tune, "try_settings", one_try)
    with pytest.raises(KeyboardInterrupt):
        tune.main()
    assert len(files.read_jsonl(files.tries_file("fake"))) == 2
    tune.main()
    assert len(calls) == len(tune.VERSIONS) + 1  # the one that got cut off runs again
    path = files.settings_file("fake")
    assert path.exists() == freezes
    if freezes:
        assert "after" not in json.loads(path.read_text())["tried"][0]


@pytest.fixture
def frozen_closest(small, tmp_path, monkeypatch):
    """A tuning where nothing passed: the closest forgot 2 of the half that confirms it."""
    brain, facts, sets = small
    monkeypatch.setattr(files, "RESULTS", tmp_path)
    monkeypatch.setattr(files, "ADAPTERS", tmp_path / "adapters")
    monkeypatch.setattr(files, "load_facts", lambda name: facts)
    monkeypatch.setattr(files, "load_sets", lambda name: sets)
    wrong = sorted(tune.halves(sets)[1])[:2]
    closest = {
        "settings": asdict(tune.CLOSEST[0]),
        "lessons": 100,
        "learned": 0.8,
        "lost": 2,
        "old": len(sets["forgetting"]),
        "after": {i: "wrong" if i in wrong else facts[i].gold[0] for i in sets["forgetting"]},
    }
    other = closest | {"settings": asdict(Settings(learning_rate=9)), "learned": 1}
    files.write_jsonl(files.tries_file("fake"), [other, closest])
    monkeypatch.setattr("sys.argv", ["tune", "--closest"])
    monkeypatch.setattr(tune, "load_brain", lambda name: pytest.fail("needs no model"))
    tune.main()
    return brain, facts, sets, tmp_path


def test_the_closest_version_is_frozen_as_a_fail(frozen_closest):
    saved = json.loads(files.settings_file("fake").read_text())
    assert Settings(**saved["chosen"]) == tune.CLOSEST[0]
    assert "did not pass tuning" in saved["careful"]
    assert "80% of 100 new facts" in saved["careful"] and "forgot 2 of" in saved["careful"]
    with pytest.raises(SystemExit, match="frozen"):
        tune.main()


def test_every_result_says_the_settings_failed(frozen_closest):
    brain, facts, sets, folder = frozen_closest
    note = files.tuning_note("fake")
    assert note["careful"]
    rehearsal = Rehearsal(brain, facts, sets, 0)
    rounds, answers = folder / "start-0.jsonl", folder / "answers-0.jsonl"
    rehearsal.play("own", 1, rounds, answers, [])
    rehearsal.play_practice(1, rounds, answers)
    rehearsal.check_the_original(answers)
    wrong = [i for i in sets["pool"] if facts[i].best != facts[i].gold[0]]
    pairs = [{"sure": wrong[0], "unsure": wrong[1]}]
    mistakes.run(brain, facts, sets, pairs, folder / "mistakes.jsonl")
    for path in (rounds, answers, folder / "mistakes.jsonl"):
        rows = files.read_jsonl(path)
        assert rows and all(r["careful"] == note["careful"] for r in rows)


def test_settings_that_passed_need_no_note(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "RESULTS", tmp_path)
    assert files.tuning_note("fake") == {}
    tune.freeze(files.settings_file("fake"), {}, [])
    assert files.tuning_note("fake") == {}
