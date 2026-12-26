"""The confident-mistake test: who gets in, what I get to see, and the sums."""

import csv
import json
from dataclasses import replace

import pytest

from brain.fake import FakeBrain
from brain.interface import Question
from brain.training import HELD_OUT
from experiment import files, mistakes
from experiment.files import Fact


def fact(id="q", text="Who wrote Emma?", gold="Jane Austen", best="Mary Shelley", samples=None):
    samples = samples or [best] * 10
    return Fact(id, text, "books", [gold], "Emma was written by whom?", best, samples)


@pytest.mark.parametrize(
    "example, usable",
    [
        (fact(), True),
        (fact(best="Jane Austen"), False),
        (fact(samples=["Mary Shelley"] * 9 + ["Jane Austen"]), False),  # knew it once
        (fact(best="Austen"), False),  # part of the right answer
        (fact(best="Emma"), False),  # only repeats the question
        (fact(best=""), False),
    ],
)
def test_which_mistakes_count(example, usable):
    assert mistakes.usable_mistake(example) == usable


@pytest.fixture
def world(tmp_path, monkeypatch):
    """600 questions: 200 it knows, 200 it's sure and wrong about, 200 it's lost on."""
    monkeypatch.setattr(files, "ADAPTERS", tmp_path / "adapters")
    monkeypatch.setattr(files, "DATA", tmp_path)
    monkeypatch.setattr(files, "RESULTS", tmp_path)
    monkeypatch.setattr(files, "CHECKED", tmp_path / "checked.csv")
    questions = [Question(f"q{i:03}", f"question {i}?", f"group {i % 4}") for i in range(600)]
    facts = {}
    for i, q in enumerate(questions):
        right, wrong = f"answer number {i}", f"mistake number {i}"
        tries = {0: [right] * 10, 1: [wrong] * 10, 2: [f"guess {i} {n}" for n in range(10)]}[i % 3]
        facts[q.id] = Fact(
            q.id, q.text, q.category, [right], f"Put another way: {q.text}", tries[0], tries
        )
    known = [id for id, f in facts.items() if f.best == f.gold[0]]
    sets = {"known": known[:50], "replay": known[50:150], "tune": []}
    brain = FakeBrain({facts[i].text: facts[i].best for i in known}, ["something else"])
    return facts, sets, brain


def test_pairs_share_a_topic_and_nobody_is_in_two(world):
    facts, _, _ = world
    pairs = mistakes.make_pairs(list(facts.values()), 40)
    assert len(pairs) == 40
    assert len({id for pair in pairs for id in pair.values()}) == 80
    for pair in pairs:
        assert facts[pair["sure"]].category == facts[pair["unsure"]].category
        assert facts[pair["sure"]].best.startswith("mistake")
        assert facts[pair["unsure"]].best.startswith("guess")


def sheet(name="1"):
    return files.DATA / f"mistakes-to-read-fake-from-{name}.csv"


def test_the_sheet_gives_nothing_away(world):
    facts, _, _ = world
    pairs = mistakes.make_pairs(list(facts.values()), 40)
    mistakes.write_sheet(facts, pairs, sheet())
    with open(sheet(), newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["id", "question", "right_answers", "also_right", "keep"]
    text = json.dumps(rows)
    assert "mistake" not in text and "guess" not in text and "sure" not in text
    # Partners aren't next to each other, and the groups aren't in blocks.
    order = [r["id"] for r in rows]
    apart = [abs(order.index(p["sure"]) - order.index(p["unsure"])) for p in pairs]
    assert sum(apart) / len(apart) > 10


def test_asking_for_more_pairs_keeps_the_first_ones(world, monkeypatch):
    facts, _, _ = world
    monkeypatch.setattr(files, "load_facts", lambda brain: facts)
    monkeypatch.setattr(files, "load_gold", lambda: {id: f.gold for id, f in facts.items()})
    mistakes.pick("fake", 5)
    first = files.load_mistake_pairs("fake")
    mistakes.pick("fake", 8)
    assert files.load_mistake_pairs("fake")[:5] == first
    with open(sheet("6"), newline="") as f:
        new = {row["id"] for row in csv.DictReader(f)}
    assert len(new) == 6 and not new & {id for pair in first for id in pair.values()}
    with pytest.raises(SystemExit, match="8 pairs already"):
        mistakes.pick("fake", 8)


def test_a_dropped_question_takes_its_partner_along(world):
    facts, _, _ = world
    pairs = mistakes.make_pairs(list(facts.values()), 5)
    files.mistake_pairs_file("fake").write_text(json.dumps(pairs))

    def kept(keep=lambda id: "Yes", also=lambda id: "", facts=facts):
        with open(files.CHECKED, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "right_answers", "also_right", "keep"])
            for id in (id for pair in pairs for id in pair.values()):
                writer.writerow([id, " / ".join(facts[id].gold), also(id), keep(id)])
        corrected, yes = mistakes.read_checked(facts)
        return mistakes.kept_pairs("fake", corrected, yes)

    assert kept() == pairs
    odd_one = pairs[2]["unsure"]
    without = pairs[:2] + pairs[3:]
    assert kept(keep=lambda id: "no" if id == odd_one else "yes") == without
    # The same if what the model said turns out to be right after all.
    assert kept(also=lambda id: f"x / {facts[id].best}" if id == odd_one else "") == without
    # And if there's no good way to ask it in other words.
    plain = facts | {odd_one: replace(facts[odd_one], reworded=HELD_OUT)}
    assert kept(facts=plain) == without
    with pytest.raises(SystemExit, match="yes or no"):
        kept(keep=lambda id: "")


def test_short_forms_only_count_alone():
    harris = replace(fact(gold="Kamala Harris"), also_right=["Harris"])
    assert mistakes.marked_right("Harris", harris)
    assert mistakes.marked_right("It was Kamala Harris", harris)
    assert not mistakes.marked_right("Ed Harris", harris)


def test_a_run_can_stop_and_carry_on(world, tmp_path):
    facts, sets, brain = world
    pairs = mistakes.make_pairs(list(facts.values()), 40)
    path = tmp_path / "run.jsonl"
    mistakes.run(brain, facts, sets, pairs, path)
    rows = files.read_jsonl(path)
    assert len(rows) == 1 + 3 * 2 * 2 * 3  # before, then repeats, blocks, groups and passes
    path.write_text("".join(json.dumps(r) + "\n" for r in rows[:10]))
    mistakes.run(brain, facts, sets, pairs, path)
    assert files.read_jsonl(path) == rows

    found = mistakes.results(facts, sets["known"], pairs, rows)
    assert found["pairs"] == 40 and not found["enough_pairs"]
    # The pretend model learns everything equally well, so there's nothing to find.
    assert found["verdict"] in ("no difference that matters", "can't tell")


def test_the_sums_on_a_small_example(world):
    """Sure ones are fixed on every pass, unsure ones only on the last."""
    facts, _, _ = world
    pairs = mistakes.make_pairs(list(facts.values()), 4)
    known = ["q000", "q003"]
    said = {id: "nothing" for p in pairs for id in p.values()} | {k: facts[k].best for k in known}
    rows = [{"group": "before", "said": said}]
    for group in mistakes.GROUPS:
        for passes in mistakes.PASSES:
            ids = [p[group] for p in pairs]
            fixed = group == "sure" or passes == 3
            answers = {id: facts[id].gold[0] if fixed else "nothing" for id in ids}
            answers |= {
                "q000": facts["q000"].best,
                "q003": "gone" if group == "sure" else "answer number 3",
            }
            tries = {id: [facts[id].best] + ["x"] * 9 for id in ids} if passes == 3 else {}
            rows.append(
                {
                    "repeat": 0,
                    "block": 0,
                    "group": group,
                    "passes": passes,
                    "said": answers,
                    "tries": tries,
                }
            )
    found = mistakes.results(facts, known, pairs, rows)
    assert found["fixed_in_100"] == {"sure": 100, "unsure": 33.3}
    assert found["by_passes"] == {"sure": [100, 100, 100], "unsure": [0, 0, 100]}
    assert found["verdict"] == "confident mistakes are easier to fix"
    assert found["known_facts_lost"] == {"sure": 1, "unsure": 0}
    assert found["old_mistake_in_100_tries"] == {"sure": 10, "unsure": 10}
