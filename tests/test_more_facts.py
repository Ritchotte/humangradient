"""Finding more facts to practise on, without touching the ones that get scored."""

import json

import pytest

from brain.fake import FakeBrain
from brain.interface import Question
from experiment import files, more_facts
from experiment.baseline import is_real_rewording


def row(id, question, answer, type="generic"):
    return {
        "id": id,
        "question": question,
        "category": "books",
        "complexityType": type,
        "answer": {
            "answerType": "entity",
            "mention": answer,
            "answer": [{"name": "Q1", "label": {"en": answer}}],
        },
    }


@pytest.fixture
def mintaka(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "DATA", tmp_path)
    monkeypatch.setattr(files, "load_questions", lambda: [Question("t1", "Who wrote Dune?", "b")])
    monkeypatch.setattr(files, "load_gold", lambda: {"t1": ["Frank Herbert"]})
    parts = {
        "train": [
            row("t1", "Who wrote Dune?", "Frank Herbert"),
            row("t2", "What is the longest Tolkien book?", "The Silmarillion", "superlative"),
        ],
        "dev": [
            row("d1", "Who wrote Emma?", "Jane Austen"),
            row("d2", "Who is older, Emma or Harriet?", "Emma Woodhouse", "comparative"),
        ],
        "test": [
            row("a1", "Who wrote Dune", "Frank Herbert"),  # nearly t1, and its id sorts first
            row("a2", "Who wrote Heidi?", "Johanna Spyri"),
        ],
    }
    for part, rows in parts.items():
        files.mintaka_file(part).write_text(json.dumps(rows))


def test_only_asks_new_questions(mintaka):
    asked = {r["id"]: r["can_measure"] for r in more_facts.to_ask()}
    assert asked == {"t2": False, "d1": True, "a2": True}


def test_wide_leaves_out_anything_with_a_measured_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "RESULTS", tmp_path)
    said = {
        "a": ("Oslo", "Oslo"),
        "b": ("Rome", "Oslo"),
        "c": ("Oslo", "Rome"),
        "d": ("Rome", "Paris"),
    }
    files.write_jsonl(
        files.more_asked_file("fake"),
        [{"id": i, "text": i, "gold": [right], "best": best} for i, (right, best) in said.items()],
    )
    facts = {"m": files.Fact("m", "Where?", "b", ["Oslo"], "Where is it?", "Oslo", [])}
    sets = {"forgetting": ["m"], "known": [], "replay": []}
    assert [e.text for e in more_facts.wide("fake", sets, facts)] == ["d"]


def test_only_the_same_kind_of_question_gets_a_rewording(mintaka):
    knows = {
        "Who wrote Emma?": "Jane Austen",
        "What is the longest Tolkien book?": "The Silmarillion",
    }
    rows = more_facts.ask(FakeBrain(knows, ["Someone else"]), more_facts.to_ask())
    assert {r["id"]: len(r["samples"]) for r in rows} == {"t2": 10, "d1": 10, "a2": 0}

    replies = iter([["Emma was written by whom?"], ["Yes"]])
    facts = {f.id: f for f in more_facts.with_rewordings(lambda *_: next(replies), rows)}
    assert facts.keys() == {"t2", "d1"}
    assert facts["d1"].reworded == "Emma was written by whom?"
    assert not is_real_rewording(facts["t2"].reworded)
