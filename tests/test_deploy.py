"""The code that runs on Modal, called here like any other function."""

import importlib.util
from pathlib import Path

import pytest

from api import game

pytest.importorskip("modal")
DEPLOY = Path(__file__).parent.parent / "deploy"


def load(name):
    spec = importlib.util.spec_from_file_location(name, DEPLOY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_chores_wake_the_worker_and_it_does_every_job(play, config, monkeypatch, tmp_path):
    host = load("modal_app")
    commits, wakes = [], []
    monkeypatch.setattr(host, "volume", type("Volume", (), {"commit": lambda: commits.append(1)}))
    monkeypatch.setattr(host.work, "spawn", lambda: wakes.append(1), raising=False)
    monkeypatch.setenv("DATABASE_URL", config.database_url)
    monkeypatch.setenv("ADAPTERS", str(tmp_path / "adapters"))

    # The first visit of the day opens a new demo, which leaves two jobs waiting.
    assert host.chores.local() is True
    assert len(wakes) == 1
    assert host.work.local() == 4  # measure the model for both sides, then choose for both
    assert play.one("SELECT count(*) FROM rounds WHERE status = 'collecting'") == 2

    assert host.chores.local() is False
    assert len(wakes) == 1

    play.answer_everything()
    for r in play.rows("SELECT id FROM rounds WHERE status = 'review'"):
        with play.db.connection() as conn:
            game.approve(conn, r["id"], reject=[])
    host.work.local()
    assert len(commits) == 2  # once for each side's new add-ons


def test_rehearsal_starts_are_shared_out():
    jobs = load("start").jobs
    shared = jobs("rehearse", ["--starts", "3"])
    assert [args[-2:] for _, args, _ in shared] == [["--only", str(i)] for i in range(3)]
    assert [log for _, _, log in shared] == ["rehearse-0", "rehearse-1", "rehearse-2"]
    assert jobs("baseline", ["run"]) == [("baseline", ["run", "--brain", "gemma"], "baseline")]
    assert jobs("build_pool", ["filter"]) == [("build_pool", ["filter"], "build_pool")]


def test_a_step_keeps_its_log_and_stops_on_time(monkeypatch, tmp_path):
    host = load("modal_experiment")
    volume = type("Volume", (), {"commit": lambda: None, "reload": lambda: None})
    monkeypatch.setattr(host, "data", volume)
    monkeypatch.setattr(host, "results", volume)
    monkeypatch.setattr(host, "FOLDER", tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "experiment").mkdir()
    (tmp_path / "experiment" / "works.py").write_text("print('hello')")
    (tmp_path / "experiment" / "hangs.py").write_text("import time; time.sleep(60)")

    host.run.local("works", [], 1, "works")
    log = (tmp_path / "results/logs/works.txt").read_text()
    assert log == "hello\n--- works ended. Exit code 0.\n"

    with pytest.raises(RuntimeError, match="Stopped after"):
        host.run.local("hangs", [], 0.01, "hangs")
    assert "Stopped after" in (tmp_path / "results/logs/hangs.txt").read_text()
