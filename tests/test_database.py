"""The things that only go wrong with a real database: crashes, races and roles."""

import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import psycopg
import pytest

from api import backup, game
from api.db import as_trainer
from api.rules import MOST
from worker import jobs, queue
from worker.run import tidy, work_once


def together(tasks):
    """Run the tasks at the same moment, each on its own thread."""
    gate = Barrier(len(tasks))

    def run(task):
        gate.wait()
        return task()

    with ThreadPoolExecutor(len(tasks)) as pool:
        return [f.result() for f in [pool.submit(run, t) for t in tasks]]


# The whole path


def test_a_full_run(play):
    play.start()
    for number in (1, 2):
        play.answer_everything()
        rounds = play.rows("SELECT id FROM rounds WHERE status = 'review'")
        assert len(rounds) == 2
        for r in rounds:
            with play.db.connection() as conn:
                game.approve(conn, r["id"], reject=[])
        play.work()
    assert play.one("SELECT count(*) FROM rounds WHERE status = 'done'") == 6
    assert play.one("SELECT count(*) FROM jobs WHERE state <> 'done'") == 0
    # 32 pool and 8 known questions, scored for every round
    assert play.one("SELECT count(*) FROM scores") == 6 * 40


def test_a_rejected_answer_is_never_trained(play):
    play.start()
    play.answer_everything()
    round = play.rows("SELECT id FROM rounds WHERE status = 'review' ORDER BY id")[0]["id"]
    bad = play.rows("SELECT question_id FROM assignments WHERE round_id = %s", round)[0][
        "question_id"
    ]
    with play.db.connection() as conn:
        game.approve(conn, round, reject=[bad])
    play.work()
    states = {
        r["question_id"]: r["status"]
        for r in play.rows("SELECT question_id, status FROM assignments WHERE round_id = %s", round)
    }
    assert states.pop(bad) == "dropped"
    assert set(states.values()) == {"trained"}


def test_a_wrong_crowd_teaches_the_wrong_thing(play):
    """The right answer must not sneak into training."""
    play.start()
    play.answer_everything(say=lambda q: "Bananas")
    round = play.rows("SELECT id FROM rounds WHERE status = 'review' ORDER BY id")[0]["id"]
    with play.db.connection() as conn:
        game.approve(conn, round, reject=[])
    play.work()
    taught = play.rows("SELECT DISTINCT answer FROM assignments WHERE round_id = %s", round)
    assert taught == [{"answer": "Bananas"}]


# Who can read what


def test_the_trainer_cant_read_the_right_answers(db):
    with as_trainer(db) as conn:
        conn.execute("SELECT text FROM questions LIMIT 1")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("SELECT * FROM gold_answers")


def test_the_trainer_role_doesnt_stick_to_the_connection(db):
    with as_trainer(db):
        pass
    for _ in range(3):
        with db.connection() as conn:
            conn.execute("SELECT 1 FROM gold_answers LIMIT 1")


def test_every_table_is_closed_to_supabase_visitors(play):
    """A stranger's role can't read anything, even with table rights, and no table was missed."""
    assert (
        play.rows(
            """SELECT relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
           WHERE n.nspname = 'public' AND relkind = 'r' AND NOT relrowsecurity"""
        )
        == []
    )
    with play.db.connection() as conn, conn.transaction(force_rollback=True):
        conn.execute("CREATE ROLE stranger")
        conn.execute(f"GRANT stranger TO {conn.info.user}")
        conn.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO stranger")
        conn.execute("SET LOCAL ROLE stranger")
        assert conn.execute("SELECT count(*) AS n FROM questions").fetchone()["n"] == 0


# The queue


def test_two_workers_never_get_the_same_job(play):
    with play.db.connection() as conn:
        game.start_run(conn, "demo")  # two jobs

    def claim():
        with play.db.connection() as conn:
            return queue.claim(conn)

    got = [job["id"] for job in together([claim] * 8) if job]
    assert len(got) == len(set(got)) == 2


def test_both_sides_choosing_the_same_questions_at_once(play):
    """This used to leave each side waiting for the other until Postgres stopped one."""
    with play.db.connection() as conn:
        game.start_run(conn, "demo")
    work_once(play.db, play.brain, play.config)
    work_once(play.db, play.brain, play.config)
    play.brain.choose = lambda pool, k, seed, adapter=None: [q.id for q in pool[:k]][::-1]
    together([lambda: work_once(play.db, play.brain, play.config)] * 2)
    assert play.one("SELECT count(*) FROM rounds WHERE status = 'collecting'") == 2


def test_approving_twice_makes_one_job(play):
    play.start()
    play.answer_everything()
    round = play.rows("SELECT id FROM rounds WHERE status = 'review' ORDER BY id")[0]["id"]

    def approve():
        try:
            with play.db.connection() as conn:
                game.approve(conn, round, reject=[])
            return "ok"
        except game.Refused:
            return "refused"

    assert sorted(together([approve] * 4)) == ["ok", "refused", "refused", "refused"]
    assert play.one("SELECT count(*) FROM jobs WHERE round_id = %s AND kind = 'train'", round) == 1


def ready_to_train(play):
    play.start()
    play.answer_everything()
    round = play.rows("SELECT id FROM rounds WHERE status = 'review' ORDER BY id")[0]["id"]
    with play.db.connection() as conn:
        game.approve(conn, round, reject=[])
    return round


def test_a_crash_after_training_but_before_saving(play, monkeypatch):
    """The worker trains, then dies. The next one reuses the training and saves once."""
    round = ready_to_train(play)
    trainings = []
    real_train = play.brain.train

    def counted(rows, folder, settings):
        trainings.append(folder)
        real_train(rows, folder, settings)

    monkeypatch.setattr(play.brain, "train", counted)

    class PowerCut(BaseException):
        """Not an Exception, so nothing catches it and tidies up."""

    def dies(*_):
        raise PowerCut

    monkeypatch.setattr(play.brain, "answer", dies)
    with pytest.raises(PowerCut):
        work_once(play.db, play.brain, play.config, lease_seconds=0.3)
    assert (
        play.one("SELECT state FROM jobs WHERE round_id = %s AND kind = 'train'", round)
        == "running"
    )
    assert play.one("SELECT count(*) FROM scores WHERE round_id = %s", round) == 0

    monkeypatch.undo()
    monkeypatch.setattr(play.brain, "train", counted)
    time.sleep(0.4)  # the dead worker's lease runs out
    play.work()
    assert play.one("SELECT status FROM rounds WHERE id = %s", round) == "done"
    assert play.one("SELECT count(*) FROM scores WHERE round_id = %s", round) == 40
    assert len(trainings) == 2  # the real one and the scrambled one, once each


def test_a_worker_that_lost_its_lease_saves_nothing(play):
    """A slow worker wakes up after someone else took over its job."""
    round = ready_to_train(play)
    with play.db.connection() as conn:
        slow = queue.claim(conn, lease_seconds=0)
    with play.db.connection() as conn:
        quick = queue.claim(conn)
    assert slow["id"] == quick["id"]
    with pytest.raises(queue.LeaseLost):
        jobs.train(play.db, play.brain, play.config, slow)
    assert play.one("SELECT count(*) FROM scores WHERE round_id = %s", round) == 0
    jobs.train(play.db, play.brain, play.config, quick)
    assert play.one("SELECT count(*) FROM scores WHERE round_id = %s", round) == 40


def test_three_failures_then_it_gives_up_and_tells_me(play, monkeypatch):
    round = ready_to_train(play)
    play.brain.failures = 99
    monkeypatch.setattr(queue, "WAIT_SECONDS", 0)
    play.work()
    job = play.rows("SELECT * FROM jobs WHERE round_id = %s AND kind = 'train'", round)[0]
    assert (job["state"], job["attempts"]) == ("dead", 3)
    assert "told to fail" in job["error"]
    assert play.one("SELECT status FROM rounds WHERE id = %s", round) == "failed"

    emails = []
    monkeypatch.setattr(
        "worker.run.send_email", lambda config, subject, body: emails.append(subject)
    )
    play.config.mode = "public"  # so tidy doesn't start a new demo day
    tidy(play.db, play.config)
    tidy(play.db, play.config)
    assert emails == [f"Human Gradient: job {job['id']} gave up"]  # once, not every time

    play.brain.failures = 0
    with play.db.connection() as conn:
        assert queue.retry(conn, job["id"])
    play.work()
    assert play.one("SELECT status FROM rounds WHERE id = %s", round) == "done"


def test_a_job_waits_before_trying_again(play):
    ready_to_train(play)
    play.brain.failures = 1
    assert work_once(play.db, play.brain, play.config)
    assert not work_once(play.db, play.brain, play.config)  # not yet


# People


def test_no_question_goes_to_more_than_five_people(play):
    play.start()
    with play.db.connection() as conn:  # leave a single open question
        conn.execute(
            """UPDATE assignments SET status = 'dropped' WHERE question_id <>
               (SELECT min(question_id) FROM assignments)"""
        )

    def ask():
        with play.db.connection() as conn:
            return game.next_question(conn, str(uuid4()), str(uuid4()))

    only = play.one("SELECT min(question_id) FROM assignments")
    got = [q["id"] for q in together([ask] * 12)]
    assert got.count(only) == MOST


def test_answers_collected_early_fill_a_later_round(play):
    """With nothing open, people answer pool questions that get used once they're picked."""
    play.start()
    play.answer_everything(people=12)
    for r in play.rows("SELECT id FROM rounds WHERE status = 'review'"):
        with play.db.connection() as conn:
            game.approve(conn, r["id"], reject=[])
    play.work()
    later = play.rows("SELECT status FROM rounds WHERE number = 2")
    assert later == [{"status": "review"}] * 2  # straight to review, nobody asked again


def test_one_network_cant_hold_every_question(play, monkeypatch):
    play.start()
    monkeypatch.setattr(game, "MOST_HELD", 3)
    with play.db.connection() as conn:
        for _ in range(3):
            game.next_question(conn, str(uuid4()), "script")
        with pytest.raises(game.Refused):
            game.next_question(conn, str(uuid4()), "script")
        assert game.next_question(conn, str(uuid4()), "someone else")


def test_one_network_cant_agree_with_itself(play):
    """In the public run, a new browser id on the same network isn't a new person."""
    play.start()
    for _ in range(60):
        me = str(uuid4())
        with play.db.connection() as conn:
            question = game.next_question(conn, me, "script", places_per_network=1)
            if question is None:
                break
            game.submit(conn, me, question["id"], "Bananas", limit=20)
    assert play.one("SELECT count(*) FROM assignments WHERE status <> 'open'") == 0


def test_one_network_cant_shut_others_out(play):
    """Even in the demo, where one network can take four of the five places."""
    play.start()
    with play.db.connection() as conn:
        for _ in range(game.MOST_HELD):
            game.next_question(conn, str(uuid4()), "script", places_per_network=4)
        given = game.next_question(conn, str(uuid4()), "visitor", places_per_network=4)
    asked = {r["question_id"] for r in play.rows("SELECT question_id FROM assignments")}
    assert given["id"] in asked


def test_one_person_answering_twice_at_once(play):
    play.start()
    me = str(uuid4())
    with play.db.connection() as conn:
        question = game.next_question(conn, me, "somewhere")

    def answer():
        try:
            with play.db.connection() as conn:
                game.submit(conn, me, question["id"], "something", limit=20)
            return True
        except game.Refused:
            return False

    assert sum(together([answer] * 5)) == 1
    assert play.one("SELECT count(*) FROM answers") == 1


def test_two_people_finishing_a_round_together(play):
    """Each sees the other's question as still open. Without a lock it hangs."""
    for _ in range(5):
        with play.db.connection() as conn:
            conn.execute("TRUNCATE rounds, answers, handouts CASCADE")
            round = conn.execute(
                "INSERT INTO rounds (mode, arm, number, status) VALUES ('demo','own',1,'collecting') RETURNING id"
            ).fetchone()["id"]
            ids = [
                r["id"] for r in conn.execute("SELECT id FROM questions WHERE set = 'pool' LIMIT 2")
            ]
            people = [str(uuid4()), str(uuid4())]
            for id, person in zip(ids, people):
                conn.execute("INSERT INTO assignments VALUES (%s, %s)", [round, id])
                conn.execute(
                    "INSERT INTO answers (question_id, browser_id, text) VALUES (%s, %s, 'Dune')",
                    [id, str(uuid4())],
                )
                conn.execute(
                    "INSERT INTO handouts VALUES (%s, %s, 'x', now() + interval '1 minute')",
                    [id, person],
                )

        def answer(id, person):
            with play.db.connection() as conn:
                game.submit(conn, person, id, "Dune", limit=20)

        together([lambda i=i, p=p: answer(i, p) for i, p in zip(ids, people)])
        assert play.one("SELECT status FROM rounds") == "review"


def test_a_careless_person_stops_counting(play):
    play.start()
    careless = str(uuid4())
    checks = play.rows("SELECT id FROM questions WHERE set = 'check' LIMIT 2")
    question = play.one("SELECT min(question_id) FROM assignments")
    with play.db.connection() as conn:
        for c in checks:
            conn.execute(
                """INSERT INTO answers (question_id, browser_id, text, is_check, check_right)
                   VALUES (%s, %s, 'asdf', true, false)""",
                [c["id"], careless],
            )
        for person in (careless, str(uuid4())):
            conn.execute(
                "INSERT INTO answers (question_id, browser_id, text) VALUES (%s, %s, 'Dune')",
                [question, person],
            )
        game.settle(conn, question)
    assert (
        play.one("SELECT status FROM assignments WHERE question_id = %s LIMIT 1", question)
        == "open"
    )


# The demo day


def test_the_demo_starts_over_each_day(play):
    tidy(play.db, play.config)
    play.work()
    play.answer_everything(people=1)
    tidy(play.db, play.config)
    assert play.one("SELECT count(*) FROM answers") > 0  # same day, nothing deleted
    with play.db.connection() as conn:
        conn.execute("UPDATE notes SET value = '2000-01-01' WHERE key = 'demo day'")
    tidy(play.db, play.config)
    assert play.one("SELECT count(*) FROM answers") == 0
    assert play.one("SELECT count(*) FROM rounds") == 2


def test_a_public_run_is_never_deleted(play):
    with play.db.connection() as conn:
        game.start_run(conn, "public")
    with pytest.raises(game.Refused), play.db.connection() as conn:
        game.clear_run(conn)


# Backups


def test_a_backup_comes_back_the_same(play, tmp_path):
    play.start()
    play.answer_everything()
    before = {t: play.rows(f"SELECT * FROM {t} ORDER BY 1, 2") for t in backup.TABLES}
    backup.save(play.db, tmp_path / "copy")

    with pytest.raises(SystemExit):
        backup.restore(play.db, tmp_path / "copy")  # there's data in the way

    with play.db.connection() as conn:
        conn.execute("TRUNCATE questions, rounds, big_questions, notes RESTART IDENTITY CASCADE")
    backup.restore(play.db, tmp_path / "copy")
    assert {t: play.rows(f"SELECT * FROM {t} ORDER BY 1, 2") for t in backup.TABLES} == before

    # And the run carries on from there, with new ids that don't clash.
    for r in play.rows("SELECT id FROM rounds WHERE status = 'review'"):
        with play.db.connection() as conn:
            game.approve(conn, r["id"], reject=[])
    play.work()
    assert play.one("SELECT count(*) FROM rounds WHERE status = 'done'") == 4


def test_two_people_answering_the_same_question_at_once(play):
    """These used to wait for each other until Postgres stopped one of them."""
    play.start()
    for id in [r["question_id"] for r in play.rows("SELECT question_id FROM assignments")]:
        people = [str(uuid4()) for _ in range(MOST)]
        with play.db.connection() as conn:
            for person in people:
                conn.execute(
                    "INSERT INTO handouts VALUES (%s, %s, %s, now() + interval '1 minute')",
                    [id, person, person],
                )

        def answer(person, id=id):
            with play.db.connection() as conn:
                game.submit(conn, person, id, "Dune", limit=20)

        together([lambda p=p: answer(p) for p in people])
    assert play.one("SELECT count(*) FROM assignments WHERE status = 'open'") == 0
