"""Shared setup. Database tests need a real Postgres that they may wipe:

export TEST_DATABASE_URL=postgresql://localhost/human_gradient_test
"""

import os
from uuid import uuid4

import pytest


@pytest.fixture(scope="session")
def database_url():
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        if os.environ.get("CI"):
            pytest.fail("CI has to run the database tests")  # never skip them quietly
        pytest.skip("set TEST_DATABASE_URL to run the database tests")
    assert url.split("?")[0].endswith("_test"), (
        "This wipes the database, so its name must end in _test"
    )
    return url


@pytest.fixture
def config(database_url, tmp_path):
    from api.config import Config

    return Config(
        database_url=database_url,
        mode="demo",
        brain="fake",
        admin_token="let me in",
        adapters=tmp_path / "adapters",
        rounds=2,
    )


@pytest.fixture
def db(database_url):
    """A database with the demo questions and nothing else."""
    from api.db import connect, migrate
    from api.seed import seed

    pool = connect(database_url, size=12)
    migrate(pool)
    with pool.connection() as conn:
        conn.execute("TRUNCATE rounds, questions, big_questions, ip_hits, notes CASCADE")
    seed(pool)
    yield pool
    pool.close()


@pytest.fixture
def brain(config, db):
    from api.brains import load_brain

    brain = load_brain(config, db)
    brain.seconds = 0
    return brain


@pytest.fixture
def play(db, brain, config):
    return Play(db, brain, config)


class Play:
    """Shortcuts for walking a round through the whole system."""

    def __init__(self, db, brain, config):
        self.db, self.brain, self.config = db, brain, config

    def work(self):
        from worker.run import work_once

        while work_once(self.db, self.brain, self.config):
            pass

    def start(self):
        """Measure the original model and open round 1 for both sides."""
        from api.game import start_run

        with self.db.connection() as conn:
            start_run(conn, "demo")
        self.work()

    def rows(self, sql, *values):
        with self.db.connection() as conn:
            return conn.execute(sql, values).fetchall()

    def one(self, sql, *values):
        return next(iter(self.rows(sql, *values)[0].values()))

    def gold(self, question_id):
        return self.one("SELECT answers[1] FROM gold_answers WHERE question_id = %s", question_id)

    def answer_everything(self, people=2, say=None):
        """Each person answers every question they're handed."""
        from api.game import next_question, submit

        for _ in range(people):
            person = str(uuid4())
            while True:
                with self.db.connection() as conn:
                    question = next_question(conn, person, person)  # each at home
                    if not question:
                        break
                    # Check questions get the right answer, or the person stops counting.
                    is_check = self.one("SELECT set FROM questions WHERE id = %s", question["id"])
                    honest = say is None or is_check == "check"
                    text = self.gold(question["id"]) if honest else say(question)
                    submit(conn, person, question["id"], text, limit=1000)
