"""The API from the outside: limits, the admin password, and no leaked answers."""

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from api.game import approve
from api.main import create_app
from api.snapshot import build


@pytest.fixture
def client(play):
    play.start()
    with TestClient(create_app(play.config)) as client:
        yield client


def me():
    return {"x-browser-id": str(uuid4())}


ADMIN = {"authorization": "Bearer let me in"}


def test_answering_a_question(client):
    who = me()
    question = client.get("/next-question", headers=who).json()["question"]
    assert set(question) == {"id", "text", "category"}  # nothing says if it's a check question
    assert client.get("/next-question", headers=who).json()["question"] == question
    reply = client.post(
        "/answers", headers=who, json={"question_id": question["id"], "text": "Dune"}
    )
    seen = reply.json()
    assert (seen["answered_today"], seen["limit"], seen["with_you"]) == (1, 20, 0)
    assert sum(guess["times"] for guess in seen["tries"]) == 10


def test_it_says_how_many_people_agree_with_you(client, play):
    id = play.one("SELECT min(question_id) FROM assignments")
    with play.db.connection() as conn:
        for person in (first := me(), second := me(), third := me()):
            conn.execute(
                "INSERT INTO handouts VALUES (%s, %s, %s, now() + interval '1 minute')",
                [id, person["x-browser-id"], person["x-browser-id"]],
            )
    counts = [
        client.post("/answers", headers=who, json={"question_id": id, "text": text}).json()[
            "with_you"
        ]
        for who, text in ((first, "Obama"), (second, "Dune"), (third, "Barack Obama"))
    ]
    assert counts == [0, 0, 1]


def test_i_dont_know_is_an_answer(client):
    who = me()
    question = client.get("/next-question", headers=who).json()["question"]
    reply = client.post(
        "/answers", headers=who, json={"question_id": question["id"], "dont_know": True}
    )
    assert reply.status_code == 200


def test_cant_answer_a_question_i_wasnt_given(client, play):
    id = play.one("SELECT min(question_id) FROM assignments")
    reply = client.post("/answers", headers=me(), json={"question_id": id, "text": "Dune"})
    assert reply.status_code == 409


def test_bad_answers_get_a_plain_message(client):
    who = me()
    question = client.get("/next-question", headers=who).json()["question"]
    reply = client.post(
        "/answers", headers=who, json={"question_id": question["id"], "text": "x" * 61}
    )
    assert (reply.status_code, reply.json()["detail"]) == (422, "Keep it under 60 characters.")


def test_daily_limit_per_browser(client, play):
    who = me()
    play.config.answers_per_browser = 2
    for _ in range(2):
        q = client.get("/next-question", headers=who).json()["question"]
        client.post("/answers", headers=who, json={"question_id": q["id"], "text": "Dune"})
    assert client.get("/next-question", headers=who).json()["question"] is None


def test_daily_limit_per_address(client, play):
    play.config.answers_per_address = 1
    codes = []
    for who in (me(), me()):
        q = client.get("/next-question", headers=who).json()["question"]
        reply = client.post("/answers", headers=who, json={"question_id": q["id"], "text": "Dune"})
        codes.append(reply.status_code)
    assert codes == [200, 429]


def test_addresses_are_stored_scrambled(client, play):
    who = me()
    q = client.get("/next-question", headers=who).json()["question"]
    client.post("/answers", headers=who, json={"question_id": q["id"], "text": "Dune"})
    stored = play.one("SELECT ip_hash FROM ip_hits")
    assert len(stored) == 64 and "testclient" not in stored


@pytest.mark.parametrize(
    "method, path",
    [
        ("get", "/admin/state"),
        ("post", "/admin/rounds/1/approve"),
        ("post", "/admin/jobs/1/retry"),
        ("post", "/admin/start"),
    ],
)
def test_admin_needs_the_password(client, method, path):
    assert client.request(method, path, json={}).status_code == 401
    wrong = {"authorization": "Bearer nope"}
    assert client.request(method, path, json={}, headers=wrong).status_code == 401


def test_every_admin_path_is_covered_above(client):
    paths = {r.path for r in client.app.routes if getattr(r, "path", "").startswith("/admin")}
    assert len(paths) == 4


def test_wont_start_online_with_laptop_settings(play):
    play.config.online = True
    with pytest.raises(RuntimeError), TestClient(create_app(play.config)):
        pass


def test_the_public_run_needs_the_bot_check(play):
    play.config.online, play.config.mode = True, "public"
    play.config.admin_token = play.config.ip_secret = "long enough to be fine"
    with pytest.raises(RuntimeError, match="TURNSTILE"):
        play.config.check()


def test_a_huge_request_is_refused(client):
    reply = client.post("/admin/rounds/1/approve", content=b"x" * 100_000)
    assert reply.status_code == 413


def test_unreadable_characters_get_a_plain_message(client):
    who = me()
    id = client.get("/next-question", headers=who).json()["question"]["id"]
    for text in ('"a\\u0000b"', '"\\ud800"'):
        body = f'{{"question_id": "{id}", "text": {text}}}'
        headers = who | {"content-type": "application/json"}
        reply = client.post("/answers", headers=headers, content=body)
        assert reply.status_code == 422
    vote = {"question_id": "a\u0000", "choice": 0}
    assert client.post("/big-answers", headers=who, json=vote).status_code == 422


def test_a_whole_ipv6_block_counts_as_one_network(play):
    play.config.trust_proxy = True
    play.config.answers_per_address = 1
    play.start()
    with TestClient(create_app(play.config)) as client:
        for n, expected in ((1, 200), (2, 429)):
            who = me() | {"x-forwarded-for": f"2001:db8::{n}"}
            id = client.get("/next-question", headers=who).json()["question"]["id"]
            body = {"question_id": id, "text": "Dune"}
            assert client.post("/answers", headers=who, json=body).status_code == expected


def test_nobody_can_see_which_side_is_asking(client):
    rounds = client.get("/snapshot.json").json()["rounds"]
    assert {r["status"]: r["arm"] for r in rounds if r["status"] != "done"} == {"collecting": None}


def test_no_password_set_means_nobody_gets_in(play):
    play.config.admin_token = ""
    with TestClient(create_app(play.config)) as client:
        assert client.get("/admin/state", headers={"authorization": "Bearer "}).status_code == 401


def test_the_public_run_stays_closed_without_passing(play):
    play.config.mode = "public"
    with TestClient(create_app(play.config)) as client:
        reply = client.post("/admin/start", headers=ADMIN)
    assert reply.status_code == 409
    assert "checks" in reply.json()["detail"]


def test_right_answers_never_come_out(play):
    """Mark every right answer, run a whole round, then look for the mark everywhere."""
    with play.db.connection() as conn:
        conn.execute("UPDATE gold_answers SET answers = array['GOLDMARK ' || question_id]")
    play.start()
    play.answer_everything(say=lambda q: "Dune")
    with TestClient(create_app(play.config)) as client:
        state = client.get("/admin/state", headers=ADMIN)
        for r in state.json()["rounds"]:
            client.post(f"/admin/rounds/{r['id']}/approve", headers=ADMIN, json={"reject": []})
        play.work()
        pages = [
            client.get(path, headers={**me(), **ADMIN})
            for path in (
                "/next-question",
                "/snapshot.json",
                "/brain.json",
                "/big-questions",
                "/health",
                "/admin/state",
            )
        ]
    assert all(p.status_code == 200 for p in pages)
    assert len(pages[1].json()["lessons"]) > 0
    assert "GOLDMARK" not in state.text
    for page in pages:
        assert "GOLDMARK" not in page.text, page.url


def test_big_questions(client):
    question = client.get("/big-questions").json()[0]
    who = me()
    for _ in range(2):  # voting twice counts once
        split = client.post(
            "/big-answers", headers=who, json={"question_id": question["id"], "choice": 0}
        ).json()
    assert split["people"] == [1, 0, 0, 0, 0]
    assert sum(split["model"]) == 100


def test_health(client):
    assert client.get("/health").json()["ok"]


def test_what_it_was_sure_of_and_got_wrong(client, play):
    """It counts them right away, but shows one only once nobody is being asked it."""
    id = play.one("SELECT min(question_id) FROM assignments")
    with play.db.connection() as conn:
        conn.execute("UPDATE questions SET start_uncertainty = NULL")
        conn.execute(
            "UPDATE questions SET start_uncertainty = 0, model_answer = 'Nope' WHERE id = %s", [id]
        )
        conn.execute("UPDATE scores SET greedy_right = false WHERE question_id = %s", [id])
        assert build(conn, play.config)["sure_and_wrong"] == {"total": 1, "examples": []}

    play.answer_everything()
    for r in play.rows("SELECT id FROM rounds WHERE status = 'review'"):
        with play.db.connection() as conn:
            approve(conn, r["id"], reject=[])
    play.work()
    with play.db.connection() as conn:
        shown = build(conn, play.config)["sure_and_wrong"]["examples"]
    assert [(e["id"], e["model_answer"]) for e in shown] == [(id, "Nope")]
