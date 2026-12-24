"""The site's API. uvicorn api.main:app --reload"""

import hashlib
import hmac
import json
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from ipaddress import ip_address, ip_network
from pathlib import Path
from typing import Annotated
from uuid import UUID, uuid4

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from api import game, log
from api.config import Config
from api.db import connect, migrate, one
from api.rules import problem_with
from api.snapshot import Cached, build, build_brain, checks_file
from worker import queue

BIGGEST_BODY = 16 * 1024
BRAIN_MAPS = Path(__file__).parent / "data"


class Answer(BaseModel):
    question_id: str = Field(max_length=100, pattern=r"^[\w-]+$")
    text: str = Field("", max_length=300)  # the real limit is 60, with a kinder message
    dont_know: bool = False
    turnstile: str = Field("", max_length=4000)


class Vote(BaseModel):
    question_id: str = Field(max_length=100, pattern=r"^[\w-]+$")
    choice: int


class Approval(BaseModel):
    reject: list[str] = Field(default_factory=list, max_length=100)


class SmallBodies:
    """Refuse big requests while they arrive, before anything keeps them in memory."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        seen = 0

        async def counted() -> Message:
            nonlocal seen
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > BIGGEST_BODY:
                raise HTTPException(413, "That's too much text.")
            return message

        await self.app(scope, counted, send)


def create_app(config: Config | None = None, wake: Callable[[], object] = lambda: None) -> FastAPI:
    """wake is called when there's new work, for hosts that start workers on demand."""
    config = config or Config()
    log.set_up()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        config.check()
        app.state.db = connect(config.database_url, config.pool_connections)
        migrate(app.state.db)
        yield
        app.state.db.close()

    app = FastAPI(title="Human Gradient", lifespan=lifespan)
    app.add_middleware(SmallBodies)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[config.site_origin],
        allow_methods=["GET", "POST"],
        allow_headers=["content-type", "x-browser-id", "authorization"],
    )

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        token = log.context.set({"request": uuid4().hex[:12]})
        started = time.monotonic()
        try:
            response = await call_next(request)
            log.event(
                "request",
                method=request.method,
                path=request.url.path,
                status=response.status_code,
                ms=round((time.monotonic() - started) * 1000, 1),
            )
            return response
        finally:
            log.context.reset(token)

    @app.exception_handler(game.Refused)
    def refused(request: Request, error: game.Refused):
        return JSONResponse({"detail": str(error)}, status_code=error.status)

    @app.exception_handler(RequestValidationError)
    def unreadable(request: Request, error: RequestValidationError):
        # The usual reply repeats what was sent, and that can be unprintable.
        return JSONResponse({"detail": "I can't read that request."}, status_code=422)

    def browser(x_browser_id: Annotated[UUID, Header()]) -> str:
        """A random id the visitor's browser made up. It says nothing about them."""
        return str(x_browser_id)

    def admin(authorization: Annotated[str, Header()] = "") -> None:
        given = authorization.removeprefix("Bearer ").encode()
        # With no token set, nobody gets in. compare_digest takes the same time
        # whether the first letter or the last one is wrong.
        if not config.admin_token or not hmac.compare_digest(given, config.admin_token.encode()):
            raise HTTPException(401, "Wrong password.")

    Browser = Annotated[str, Depends(browser)]

    def address(request: Request) -> str:
        if config.trust_proxy:
            # The last entry is the one my host's proxy added. Earlier ones come
            # from the visitor and could say anything.
            forwarded = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
            if forwarded:
                return forwarded
        return request.client.host if request.client else "unknown"

    def network(request: Request) -> str:
        """One home gets a huge block of IPv6 addresses, so the block counts as one."""
        try:
            ip = ip_address(address(request))
        except ValueError:
            return address(request)
        return str(ip_network(f"{ip}/64", strict=False)) if ip.version == 6 else str(ip)

    def scramble(request: Request) -> str:
        return hmac.new(
            config.ip_secret.encode(), network(request).encode(), hashlib.sha256
        ).hexdigest()

    def check_human(token: str) -> None:
        if not config.turnstile_secret:
            return
        try:
            reply = httpx.post(
                "https://challenges.cloudflare.com/turnstile/v0/siteverify",
                data={"secret": config.turnstile_secret, "response": token},
                timeout=10,
            )
            passed = reply.json().get("success")
        except (httpx.HTTPError, ValueError):
            log.log.warning("bot check is unreachable", exc_info=True)
            raise game.Refused("The bot check is down. Try again in a minute.", 503) from None
        if not passed:
            raise game.Refused("The bot check didn't go through. Refresh and try again.", 403)

    def db():
        return app.state.db.connection()

    @app.get("/next-question")
    def next_question(who: Browser, request: Request):
        with db() as conn:
            given = game.answered_today(conn, who)
            question = None
            if given < config.answers_per_browser:
                question = game.next_question(
                    conn, who, scramble(request), config.places_per_network
                )
        return {
            "question": question,
            "answered_today": given,
            "limit": config.answers_per_browser,
        }

    @app.post("/answers")
    def post_answer(answer: Answer, who: Browser, request: Request):
        text = "" if answer.dont_know else answer.text.strip()
        if not answer.dont_know and (problem := problem_with(text)):
            raise HTTPException(422, problem)
        check_human(answer.turnstile)  # before the transaction, since it's slow
        with db() as conn:
            game.limit_network(conn, scramble(request), config.answers_per_address)
            given = game.submit(conn, who, answer.question_id, text, config.answers_per_browser)
        return {"answered_today": given, "limit": config.answers_per_browser}

    def make(builder):
        def run():
            with db() as conn:
                return builder(conn, config)

        return run

    snapshot, brain = Cached(make(build)), Cached(make(build_brain))
    cache = {"cache-control": "public, max-age=10"}

    @app.get("/snapshot.json")
    def get_snapshot():
        return JSONResponse(snapshot.get(), headers=cache)

    @app.get("/brain.json")
    def get_brain():
        return JSONResponse(brain.get(), headers=cache)

    @app.get("/brain-map.json")
    def get_brain_map():
        path = BRAIN_MAPS / f"brain-map-{config.brain}.json"
        if not path.exists():
            raise HTTPException(404, "There's no map for this model yet.")
        return JSONResponse(
            json.loads(path.read_text("utf-8")), headers={"cache-control": "public, max-age=3600"}
        )

    @app.get("/big-questions")
    def get_big_questions():
        with db() as conn:
            return game.big_questions(conn)

    @app.post("/big-answers")
    def post_vote(vote: Vote, who: Browser, request: Request):
        with db() as conn:
            game.limit_network(conn, scramble(request), config.answers_per_address)
            return game.vote(conn, who, scramble(request), vote.question_id, vote.choice)

    @app.get("/health")
    def health():
        with db() as conn:
            waiting = one(
                conn,
                """SELECT coalesce(extract(epoch FROM now() - min(run_at)), 0)::float AS age
                   FROM jobs WHERE state = 'ready' AND run_at <= now()""",
            )["age"]
        return {"ok": waiting < 15 * 60, "oldest_waiting_job_seconds": round(waiting)}

    @app.get("/admin/state", dependencies=[Depends(admin)])
    def admin_state():
        with db() as conn:
            rounds = conn.execute(
                "SELECT id, arm, number, status FROM rounds WHERE mode = %s ORDER BY number DESC, arm",
                [config.mode],
            ).fetchall()
            # What people said and what they agreed on. Not the right answer: if
            # I saw it, I'd be tempted to fix things, and then it isn't the
            # crowd teaching the model.
            review = conn.execute(
                """SELECT a.round_id, q.id, q.text, q.category, a.status, a.answer,
                          (SELECT coalesce(json_agg(text ORDER BY id), '[]') FROM answers
                           WHERE question_id = q.id) AS answers
                   FROM assignments a JOIN rounds r ON r.id = a.round_id
                   JOIN questions q ON q.id = a.question_id
                   WHERE r.mode = %s AND r.status IN ('collecting', 'review')
                   ORDER BY a.round_id, q.id""",
                [config.mode],
            ).fetchall()
            jobs = conn.execute(
                """SELECT id, round_id, kind, state, attempts, error, round(seconds) AS seconds,
                          extract(epoch FROM now() - created_at)::int AS age
                   FROM jobs ORDER BY id DESC LIMIT 30"""
            ).fetchall()
            busy = one(
                conn,
                """SELECT coalesce(sum(seconds), 0) AS s FROM jobs
                   WHERE greatest(created_at, finished_at) > now() - interval '1 day'""",
            )["s"]
        return {
            "mode": config.mode,
            "rounds": rounds,
            "review": review,
            "jobs": [{**j, "seconds": int(j["seconds"])} for j in jobs],
            "spent_today": round(busy * config.gpu_price, 2),
        }

    @app.post("/admin/rounds/{round_id}/approve", dependencies=[Depends(admin)])
    def approve(round_id: int, approval: Approval):
        with db() as conn:
            game.approve(conn, round_id, approval.reject)
        log.event("round approved", round=round_id, rejected=len(approval.reject))
        wake()
        return {"ok": True}

    @app.post("/admin/jobs/{job_id}/retry", dependencies=[Depends(admin)])
    def retry(job_id: int):
        with db() as conn:
            if not queue.retry(conn, job_id):
                raise game.Refused("Only a job that gave up can be retried.")
        wake()
        return {"ok": True}

    @app.post("/admin/start", dependencies=[Depends(admin)])
    def start():
        """Opens a run. The public one only opens if the real model passed its checks."""
        if config.mode == "public":
            path = checks_file(config.brain)
            checks = json.loads(path.read_text("utf-8")) if path.exists() else {}
            if config.brain == "fake" or not checks.get("may_open"):
                raise game.Refused("The model hasn't passed its checks, so this stays closed.")
        with db() as conn:
            game.start_run(conn, config.mode)
        wake()
        return {"ok": True}

    return app


app = create_app()
