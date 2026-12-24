"""Claims jobs and does them.

python -m worker.run          keep going, for a laptop or a small server
python -m worker.run --once   empty the queue and stop
"""

import argparse
import smtplib
import threading
import time
import traceback
from email.message import EmailMessage
from urllib.parse import unquote, urlparse

from api import game, log
from api.brains import load_brain
from api.config import Config
from api.db import Pool, Row, connect, migrate
from brain.interface import Brain
from worker import jobs, queue


def keep_lease(db: Pool, job: Row, stop: threading.Event, seconds: float) -> None:
    """Renews the lease while the model is busy. If this process dies, it stops too."""
    while not stop.wait(seconds / 3):
        try:
            with db.connection() as conn:
                if not queue.renew(conn, job, seconds):
                    return
        except Exception:
            log.log.warning("could not renew", exc_info=True)


def work_once(
    db: Pool, brain: Brain, config: Config, lease_seconds: float = queue.LEASE_SECONDS
) -> bool:
    """Do one job. Returns False if there was nothing to do."""
    with db.connection() as conn:
        job = queue.claim(conn, lease_seconds)
    if not job:
        return False
    token = log.context.set({"job": job["id"], "round": job["round_id"], "kind": job["kind"]})
    stop = threading.Event()
    renewing = threading.Thread(target=keep_lease, args=(db, job, stop, lease_seconds), daemon=True)
    renewing.start()
    started = time.monotonic()
    try:
        log.event("job started", attempt=job["attempts"])
        jobs.KINDS[job["kind"]](db, brain, config, job)
        log.event("job done", seconds=round(time.monotonic() - started, 1))
    except queue.LeaseLost:
        log.event("lease lost, nothing saved")
    except Exception:
        log.log.exception("job failed")
        with db.connection() as conn:
            queue.fail(conn, job, traceback.format_exc()[-2000:], time.monotonic() - started)
    finally:
        stop.set()
        renewing.join()
        log.context.reset(token)
    return True


def send_email(config: Config, subject: str, body: str) -> None:
    if not (config.smtp_url and config.alert_email):
        log.log.error("alert (no email set up): %s", subject)
        return
    url = urlparse(config.smtp_url)  # smtps://user:password@host:465
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = message["To"] = config.alert_email
    message.set_content(body)
    with smtplib.SMTP_SSL(url.hostname or "", url.port or 465, timeout=20) as server:
        server.login(unquote(url.username or ""), unquote(url.password or ""))
        server.send_message(message)


def tidy(db: Pool, config: Config) -> None:
    """Runs every few minutes: clean up, reset the demo once a day, raise the alarm."""
    with db.connection() as conn:
        conn.execute("DELETE FROM handouts WHERE expires_at < now()")
        conn.execute("DELETE FROM ip_hits WHERE created_at < now() - interval '24 hours'")

    if config.mode == "demo":
        with db.connection() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(7003)")
            new_day = conn.execute(
                """INSERT INTO notes VALUES ('demo day', current_date::text)
                   ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
                   WHERE notes.value <> EXCLUDED.value RETURNING 1"""
            ).fetchone()
            if new_day:
                game.clear_run(conn)
                game.start_run(conn, "demo")
                log.event("demo reset")

    with db.connection() as conn:
        troubled = conn.execute(
            """SELECT id, round_id, kind, state, error FROM jobs WHERE NOT alerted AND (
                 state = 'dead' OR (state = 'ready' AND created_at < now() - interval '15 minutes'))
               FOR UPDATE SKIP LOCKED"""
        ).fetchall()
        for job in troubled:
            what = "gave up" if job["state"] == "dead" else "has waited over 15 minutes"
            send_email(
                config,
                f"Human Gradient: job {job['id']} {what}",
                f"Round {job['round_id']}, {job['kind']}.\n\n{job['error'] or ''}",
            )
            conn.execute("UPDATE jobs SET alerted = true WHERE id = %s", [job["id"]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    log.set_up()
    config = Config()
    db = connect(config.database_url, size=4)
    migrate(db)
    brain = load_brain(config, db)
    tidied = 0.0
    while True:
        if time.monotonic() - tidied > 60 or not tidied:
            tidied = time.monotonic()
            try:
                tidy(db, config)
            except Exception:
                log.log.exception("tidy failed")
        if not work_once(db, brain, config):
            if args.once:
                break
            time.sleep(1)
    db.close()


if __name__ == "__main__":
    main()
