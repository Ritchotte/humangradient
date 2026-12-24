"""A small job queue in Postgres.

A worker claims a job for a limited time, called a lease. If the worker dies,
the lease runs out and another worker picks the job up. The work can happen
twice after a crash, but the result only gets saved once, because saving needs
the lease to still be yours.
"""

from uuid import uuid4

from api.db import Connection, Row, one

LEASE_SECONDS = 60
MOST_ATTEMPTS = 3
WAIT_SECONDS = 30  # before the second try, then four times longer


class LeaseLost(Exception):
    """Someone else owns this job now, so nothing I did may be saved."""


def add(conn: Connection, round_id: int, kind: str) -> None:
    conn.execute(
        "INSERT INTO jobs (round_id, kind) VALUES (%s, %s) ON CONFLICT DO NOTHING", [round_id, kind]
    )


def claim(conn: Connection, lease_seconds: float = LEASE_SECONDS) -> Row | None:
    """Take the oldest job that's ready, or one whose worker stopped renewing."""
    # Jobs that crashed their worker on the last try. fail() never got to run.
    for job in conn.execute(
        """UPDATE jobs SET state = 'dead', finished_at = now(), lease_id = NULL,
                  error = coalesce(error, 'The worker stopped without saying why')
           WHERE state = 'running' AND locked_until < now() AND attempts >= %s
           RETURNING round_id""",
        [MOST_ATTEMPTS],
    ).fetchall():
        conn.execute("UPDATE rounds SET status = 'failed' WHERE id = %s", [job["round_id"]])

    # SKIP LOCKED is what stops two workers from taking the same row. The second
    # one steps over the row the first one is holding.
    return conn.execute(
        """
        UPDATE jobs SET state = 'running', attempts = attempts + 1, lease_id = %s,
                        locked_until = now() + make_interval(secs => %s)
        WHERE id = (
            SELECT id FROM jobs
            WHERE (state = 'ready' AND run_at <= now())
               OR (state = 'running' AND locked_until < now())
            ORDER BY run_at, id
            FOR UPDATE SKIP LOCKED LIMIT 1)
        RETURNING *
        """,
        [uuid4(), lease_seconds],
    ).fetchone()


def anything_ready(conn: Connection) -> bool:
    """Is there a job a worker could take right now?"""
    return one(
        conn,
        """SELECT EXISTS (SELECT FROM jobs WHERE (state = 'ready' AND run_at <= now())
             OR (state = 'running' AND locked_until < now())) AS yes""",
    )["yes"]


def renew(conn: Connection, job: Row, lease_seconds: float = LEASE_SECONDS) -> bool:
    return (
        conn.execute(
            """UPDATE jobs SET locked_until = now() + make_interval(secs => %s)
               WHERE id = %s AND lease_id = %s AND state = 'running'""",
            [lease_seconds, job["id"], job["lease_id"]],
        ).rowcount
        == 1
    )


def finish(conn: Connection, job: Row, seconds: float = 0) -> None:
    """Call this in the same transaction that saves the results.

    If the lease is gone it raises, and that rolls the results back too.
    """
    done = conn.execute(
        """UPDATE jobs SET state = 'done', finished_at = now(), lease_id = NULL,
                  seconds = seconds + %s, error = NULL
           WHERE id = %s AND lease_id = %s AND state = 'running'""",
        [seconds, job["id"], job["lease_id"]],
    )
    if done.rowcount != 1:
        raise LeaseLost(f"job {job['id']}")


def fail(conn: Connection, job: Row, error: str, seconds: float = 0) -> str | None:
    """Try again later, or give up after the last attempt. Returns the new state."""
    row = conn.execute(
        """
        UPDATE jobs SET
            state = CASE WHEN attempts >= %s THEN 'dead' ELSE 'ready' END,
            finished_at = CASE WHEN attempts >= %s THEN now() END,
            run_at = now() + make_interval(secs => %s),
            lease_id = NULL, locked_until = NULL, error = %s, seconds = seconds + %s
        WHERE id = %s AND lease_id = %s AND state = 'running'
        RETURNING state, round_id
        """,
        [
            MOST_ATTEMPTS,
            MOST_ATTEMPTS,
            WAIT_SECONDS * 4 ** (job["attempts"] - 1),
            error[:2000],
            seconds,
            job["id"],
            job["lease_id"],
        ],
    ).fetchone()
    if row is None:
        return None
    if row["state"] == "dead":
        conn.execute("UPDATE rounds SET status = 'failed' WHERE id = %s", [row["round_id"]])
    return row["state"]


def retry(conn: Connection, job_id: int) -> bool:
    """My button on the admin page. Only works on a job that gave up."""
    job = conn.execute(
        """UPDATE jobs SET state = 'ready', attempts = 0, run_at = now(), alerted = false,
                  finished_at = NULL
           WHERE id = %s AND state = 'dead' RETURNING round_id, kind""",
        [job_id],
    ).fetchone()
    if not job:
        return False
    status = "training" if job["kind"] == "train" else "choosing"
    conn.execute("UPDATE rounds SET status = %s WHERE id = %s", [status, job["round_id"]])
    return True
