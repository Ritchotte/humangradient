"""Connecting to Postgres and applying the migrations."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, LiteralString, cast

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

MIGRATIONS = Path(__file__).parent / "migrations"

Row = dict[str, Any]
Connection = psycopg.Connection[Row]
Pool = ConnectionPool[Connection]


def one(conn: Connection, query: LiteralString, values: Sequence[object] = ()) -> Row:
    """For a query that always gives a row back, like a count."""
    row = conn.execute(query, values).fetchone()
    if row is None:
        raise LookupError("expected a row")
    return row


def connect(url: str, size: int = 10) -> Pool:
    # prepare_threshold=None because Supabase's shared connection pooler mixes
    # up prepared statements from different clients.
    return ConnectionPool(
        url,
        connection_class=Connection,
        min_size=1,
        max_size=size,
        timeout=10,
        kwargs={"row_factory": dict_row, "prepare_threshold": None},
        open=True,
    )


def migrate(pool: Pool) -> None:
    with pool.connection() as conn:
        # One at a time, in case two copies of the app start together.
        conn.execute("SELECT pg_advisory_xact_lock(7001)")
        conn.execute("CREATE TABLE IF NOT EXISTS migrations (name text PRIMARY KEY)")
        done = {r["name"] for r in conn.execute("SELECT name FROM migrations")}
        for file in sorted(MIGRATIONS.glob("*.sql")):
            if file.name not in done:
                conn.execute(cast(LiteralString, file.read_text(encoding="utf-8")))
                conn.execute(
                    "INSERT INTO migrations VALUES (%s) ON CONFLICT DO NOTHING", [file.name]
                )


@contextmanager
def as_trainer(pool: Pool) -> Iterator[Connection]:
    """A connection that can't read the right answers.

    SET LOCAL ends with the transaction, so the connection goes back to the
    pool with its normal rights.
    """
    with pool.connection() as conn:
        conn.execute("SET LOCAL ROLE lesson_trainer")
        yield conn
