"""Make the database the tests may wipe, if it isn't there yet."""

import os

import psycopg
from psycopg import sql

url, _, name = os.environ["TEST_DATABASE_URL"].rpartition("/")
if not name.endswith("_test"):
    raise SystemExit("TEST_DATABASE_URL must end in _test, because the tests wipe it.")
with psycopg.connect(f"{url}/postgres", autocommit=True) as conn:
    if not conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", [name]).fetchone():
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
