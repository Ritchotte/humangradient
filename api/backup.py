"""Copy the experiment out of the database, and put it back into an empty one.

    python -m api.backup save backups/monday
    python -m api.backup restore backups/monday

Scrambled addresses and questions people are holding stay out of it on purpose.
The first gets deleted after a day, and the second only matters for ten minutes.
"""

import argparse
from pathlib import Path

from psycopg import sql

from api.config import Config
from api.db import Pool, connect, migrate

# In an order where every row's parent goes in first.
TABLES = (
    "questions gold_answers big_questions rounds assignments answers jobs scores features "
    "big_answers notes"
).split()


def save(db: Pool, folder: Path) -> None:
    folder.mkdir(parents=True)  # never writes over an older backup
    with db.connection() as conn:
        # Every table as it was at the same moment, even if people keep answering.
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        for table in TABLES:
            query = sql.SQL("COPY {} TO STDOUT").format(sql.Identifier(table))
            with conn.cursor().copy(query) as rows, open(folder / table, "wb") as file:
                for row in rows:
                    file.write(row)


def restore(db: Pool, folder: Path) -> None:
    with db.connection() as conn:
        for table in TABLES:
            query = sql.SQL("SELECT 1 FROM {} LIMIT 1").format(sql.Identifier(table))
            if conn.execute(query).fetchone():
                raise SystemExit(f"{table} isn't empty. I only restore into an empty database.")
        for table in TABLES:
            query = sql.SQL("COPY {} FROM STDIN").format(sql.Identifier(table))
            with conn.cursor().copy(query) as rows:
                rows.write((folder / table).read_bytes())
        # New rows have to carry on counting after the old ones.
        for table in ("rounds", "answers", "jobs"):
            conn.execute(
                sql.SQL(
                    "SELECT setval(pg_get_serial_sequence({}, 'id'), coalesce(max(id), 0) + 1, false) FROM {}"
                ).format(sql.Literal(table), sql.Identifier(table))
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", choices=["save", "restore"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    pool = connect(Config().database_url, size=2)
    migrate(pool)
    {"save": save, "restore": restore}[args.what](pool, args.folder)
    pool.close()
