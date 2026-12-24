"""Put questions in the database.

python -m api.seed                          the small demo set
python -m api.seed data/site-gemma.json     the real pool, made by experiment.export
"""

import argparse
import json
from pathlib import Path

from psycopg.types.json import Jsonb

from api.config import Config
from api.db import Pool, connect, migrate
from api.game import clear_run

DEMO = Path(__file__).parent / "data" / "demo.json"


def seed(db: Pool, path: Path = DEMO) -> int:
    data = json.loads(path.read_text(encoding="utf-8"))
    with db.connection() as conn:
        clear_run(conn)  # refuses if a public run has started
        conn.execute("TRUNCATE questions, big_questions, notes CASCADE")
        for q in data["questions"]:
            conn.execute(
                "INSERT INTO questions VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    q["id"],
                    q["text"],
                    q["reworded_text"],
                    q["category"],
                    q["set"],
                    # Facts mixed into training use this, not the right answer.
                    q.get("model_answer", q["answers"][0] if q["set"] == "replay" else None),
                    q.get("start_uncertainty"),
                    Jsonb(q["tries"]) if "tries" in q else None,
                ],
            )
            conn.execute("INSERT INTO gold_answers VALUES (%s, %s)", [q["id"], q["answers"]])
        for q in data["big_questions"]:
            conn.execute(
                "INSERT INTO big_questions VALUES (%s, %s, %s, %s)",
                [q["id"], q["text"], q["choices"], q["model_split"]],
            )
    return len(data["questions"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path, default=DEMO)
    file = parser.parse_args().file
    pool = connect(Config().database_url, size=2)
    migrate(pool)
    print(f"Added {seed(pool, file)} questions from {file}")
    pool.close()
