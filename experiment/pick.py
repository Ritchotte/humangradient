"""Show one round of picks next to a random round.

python -m experiment.pick --brain fake
"""

import argparse
import json

from brain.uncertainty import pick_random
from experiment import files
from experiment.baseline import load_brain


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brain", choices=["fake", "gemma"], default="fake")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    ids = set(json.loads(files.pool_file(args.brain).read_text(encoding="utf-8"))["pool"])
    pool = [q for q in files.load_questions() if q.id in ids]
    text = {q.id: f"[{q.category}] {q.text}" for q in pool}
    print("Its own picks:")
    for id in load_brain(args.brain).choose(pool, args.k, seed=args.seed):
        print("  " + text[id])
    print("Random picks:")
    for id in pick_random(pool, args.k, seed=args.seed):
        print("  " + text[id])


if __name__ == "__main__":
    main()
