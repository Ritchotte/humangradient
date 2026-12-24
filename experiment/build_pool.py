"""Build the question pool. Three steps, run one at a time:

python -m experiment.build_pool download    get Mintaka
python -m experiment.build_pool filter      keep questions with one lasting answer
python -m experiment.build_pool split       after the baseline run, make the sets
"""

import argparse
import csv
import hashlib
import json
import random
import re
import urllib.request

from brain.answers import clean, contains, is_right
from experiment import files

# Pinned to one commit and checked against a hash, so everyone who runs this
# gets exactly the same questions.
MINTAKA_URL = (
    "https://raw.githubusercontent.com/amazon-science/mintaka/"
    "b6146ffb41562803c45df3c028b4cdad8c09dd4d/data/mintaka_train.json"
)
MINTAKA_SHA256 = "c417cdb0631ae075ff366ec814a7c09bf8542c3aeb0d2a5483e33c7a50f1dff7"

# Yes/no, comparison and counting questions are left out because they're easy to
# get right by luck. Superlatives (tallest, most wins) are out because records
# change.
KEEP_TYPES = {"generic", "multihop", "intersection", "ordinal"}

# Mintaka is from 2022, so anything about "now" may be wrong by today.
DATED = re.compile(
    r"\b(current|currently|latest|newest|now|today|recent|recently|still|"
    r"this year|as of|so far|the most|holds? the record|all[- ]time)\b",
    re.IGNORECASE,
)

# "Who is the governor of New Jersey?" has no word like "current" in it, but
# the answer still changes. "Who is the 39th president?" doesn't, so a number
# or a word like "former" lets a question through.
JOB_HOLDER = re.compile(
    r"^(who is|who's|what is the name of) the\b.*\b(president|vp|prime minister|"
    r"governor|senator|mayor|leader|ceo|coach|manager|captain|quarterback|owner|"
    r"speaker|chancellor|secretary|pope|king|queen|monarch|host)\b",
    re.IGNORECASE,
)
FIXED_IN_TIME = re.compile(
    r"\d|\b(former|first|second|third|fourth|fifth|only|was|were|ever)\b", re.IGNORECASE
)

REPLAY_MOST, REPLAY_LEAST = 500, 50
MAX_ANSWER_LENGTH = 60  # the answer box on the site takes 60 characters


def download() -> None:
    files.DATA.mkdir(exist_ok=True)
    with urllib.request.urlopen(MINTAKA_URL) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != MINTAKA_SHA256:
        raise SystemExit("The download isn't the file I expected, so I didn't save it.")
    files.MINTAKA.write_bytes(content)
    print(f"Saved {files.MINTAKA}")


def gold_answers(row: dict) -> list[str]:
    """What the person typed, plus the Wikidata name for the same thing."""
    typed = row["answer"]["mention"].strip()
    official = row["answer"]["answer"][0]["label"]["en"].strip()
    return list(dict.fromkeys([typed, official]))  # drops a duplicate, keeps order


def why_not(row: dict) -> str | None:
    """The reason to leave a question out, or None to keep it."""
    answer, text = row["answer"], row["question"]
    if row["complexityType"] not in KEEP_TYPES:
        return "question type"
    if answer["answerType"] != "entity" or len(answer["answer"] or []) != 1:
        return "not one named answer"
    if DATED.search(text):
        return "dated wording"
    if JOB_HOLDER.search(text) and not FIXED_IN_TIME.search(text):
        return "job that changes hands"
    gold = gold_answers(row)
    if any(contains(clean(text), clean(g)) for g in gold):
        return "answer is in the question"
    if len(gold[0]) > MAX_ANSWER_LENGTH:
        return "answer too long"
    return None


def filter_questions() -> None:
    rows = json.loads(files.MINTAKA.read_text(encoding="utf-8"))
    kept: list[dict] = []
    reasons: dict[str, int] = {}
    for row in rows:
        reason = why_not(row)
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
        else:
            kept.append(row)
    # Mintaka is sorted by topic, and its first 200 are nearly all about movies.
    # Mixed, the first few hundred stand for all of them.
    random.Random(0).shuffle(kept)

    files.write_jsonl(
        files.QUESTIONS,
        [{"id": r["id"], "text": r["question"].strip(), "category": r["category"]} for r in kept],
    )
    files.write_jsonl(files.GOLD, [{"id": r["id"], "answers": gold_answers(r)} for r in kept])
    print(f"Kept {len(kept):,} of {len(rows):,}. Left out:")
    for reason, count in sorted(reasons.items(), key=lambda item: -item[1]):
        print(f"  {count:6,}  {reason}")


def make_sets(
    baseline: list[dict],
    gold: dict[str, list[str]],
    dropped: set[str],
    pool_size=500,
    tune_size=200,
    known_size=300,
    known_share=0.4,
    seed=0,
) -> dict[str, list[str]]:
    """Split the questions into four sets that never overlap.

    pool    the only questions it can ask
    tune    for picking training settings
    known   things it knows well, to check what training breaks
    replay  other things it knows, mixed into training to limit forgetting. If
            these came from the known set, I'd be training on my own test.

    Each question has a fixed place in line. So dropping a bad one pulls in the
    next and leaves the rest of the pool alone, and I only read the new ones.
    """
    rows = sorted(baseline, key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    rows = [r for r in rows if r["id"] not in dropped]
    right = [r for r in rows if is_right(r["best"], gold[r["id"]])]
    right_ids = {r["id"] for r in right}
    wrong = [r for r in rows if r["id"] not in right_ids]

    def take(line: list[dict], count: int, what: str) -> list[str]:
        if len(line) < count:
            raise SystemExit(
                f"Need {count} {what}, but only {len(line)} are left. "
                "Try a smaller --size or --known-share."
            )
        taken = [r["id"] for r in line[:count]]
        del line[:count]
        return taken

    def mixed(size: int, name: str) -> list[str]:
        known = round(size * known_share)
        return sorted(
            take(right, known, f"questions it got right for the {name} set")
            + take(wrong, size - known, f"questions it got wrong for the {name} set")
        )

    pool = mixed(pool_size, "pool")
    tune = mixed(tune_size, "tune")
    # One right answer could be luck. "Knows well" means right 9 times out of 10.
    solid = [
        r
        for r in right
        if sum(is_right(s, gold[r["id"]]) for s in r["samples"]) >= 0.9 * len(r["samples"])
    ]
    known = sorted(take(solid, known_size, "questions it knows well"))
    # Whatever it got right that nobody else needs. Past 500 there's no gain.
    replay = [r["id"] for r in right if r["id"] not in known][:REPLAY_MOST]
    if len(replay) < REPLAY_LEAST:
        raise SystemExit(
            f"Need {REPLAY_LEAST} questions to mix into training, but only {len(replay)} are "
            "left. Try a smaller --size or --known-share."
        )
    return {"pool": pool, "tune": tune, "known": known, "replay": sorted(replay)}


def split(brain: str, size: int, known_share: float) -> None:
    baseline = files.read_jsonl(files.baseline_file(brain))
    gold = files.load_gold()
    questions = {q.id: q for q in files.load_questions()}
    if len(baseline) < len(questions):
        print(
            f"Careful: the baseline covers {len(baseline):,} of {len(questions):,} "
            "questions. Finish it before you read the pool by hand."
        )
    with open(files.DROPPED, encoding="utf-8", newline="") as f:
        dropped = {row["id"].strip() for row in csv.DictReader(f)}
    unknown_ids = dropped - questions.keys()
    if unknown_ids:
        raise SystemExit(f"{files.DROPPED} has ids I don't recognise: {sorted(unknown_ids)}")

    # The check questions have known answers and are never taught.
    dropped |= {q["id"] for q in files.load_checks()}

    sets = make_sets(baseline, gold, dropped, pool_size=size, known_share=known_share)
    files.pool_file(brain).write_text(json.dumps(sets, indent=1), encoding="utf-8")

    # The reading sheet. Rows that weren't on the last sheet are marked new.
    review = files.review_file(brain)
    seen = set()
    if review.exists():
        with open(review, encoding="utf-8", newline="") as f:
            seen = {row["id"] for row in csv.DictReader(f)}
    said = {r["id"]: r for r in baseline}
    with open(review, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "new",
                "category",
                "question",
                "reworded",
                "right_answers",
                "model_said",
                "marked",
            ]
        )
        for id in sets["pool"]:
            q = questions[id]
            writer.writerow(
                [
                    id,
                    "" if id in seen else "new",
                    q.category,
                    q.text,
                    said[id]["reworded"],
                    " / ".join(gold[id]),
                    said[id]["best"],
                    "right" if is_right(said[id]["best"], gold[id]) else "wrong",
                ]
            )
    print({name: len(ids) for name, ids in sets.items()})
    print(f"Now read {review}. Put the bad ones in {files.DROPPED} and run this again.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("download")
    steps.add_parser("filter")
    s = steps.add_parser("split")
    s.add_argument("--brain", choices=["fake", "gemma"], default="fake")
    s.add_argument("--size", type=int, default=500, help="questions in the pool")
    s.add_argument("--known-share", type=float, default=0.4)
    args = parser.parse_args()
    if args.step == "download":
        download()
    elif args.step == "filter":
        filter_questions()
    else:
        split(args.brain, args.size, args.known_share)


if __name__ == "__main__":
    main()
