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
from collections.abc import Iterable, Set

from brain.answers import clean, contains, is_right
from experiment import files
from experiment.baseline import is_real_rewording
from experiment.files import Fact

# Pinned to one commit and checked against a hash, so everyone who runs this
# gets exactly the same questions.
MINTAKA_URL = (
    "https://raw.githubusercontent.com/amazon-science/mintaka/"
    "b6146ffb41562803c45df3c028b4cdad8c09dd4d/data/mintaka_{part}.json"
)
# The questions come from train. The other two are only for more_facts.py.
MINTAKA_SHA256 = {
    "train": "c417cdb0631ae075ff366ec814a7c09bf8542c3aeb0d2a5483e33c7a50f1dff7",
    "dev": "2970c155e656d3d869afa79137c67ba7b6c07ec17c40cdd0ffc4eacf00488148",
    "test": "d2c94a7363d6374c67dacec3bd0ff26ab47c974d9fc5d85de91b555a89163221",
}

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

REPLAY_MOST, REPLAY_LEAST = 1000, 50
FORGETTING = 330
MAX_ANSWER_LENGTH = 60  # the answer box on the site takes 60 characters


def download() -> None:
    files.DATA.mkdir(exist_ok=True)
    for part, expected in MINTAKA_SHA256.items():
        with urllib.request.urlopen(MINTAKA_URL.format(part=part)) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != expected:
            raise SystemExit("The download isn't the file I expected, so I didn't save it.")
        files.mintaka_file(part).write_bytes(content)
        print(f"Saved {files.mintaka_file(part)}")


def gold_answers(row: dict) -> list[str]:
    """What the person typed, plus the Wikidata name for the same thing."""
    typed = row["answer"]["mention"].strip()
    official = row["answer"]["answer"][0]["label"]["en"].strip()
    return list(dict.fromkeys([typed, official]))  # drops a duplicate, keeps order


def why_not(row: dict, types: Set[str] = KEEP_TYPES) -> str | None:
    """The reason to leave a question out, or None to keep it."""
    answer, text = row["answer"], row["question"]
    if row["complexityType"] not in types:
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
    rows = json.loads(files.mintaka_file("train").read_text(encoding="utf-8"))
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


def near_copies(
    questions: dict[str, str], gold: dict[str, list[str]], first: Set[str] = frozenset()
) -> set[str]:
    """Questions to leave out, because another one asks nearly the same with the same answer.

    Training on one copy would teach the other, and that would look like the model
    kept something it had really lost. The ones in first go first, so they're never the
    copy that gets left out.
    """
    words = {id: set(clean(text).split()) for id, text in questions.items()}
    same_gold: dict[str, list[str]] = {}
    out: set[str] = set()
    for id in sorted(questions, key=lambda id: (id not in first, id)):
        answers = {clean(g) for g in gold[id]}
        others = {other for answer in answers for other in same_gold.get(answer, [])}
        if any(len(words[id] & words[o]) >= 0.6 * len(words[id] | words[o]) for o in others):
            out.add(id)
            continue
        for answer in answers:
            same_gold.setdefault(answer, []).append(id)
    return out


def make_sets(
    baseline: list[dict],
    gold: dict[str, list[str]],
    dropped: set[str],
    copies: Set[str] = frozenset(),
    pool_size=500,
    tune_size=240,
    known_size=300,
    starts=10,
    seed=0,
) -> dict:
    """Split the questions into sets.

    known   things it knows well, to check what training breaks
    tune    for picking training settings, half known and half not
    replay  other things it knows, mixed into training to limit forgetting. If
            these came from the known set, I'd be training on my own test.
    pool    what it can ask on the site. I read all of these by hand.
    starts  a pool of its own for every start of the rehearsal
    forgetting  the known half of tune, and more from add_more

    The first three never overlap with anything. The pools are drawn from what's
    left, so two of them share some questions, but most are different. They have
    as many known facts as the whole dataset does.

    Everything that gets scored needs a real rewording. Questions without one can
    still be replayed.

    Each question has a fixed place in line, and the first three sets are dealt
    first. So dropping a bad question from the pool leaves them alone, and I only
    read the one that takes its place.
    """
    rows = sorted((r for r in baseline if r["id"] not in copies), key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    right_ids = {r["id"] for r in rows if is_right(r["best"], gold[r["id"]])}
    known_share = len(right_ids) / max(1, len(rows))
    rows = [r for r in rows if r["id"] not in dropped]
    usable = [r for r in rows if is_real_rewording(r["reworded"])]
    right = [r for r in usable if r["id"] in right_ids]
    wrong = [r for r in usable if r["id"] not in right_ids]

    def take(line: list[dict], count: int, what: str) -> list[str]:
        if len(line) < count:
            raise SystemExit(
                f"Need {count} {what}, but only {len(line)} are left. Try a smaller --size."
            )
        taken = {r["id"] for r in line[:count]}
        right[:] = [r for r in right if r["id"] not in taken]
        wrong[:] = [r for r in wrong if r["id"] not in taken]
        return sorted(taken)

    # One right answer could be luck. "Knows well" means right 9 times out of 10.
    solid = [
        r
        for r in right
        if sum(is_right(s, gold[r["id"]]) for s in r["samples"]) >= 0.9 * len(r["samples"])
    ]
    known = take(solid, known_size, "questions it knows well")
    # These have to be things it knows well too. My first split took whatever came next in
    # line, and those were mostly lucky answers, so nearly any training "forgot" them.
    solid = [r for r in solid if r in right]
    half = tune_size // 2
    forgetting = take(solid, half, "more questions it knows well, for tuning")
    tune = sorted(forgetting + take(wrong, tune_size - half, "questions it got wrong for tuning"))
    replay = [
        r["id"] for r in rows if r["id"] in right_ids and not is_real_rewording(r["reworded"])
    ]
    if len(replay) < REPLAY_LEAST:  # then some of the others have to help out
        replay += take(right, REPLAY_LEAST - len(replay), "questions to mix into training")

    def draw(name: str) -> list[str]:
        known_count = round(pool_size * known_share)
        picked = []
        for line, count in ((right, known_count), (wrong, pool_size - known_count)):
            if len(line) < count:
                raise SystemExit(
                    f"Need {count} questions for a pool, but only {len(line)} are left. "
                    "Try a smaller --size."
                )
            order = sorted(line, key=lambda r: random.Random(f"{seed} {name} {r['id']}").random())
            picked += [r["id"] for r in order[:count]]
        return sorted(picked)

    return {
        "pool": draw("site"),
        "tune": tune,
        "known": known,
        "replay": sorted(replay[:REPLAY_MOST]),
        "forgetting": forgetting,
        "starts": [draw(f"start {i}") for i in range(starts)],
    }


def add_more(
    sets: dict, more: dict[str, Fact], gold: dict[str, list[str]], dropped: set[str], seed=0
) -> None:
    """Deal out what more_facts.py found. The pools, tune and known stay as they are.

    First come the facts for measuring forgetting. Those need a real rewording, which only
    the ones it knows well were given. Everything else is for practice.

    Nothing in practice has the same answer as something that gets measured. "Who wrote the
    Dark Tower series?" and "The Dark Tower is based on books by what author?" are the same
    fact, and near_copies misses that. For the same reason only one new fact for each
    answer is measured.
    """

    def answers(ids: Iterable[str]) -> set[str]:
        return {clean(a) for id in ids for a in (more[id].gold if id in more else gold[id])}

    line = sorted(more.keys() - dropped)
    random.Random(seed).shuffle(line)
    measure, measured = list(sets["forgetting"]), answers(sets["forgetting"])
    for id in line:
        room = len(measure) < FORGETTING and is_real_rewording(more[id].reworded)
        if room and not answers([id]) & measured:
            measure.append(id)
            measured |= answers([id])
    off_limits = measured | answers(sets["known"])
    practice = [id for id in [*sets["replay"], *line] if not answers([id]) & off_limits]
    sets["forgetting"] = sorted(measure)
    sets["replay"] = sorted(practice[:REPLAY_MOST])


def split(brain: str, size: int) -> None:
    if brain == "gemma" and not files.rewordings_file().exists():
        raise SystemExit("Get good rewordings first: python -m experiment.reword")
    baseline = files.load_baseline(brain)
    gold = files.load_gold()
    questions = {q.id: q for q in files.load_questions()}
    if len(baseline) < len(questions):
        print(
            f"Careful: the baseline covers {len(baseline):,} of {len(questions):,} "
            "questions. Finish it before you read the pool by hand."
        )
    with open(files.DROPPED, encoding="utf-8", newline="") as f:
        dropped = {row["id"].strip() for row in csv.DictReader(f)}
    more = files.load_more_facts(brain)
    unknown_ids = dropped - questions.keys() - more.keys()
    if unknown_ids:
        raise SystemExit(f"{files.DROPPED} has ids I don't recognise: {sorted(unknown_ids)}")

    # The check questions have known answers and are never taught.
    dropped |= {q["id"] for q in files.load_checks()}
    # The other experiment has its own questions. See CONFIDENT_MISTAKES.md.
    dropped |= {id for pair in files.load_mistake_pairs(brain) for id in pair.values()}

    said = {r["id"]: r for r in baseline}
    copies = near_copies({id: questions[id].text for id in said}, gold)
    print(f"Left out {len(copies)} near-copies of other questions")
    sets = make_sets(baseline, gold, dropped, copies, pool_size=size)
    add_more(sets, more, gold, dropped)
    files.pool_file(brain).write_text(json.dumps(sets, indent=1), encoding="utf-8")

    # The reading sheet. It doesn't show what the model said, because that could sway
    # which questions I drop. Rows that weren't on the last sheet are marked new.
    review = files.review_file(brain)
    seen = set()
    if review.exists():
        with open(review, encoding="utf-8", newline="") as f:
            seen = {row["id"] for row in csv.DictReader(f)}
    with open(review, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "new", "category", "question", "reworded", "right_answers"])
        for id in sets["pool"]:
            q = questions[id]
            new = "" if id in seen else "new"
            writer.writerow(
                [id, new, q.category, q.text, said[id]["reworded"], " / ".join(gold[id])]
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
    args = parser.parse_args()
    if args.step == "download":
        download()
    elif args.step == "filter":
        filter_questions()
    else:
        split(args.brain, args.size)


if __name__ == "__main__":
    main()
