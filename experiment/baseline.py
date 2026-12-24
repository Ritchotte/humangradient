"""Ask the model everything once, then see what it knows and if it knows that.

    python -m experiment.baseline run --brain fake
    python -m experiment.baseline report --brain fake

run is the slow step, so it only saves the raw answers. Everything else is
worked out from that file. If I change a matching rule, I don't pay for the
model again.
"""

import argparse
import json
import re
import time

from brain.answers import clean, contains, is_near_miss, is_right
from brain.interface import Brain, Question
from brain.training import HELD_OUT
from brain.uncertainty import signal_quality, uncertainty
from experiment import files

SIGNAL_LIMIT = 0.6  # from FAILURE_RULES.md
ORDINALS = set("first second third fourth fifth sixth seventh eighth ninth tenth last".split())
SHORT_ORDINALS = dict(
    zip(
        "1st 2nd 3rd 4th 5th 6th 7th 8th 9th 10th".split(),
        "first second third fourth fifth sixth seventh eighth ninth tenth".split(),
        strict=True,
    )
)


def load_brain(name: str) -> Brain:
    if name == "gemma":
        # Imported here so nothing else needs PyTorch installed.
        from brain.gemma import GemmaBrain

        return GemmaBrain()
    from brain.fake import FakeBrain

    # Let the pretend model know every third question.
    gold = files.load_gold()
    questions = files.load_questions()
    return FakeBrain(
        knows={q.text: gold[q.id][0] for q in questions[::3]},
        guesses=[answers[0] for answers in gold.values()],
    )


def same_spelling(text: str) -> str:
    """So "Tupac's" counts as "Tupac", "USA" as "United States" and "4th" as "fourth"."""
    text = re.sub(r"['’]s\b", "", text)
    text = re.sub(r"\b(United States( of America)?|U\.?S\.?A?\b\.?)", "US", text)
    return re.sub(r"\b\d+(st|nd|rd|th)\b", lambda m: SHORT_ORDINALS.get(m[0], m[0]), text)


def order_and_numbers(text: str) -> set[str]:
    return {w for w in text.split() if w in ORDINALS or any(c.isdigit() for c in w)}


def held_out(text: str, reworded: str, gold: list[str]) -> str:
    """The rewording if it's usable, or a plain frame if it isn't.

    Scoring uses a wording that training never saw, or I'd only be testing its
    memory of one sentence.
    """
    text_now = same_spelling(text)
    old, new = clean(text_now), clean(same_spelling(reworded))
    # Names have to survive. The first word is always a capital.
    names = {clean(w) for w in re.findall(r"\b[A-Z][\w'’.-]*", text_now)[1:]} - {""}
    usable = (
        reworded.endswith("?")
        and new != old
        and all(f" {name} " in f" {new} " for name in names)
        # "The second longest river" isn't "the third longest" or "the three longest".
        and order_and_numbers(new) == order_and_numbers(old)
        and not any(contains(clean(reworded), clean(answer)) for answer in gold)
    )
    return reworded if usable else HELD_OUT.format(q=text)


def is_real_rewording(reworded: str) -> bool:
    return not reworded.startswith(HELD_OUT.split("{")[0])


def run(
    brain: Brain, questions: list[Question], gold: dict[str, list[str]], path, batch=32, samples=10
) -> None:
    """Saves after every batch and skips finished questions, so I can stop any time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {row["id"] for row in files.read_jsonl(path)} if path.exists() else set()
    todo = [q for q in questions if q.id not in done]
    if done:
        print(f"{len(done):,} already done")
    start = last_shown = time.monotonic()
    with open(path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), batch):
            group = todo[i : i + batch]
            texts = [q.text for q in group]
            for q, best, tries, reworded in zip(
                group,
                brain.answer(texts),
                brain.sample(texts, samples),
                brain.reword(texts),
                strict=True,
            ):
                row = {
                    "id": q.id,
                    "best": best,
                    "samples": tries,
                    "reworded": held_out(q.text, reworded, gold[q.id]),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            finished = i + len(group)
            now = time.monotonic()
            if now - last_shown > 10 or finished == len(todo):
                last_shown = now
                left = (now - start) / finished * (len(todo) - finished) / 60
                print(f"{finished:,} of {len(todo):,}, about {left:.0f} min left", flush=True)


def report(brain: str) -> None:
    rows = files.read_jsonl(files.baseline_file(brain))
    gold = files.load_gold()
    text = {q.id: q.text for q in files.load_questions()}
    if brain == "fake":
        print("PRETEND MODEL. These numbers only show that the code runs.\n")

    right = {r["id"]: is_right(r["best"], gold[r["id"]]) for r in rows}
    unsure = {r["id"]: uncertainty(r["samples"]) for r in rows}
    near = [r for r in rows if is_near_miss(r["best"], gold[r["id"]])]
    print(
        f"Got right: {sum(right.values()):,} of {len(rows):,} ({sum(right.values()) / len(rows):.0%})"
    )
    print(f"Marked wrong but part of the right answer: {len(near)}. Check a few by hand.")
    for r in near[:3]:
        print(f"  {text[r['id']]}  said: {r['best']}  right: {gold[r['id']][0]}")

    def show_signal(ids: list[str], where: str) -> None:
        quality = signal_quality([unsure[i] for i in ids], [right[i] for i in ids])
        verdict = "passes" if quality >= SIGNAL_LIMIT else "FAILS, stop and fix the signal"
        print(f"Signal quality on {where}: {quality:.2f} ({verdict}, the limit is {SIGNAL_LIMIT})")

    own_words = sum(is_real_rewording(r["reworded"]) for r in rows)
    print(f"Reworded in its own words: {own_words:,} of {len(rows):,}")

    print()
    show_signal(list(right), f"all {len(rows):,} questions")
    if files.pool_file(brain).exists():
        pool = json.loads(files.pool_file(brain).read_text(encoding="utf-8"))["pool"]
        show_signal(pool, f"the pool of {len(pool)}")

    # The blind spot: same wrong answer every time. Uncertainty can't see these.
    sure_and_wrong = [r for r in rows if unsure[r["id"]] == 0 and not right[r["id"]]]
    print(f"\nSure about and got wrong: {len(sure_and_wrong)}")
    for r in sure_and_wrong[:5]:
        print(f"  {text[r['id']]}  said: {r['best']}  right: {gold[r['id']][0]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["run", "report"])
    parser.add_argument("--brain", choices=["fake", "gemma"], default="fake")
    parser.add_argument("--limit", type=int, help="only the first N questions, to time it")
    parser.add_argument("--batch", type=int, default=32, help="lower it if memory runs out")
    args = parser.parse_args()
    if args.step == "report":
        report(args.brain)
    else:
        questions = files.load_questions()[: args.limit]
        path = files.baseline_file(args.brain)
        run(load_brain(args.brain), questions, files.load_gold(), path, args.batch)


if __name__ == "__main__":
    main()
