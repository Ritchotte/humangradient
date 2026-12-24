"""The first run of the real model: a few minutes, to find out if the rest is worth paying for.

    python -m experiment.first_run --brain gemma --dollars-per-second 0.00024

It gets the questions, asks 200 of them, teaches ten it got wrong, and times
everything. At the end it says "go on" or gives its reasons to stop.
"""

import argparse
import json

from brain.answers import is_right
from brain.interface import Brain, Example, Question, Settings
from brain.training import build_rows, train_once
from brain.uncertainty import signal_quality, uncertainty
from experiment import baseline, build_pool, files, time_one

EASY = {
    "What is the capital of France?": "Paris",
    "Who wrote Romeo and Juliet?": "William Shakespeare",
    "What is the largest planet in the solar system?": "Jupiter",
    "Which country has Tokyo as its capital?": "Japan",
    "Who painted the Mona Lisa?": "Leonardo da Vinci",
}
MOST_DOLLARS = 25


def check_prompt(brain) -> list[str]:
    """What the code takes for granted about Gemma's tokens."""
    tokenizer = brain.tokenizer
    tokens = brain._tokens(["Is this the end?"])["input_ids"][0].tolist()
    text = tokenizer.decode(tokens)
    print(f"The prompt it sees: {text!r}")
    stop = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    stops = brain.model.generation_config.eos_token_id
    problems = []
    if tokens.count(tokenizer.bos_token_id) != 1:
        problems.append("the prompt doesn't start with exactly one start token")
    if not text.endswith("the end?<end_of_turn>\n<start_of_turn>model\n"):
        problems.append("the prompt doesn't end the way the code expects")
    if stop not in (stops if isinstance(stops, list) else [stops]):
        problems.append("it doesn't stop at the end of its turn")
    return problems


def check_easy(brain: Brain) -> list[str]:
    said = brain.answer(list(EASY))
    right = 0
    for (question, answer), given in zip(EASY.items(), said, strict=True):
        print(f"{question} {given}")
        right += is_right(given, [answer])
    return [] if right >= 4 else [f"it only got {right} of {len(EASY)} easy questions"]


def check_baseline(
    questions: list[Question], rows: list[dict], gold: dict[str, list[str]], total: int
) -> list[str]:
    text = {q.id: q.text for q in questions}
    right = [is_right(r["best"], gold[r["id"]]) for r in rows]
    print(f"\nGot right: {sum(right)} of {len(rows)}. The first 40, to read:")
    for r, ok in list(zip(rows, right, strict=True))[:40]:
        mark = "right" if ok else "wrong"
        print(f"  [{mark}] {text[r['id']]} {r['best']} (answer: {gold[r['id']][0]})")

    problems = []
    empty = sum(not r["best"] for r in rows)
    if empty > len(rows) * 0.02:
        problems.append(f"{empty} answers were empty")

    # The sets need 280 it gets right, and then 300 more it knows well.
    solid = [
        ok and sum(is_right(s, gold[r["id"]]) for s in r["samples"]) >= 0.9 * len(r["samples"])
        for r, ok in zip(rows, right, strict=True)
    ]
    known = sum(right) * total / len(rows)
    known_well = (known - 280) * sum(solid) / max(1, sum(right))
    print(f"Out of all {total:,} it should get about {known:.0f} right.")
    print(f"After filling the pool, about {known_well:.0f} it knows well are left. I need 300.")
    if known_well < 300:
        problems.append("it knows too little for sets this big, so make them smaller")

    if 0 < sum(right) < len(right):
        quality = signal_quality([uncertainty(r["samples"]) for r in rows], right)
        print(f"Signal quality: {quality:.2f}. On {len(rows)} that can be off by about 0.1.")
        if quality < 0.55:
            problems.append(f"being unsure hardly goes with being wrong ({quality:.2f})")
    return problems


def check_teaching(
    brain: Brain, questions: list[Question], rows: list[dict], gold: dict[str, list[str]]
) -> list[str]:
    """Teach ten it got wrong, then ask in wordings it never trained on."""
    text = {q.id: q.text for q in questions}
    right = [r for r in rows if is_right(r["best"], gold[r["id"]])]
    wrong = [r for r in rows if not is_right(r["best"], gold[r["id"]])][:10]
    if len(right) < 20 or len(wrong) < 10:
        return ["there weren't enough questions to test teaching"]
    lessons = [Example(text[r["id"]], gold[r["id"]][0]) for r in wrong]
    replay = [Example(text[r["id"]], r["best"]) for r in right[:10]]
    others = right[10:]  # known, and not part of this training

    before = brain.answer([r["reworded"] for r in others])
    adapter = train_once(brain, build_rows(lessons, replay, Settings()), Settings(), files.ADAPTERS)
    after = brain.answer([r["reworded"] for r in wrong + others], adapter)
    learned = sum(is_right(a, gold[r["id"]]) for r, a in zip(wrong, after[:10], strict=True))
    had = [is_right(b, gold[r["id"]]) for r, b in zip(others, before, strict=True)]
    kept = [is_right(a, gold[r["id"]]) for r, a in zip(others, after[10:], strict=True)]
    lost = sum(h and not k for h, k in zip(had, kept, strict=True))
    print(f"\nLearned {learned} of 10. Forgot {lost} of {sum(had)} it knew.")

    problems = []
    if learned < 5:
        problems.append(f"it only learned {learned} of 10")
    if brain.answer([r["reworded"] for r in others]) != before:
        problems.append("the original model changed after training")
    return problems


def look_inside(brain: Brain, texts: list[str]) -> None:
    """Only the brain page needs this, so a failure here is no reason to stop."""
    try:
        features = brain.features(texts)
    except Exception as error:
        print(f"\nThe view inside doesn't work yet: {error!r}")
        return
    for layer in sorted({layer for layer, _ in features}):
        print(f"Layer {layer}: {sum(at == layer for at, _ in features)} features were on")


def show_memory() -> None:
    import torch

    if torch.cuda.is_available():
        most, size = torch.cuda.max_memory_reserved(), torch.cuda.mem_get_info()[1]
        print(f"Most GPU memory used: {most / 1e9:.1f} of {size / 1e9:.1f} GB")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--brain", choices=["fake", "gemma"], default="fake")
    parser.add_argument("--dollars-per-second", type=float, default=0)
    parser.add_argument("--limit", type=int, default=200, help="how many questions to ask")
    args = parser.parse_args()

    if not files.MINTAKA.exists():
        build_pool.download()
    if not files.QUESTIONS.exists():
        build_pool.filter_questions()
    everything, gold = files.load_questions(), files.load_gold()
    questions = everything[: args.limit]

    brain = baseline.load_brain(args.brain)
    problems = []
    if args.brain == "gemma":
        problems = check_prompt(brain) + check_easy(brain)
    if not problems:
        path = files.baseline_file(args.brain)
        baseline.run(brain, questions, gold, path)
        rows = files.read_jsonl(path)[: args.limit]
        problems += check_baseline(questions, rows, gold, len(everything))
        problems += check_teaching(brain, questions, rows, gold)
        look_inside(brain, [q.text for q in questions[:32]])

        print()
        seconds = time_one.estimate(brain)
        time_one.show(seconds, args.dollars_per_second)
        if args.brain == "gemma":
            show_memory()
        long_steps = seconds["baseline"] + seconds["tune"] + seconds["rehearsal"]
        if long_steps * args.dollars_per_second > MOST_DOLLARS:
            problems.append(f"the long steps would cost over ${MOST_DOLLARS}")

    print("\nSTOP: " + "; ".join(problems) if problems else "\nGO ON: nothing here says stop.")
    path = files.RESULTS / f"first-run-{args.brain}.json"
    path.write_text(json.dumps({"go_on": not problems, "problems": problems}) + "\n", "utf-8")


if __name__ == "__main__":
    main()
