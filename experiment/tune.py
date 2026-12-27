"""Pick the training settings once, on questions that are never used again.

    python -m experiment.tune --brain gemma

Tries four combinations with 100 lessons each. The winner learns at least 80% of the new
facts, forgets at most 5% of the old ones, and out of those forgets the least. Then it's
frozen: running this again won't replace it by accident, because choosing settings after
seeing the real results would be cheating. If none is good enough, nothing gets frozen.

A fifth try teaches only 50, as many as the public run. It can't win. It's there to see
if fewer lessons at once is the way out.

Every try is saved with all its answers, so after a stop the same command carries on.
"""

import argparse
import json
from dataclasses import asdict, replace

from brain.answers import is_right
from brain.interface import Brain, Example, Settings
from brain.training import build_rows, train_once
from experiment import files
from experiment.baseline import load_brain
from experiment.checks import DAMAGE_LIMIT
from experiment.files import Fact

LESSONS = 100  # as many as the last round of the rehearsal
MUST_LEARN = 0.8
# Learning rate, known facts per new one, lessons. The first tuning also tried 5e-5, and
# it came out the same as the other two.
TRIES = [
    (2e-5, 5, LESSONS),
    (2e-5, 10, LESSONS),
    (1e-4, 5, LESSONS),
    (1e-4, 10, LESSONS),
    (1e-4, 5, 50),
]


def try_settings(
    brain: Brain,
    facts: dict[str, Fact],
    sets: dict[str, list[str]],
    settings: Settings,
    lesson_count: int,
) -> dict:
    # Without the known half, which is also in forgetting.
    unknown = [facts[i] for i in sets["tune"] if i not in sets["forgetting"]]
    known = [facts[i] for i in sets["forgetting"]]
    before = brain.answer([f.reworded for f in unknown + known])
    right = {f.id: is_right(b, f.gold) for f, b in zip(unknown + known, before, strict=True)}
    new = [f for f in unknown if not right[f.id]][:lesson_count]
    old = [f for f in known if right[f.id]]
    if len(new) < lesson_count:
        raise SystemExit(f"Only {len(new)} facts to teach, not {lesson_count}.")

    lessons = [Example(f.text, f.gold[0]) for f in new]
    replay = [Example(facts[i].text, facts[i].best) for i in sets["replay"]]
    adapter = train_once(brain, build_rows(lessons, replay, settings), settings, files.ADAPTERS)
    after = brain.answer([f.reworded for f in new + old], adapter)
    still = [is_right(a, f.gold) for f, a in zip(new + old, after, strict=True)]
    learned, lost = sum(still[: len(new)]), len(old) - sum(still[len(new) :])
    return {
        "settings": asdict(settings),
        "lessons": len(new),
        "learned": round(learned / len(new), 3),
        "forgot": round(lost / len(old), 3),
        "lost": lost,
        "old": len(old),
        "before": dict(zip([f.id for f in unknown + known], before, strict=True)),
        "after": dict(zip([f.id for f in new + old], after, strict=True)),
    }


def choose(tried: list[dict]) -> dict | None:
    good = [
        t
        for t in tried
        if t["lessons"] == LESSONS
        and t["learned"] >= MUST_LEARN
        and t["lost"] <= DAMAGE_LIMIT * t["old"]
    ]
    return min(good, key=lambda t: (t["lost"], -t["learned"]), default=None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brain", choices=["fake", "gemma"], default="fake")
    parser.add_argument("--again", action="store_true", help="replace the frozen settings")
    args = parser.parse_args()
    path = files.settings_file(args.brain)
    if path.exists() and not args.again:
        raise SystemExit(f"{path} is frozen. Use --again only if the rehearsal hasn't started.")

    tries = files.tries_file(args.brain)
    if args.again:
        tries.unlink(missing_ok=True)
    tried = files.read_jsonl(tries) if tries.exists() else []
    done = [(t["settings"], t["lessons"]) for t in tried]

    brain = load_brain(args.brain)
    facts, sets = files.load_all_facts(args.brain), files.load_sets(args.brain)
    for rate, known, lesson_count in TRIES:
        settings = replace(Settings(), learning_rate=rate, known_per_new=known)
        if (asdict(settings), lesson_count) in done:
            continue
        result = try_settings(brain, facts, sets, settings, lesson_count)
        print(
            f"{lesson_count} lessons, learning rate {rate:g}, {known} known per new: "
            f"learned {result['learned']:.1%}, "
            f"forgot {result['lost']} of {result['old']} ({result['forgot']:.1%})",
            flush=True,
        )
        tried.append(result)
        files.write_jsonl(tries, tried)
    best = choose(tried)
    if best is None:
        print(
            f"Nothing learned {MUST_LEARN:.0%} and forgot at most {DAMAGE_LIMIT:.0%}, "
            "so I froze nothing."
        )
        return
    path.parent.mkdir(exist_ok=True)
    short = [{k: v for k, v in t.items() if k not in ("before", "after")} for t in tried]
    path.write_text(json.dumps({"chosen": best["settings"], "tried": short}, indent=1) + "\n")
    print(f"Froze {best['settings']} in {path}")


if __name__ == "__main__":
    main()
