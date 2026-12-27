"""Pick the training settings once, on questions that are never used again.

    python -m experiment.tune --brain gemma

Tries six combinations. The winner learns at least 80% of new facts and forgets
the least. Then it's frozen: running this again won't replace it by accident,
because choosing settings after seeing the real results would be cheating.

Every try is saved with all its answers, so after a stop the same command carries on.

    python -m experiment.tune --brain gemma --recheck

My first run measured forgetting on the wrong facts: 113 of the 120 were lucky answers and
not things it knew well. This asks the same six add-ons about facts it does know well. It
trains nothing.
"""

import argparse
import json
from dataclasses import asdict, replace

from brain.answers import is_right
from brain.interface import Brain, Example, Settings
from brain.training import build_rows, run_key, train_once
from experiment import files
from experiment.baseline import load_brain
from experiment.files import Fact

# Stronger training than this forgot 9% to 16% in try_training, and five known facts
# per new one beat one in all six pairs.
LEARNING_RATES = (2e-5, 5e-5, 1e-4)
KNOWN_PER_NEW = (5, 10)
LESSONS = 100  # as many as the last round of the rehearsal
MUST_LEARN = 0.8


def try_settings(
    brain: Brain, facts: dict[str, Fact], sets: dict[str, list[str]], settings: Settings
) -> dict:
    tune = [facts[i] for i in sets["tune"]]
    before = brain.answer([f.reworded for f in tune])
    right = [is_right(b, f.gold) for f, b in zip(tune, before, strict=True)]
    new = [f for f, r in zip(tune, right, strict=True) if not r][:LESSONS]
    old = [f for f, r in zip(tune, right, strict=True) if r]

    lessons = [Example(f.text, f.gold[0]) for f in new]
    replay = [Example(facts[i].text, facts[i].best) for i in sets["replay"]]
    adapter = train_once(brain, build_rows(lessons, replay, settings), settings, files.ADAPTERS)
    after = brain.answer([f.reworded for f in new + old], adapter)
    still = [is_right(a, f.gold) for f, a in zip(new + old, after, strict=True)]
    return {
        "settings": asdict(settings),
        "learned": round(sum(still[: len(new)]) / len(new), 3),
        "forgot": round(1 - sum(still[len(new) :]) / len(old), 3),
        "before": dict(zip(sets["tune"], before, strict=True)),
        "after": dict(zip([f.id for f in new + old], after, strict=True)),
    }


def recheck(
    brain: Brain, facts: dict[str, Fact], sets: dict[str, list[str]], tried: list[dict]
) -> list[dict]:
    """Forgetting again, on the known half of the tuning set as it is now."""
    replay = [Example(facts[i].text, facts[i].best) for i in sets["replay"]]
    known = [facts[i] for i in sets["tune"] if is_right(facts[i].best, facts[i].gold)]
    before = brain.answer([f.reworded for f in known])
    old = [f for f, b in zip(known, before, strict=True) if is_right(b, f.gold)]
    checked = []
    for one in tried:
        settings = Settings(**one["settings"])
        taught = [i for i in one["after"] if not is_right(one["before"][i], facts[i].gold)]
        lessons = [Example(facts[i].text, facts[i].gold[0]) for i in taught]
        adapter = files.ADAPTERS / run_key(build_rows(lessons, replay, settings), brain, settings)
        if not adapter.exists():
            raise SystemExit(f"The add-on for {settings} isn't there any more.")
        left = [f for f in old if f.id not in taught]
        after = brain.answer([f.reworded for f in left], adapter)
        lost = sum(not is_right(a, f.gold) for f, a in zip(left, after, strict=True))
        again = dict(zip([f.id for f in left], after, strict=True))
        checked.append(one | {"forgot": round(lost / len(left), 3), "asked_again": again})
    return checked


def choose(tried: list[dict]) -> dict | None:
    good = [t for t in tried if t["learned"] >= MUST_LEARN]
    return min(good, key=lambda t: (t["forgot"], -t["learned"]), default=None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brain", choices=["fake", "gemma"], default="fake")
    parser.add_argument("--recheck", action="store_true", help="measure forgetting again")
    parser.add_argument("--again", action="store_true", help="replace the frozen settings")
    args = parser.parse_args()
    path = files.settings_file(args.brain)
    if path.exists() and not (args.again or args.recheck):
        raise SystemExit(f"{path} is frozen. Use --again only if the rehearsal hasn't started.")

    tries = files.tries_file(args.brain)
    if args.again:
        tries.unlink(missing_ok=True)
    tried = files.read_jsonl(tries) if tries.exists() else []
    done = [t["settings"] for t in tried]

    brain = load_brain(args.brain)
    facts, sets = files.load_facts(args.brain), files.load_sets(args.brain)
    if args.recheck:
        tried = recheck(brain, facts, sets, tried)
        files.write_jsonl(tries.with_name(f"tune-{args.brain}-rechecked.jsonl"), tried)
        for t in tried:
            print(f"{t['settings']}: learned {t['learned']:.1%}, forgot {t['forgot']:.1%}")
    else:
        for rate in LEARNING_RATES:
            for known in KNOWN_PER_NEW:
                settings = replace(Settings(), learning_rate=rate, known_per_new=known)
                if asdict(settings) in done:
                    continue
                result = try_settings(brain, facts, sets, settings)
                print(
                    f"learning rate {rate:g}, {known} known per new: "
                    f"learned {result['learned']:.1%}, forgot {result['forgot']:.1%}",
                    flush=True,
                )
                tried.append(result)
                files.write_jsonl(tries, tried)
    best = choose(tried)
    if best is None:
        raise SystemExit(f"Nothing learned {MUST_LEARN:.0%} of the facts, so I froze nothing.")
    path.parent.mkdir(exist_ok=True)
    short = [{k: t[k] for k in ("settings", "learned", "forgot")} for t in tried]
    path.write_text(json.dumps({"chosen": best["settings"], "tried": short}, indent=1) + "\n")
    print(f"Froze {best['settings']} in {path}")


if __name__ == "__main__":
    main()
