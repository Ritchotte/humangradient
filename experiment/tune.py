"""Pick the training settings once, on questions that are never used again.

    python -m experiment.tune --brain gemma
    python -m experiment.tune --brain gemma --closest

It asks every version below about 100 new facts and about 250 old ones. The winner learns
at least 80% of the new ones, forgets at most 5% of the old ones, and out of those forgets
the least. Then it's frozen: running this again won't replace it by accident, because
choosing settings after seeing the real results would be cheating.

The best of many versions looks better than it is, because luck helped it win. So the
winner is picked on one half of the old facts and has to be under 5% on the other half
too. If it isn't, nothing gets frozen, and the next best doesn't get a turn.

Nothing passed. --closest freezes the version FAILURE_RULES.md names instead, with a note
that it failed, and every result made with it carries that note. It needs no GPU.

Every try is saved with all its answers, so after a stop the same command carries on.
"""

import argparse
import json
import random
from dataclasses import asdict, replace
from pathlib import Path

from brain.answers import is_right
from brain.interface import Brain, Example, Settings
from brain.training import build_rows, train_once
from experiment import files, more_facts
from experiment.baseline import load_brain
from experiment.checks import DAMAGE_LIMIT
from experiment.files import Fact

LESSONS = 100  # as many as the last round of the rehearsal
MUST_LEARN = 0.8
FULL = [
    (Settings(learning_rate=2e-5, known_per_new=5), LESSONS),
    (Settings(learning_rate=2e-5, known_per_new=10), LESSONS),
    (Settings(learning_rate=1e-4, known_per_new=5), LESSONS),
    (Settings(learning_rate=1e-4, known_per_new=10), LESSONS),
    # As many lessons as the public run. It can't win, it's only there to look at.
    (Settings(learning_rate=1e-4, known_per_new=5), 50),
]
# Those all forgot 12% to 16%, so here's the same with less training. Turning one down
# needs no new training.
TURNED_DOWN = [(replace(s, strength=x), count) for s, count in FULL for x in (0.25, 0.5, 0.75)]
SHORT = [(replace(FULL[i][0], passes=1), LESSONS) for i in (0, 2)]
# Nor did those get there, so these hold the model close to its original answers while it
# learns. docs/experiment.md says why these five.
ONE, THREE = SHORT[1][0], FULL[2][0]
CLOSE = [
    (replace(ONE, stay_close=1, close_on="everything"), LESSONS),
    (replace(THREE, stay_close=1, close_on="everything"), LESSONS),
    (replace(ONE, stay_close=5, close_on="practice"), LESSONS),
    (replace(ONE, stay_close=1, close_on="wide"), LESSONS),
    (replace(ONE, stay_close=5, close_on="wide"), LESSONS),
]
CLOSE_TURNED_DOWN = [(replace(s, strength=x), count) for s, count in CLOSE for x in (0.5, 0.75)]
# The fourth of those nearly passed. This is the last round: more learning than it had, and
# more holding still to make up for it.
WIDE = replace(ONE, close_on="wide")
LAST = [
    (replace(WIDE, learning_rate=2e-4, stay_close=2), LESSONS),
    (replace(WIDE, learning_rate=2e-4, stay_close=5), LESSONS),
    (replace(WIDE, learning_rate=4e-4, stay_close=5), LESSONS),
    (replace(WIDE, passes=2, stay_close=2), LESSONS),
    (replace(WIDE, passes=3, stay_close=5), LESSONS),
]
LAST_TURNED_DOWN = [(replace(s, strength=0.75), count) for s, count in LAST]
EARLIER = FULL + TURNED_DOWN + SHORT + CLOSE + CLOSE_TURNED_DOWN
VERSIONS = EARLIER + LAST + LAST_TURNED_DOWN
# D in docs/experiment.md. FAILURE_RULES.md says why the experiments start with it anyway.
CLOSEST = CLOSE[3]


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
    practice = more_facts.practice(brain.name, sets, facts, settings)
    adapter = train_once(brain, build_rows(lessons, practice, settings), settings, files.ADAPTERS)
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


def halves(sets: dict[str, list[str]]) -> tuple[set[str], set[str]]:
    """The old facts to pick the winner on, and the ones to check it on."""
    line = sorted(sets["forgetting"])
    random.Random(0).shuffle(line)
    return set(line[::2]), set(line[1::2])


def forgotten(tried: dict, facts: dict[str, Fact], half: set[str]) -> float:
    asked = [id for id in tried["after"] if id in half]
    return sum(not is_right(tried["after"][i], facts[i].gold) for i in asked) / len(asked)


def choose(tried: list[dict], facts: dict[str, Fact], half: set[str]) -> dict | None:
    good = [
        t
        for t in tried
        if t["lessons"] == LESSONS
        and t["learned"] >= MUST_LEARN
        and forgotten(t, facts, half) <= DAMAGE_LIMIT
    ]
    return min(good, key=lambda t: (forgotten(t, facts, half), -t["learned"]), default=None)


def freeze(path: Path, chosen: dict, tried: list[dict], **more: str) -> None:
    path.parent.mkdir(exist_ok=True)
    short = [{k: v for k, v in t.items() if k not in ("before", "after")} for t in tried]
    path.write_text(json.dumps({"chosen": chosen, **more, "tried": short}, indent=1) + "\n")
    print(f"Froze {chosen} in {path}")


def freeze_closest(
    path: Path, tried: list[dict], facts: dict[str, Fact], sets: dict[str, list[str]]
) -> None:
    done = [(Settings(**t["settings"]), t["lessons"]) for t in tried]
    if CLOSEST not in done:
        raise SystemExit("The closest version hasn't been tried yet.")
    closest = tried[done.index(CLOSEST)]
    _, check_on = halves(sets)
    asked = sum(id in check_on for id in closest["after"])
    lost = round(forgotten(closest, facts, check_on) * asked)
    note = (
        f"The training settings did not pass tuning. They learned {closest['learned']:.0%} of "
        f"{closest['lessons']} new facts and forgot {closest['lost']} of {closest['old']} old ones. "
        f"On the half that confirms a winner they forgot {lost} of {asked}, and "
        f"{int(DAMAGE_LIMIT * asked)} is the most allowed. The rule was changed after that, on "
        "Dec 28, 2026. See experiment/FAILURE_RULES.md."
    )
    freeze(path, closest["settings"], tried, careful=note)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brain", choices=["fake", "gemma"], default="fake")
    parser.add_argument("--again", action="store_true", help="replace the frozen settings")
    parser.add_argument(
        "--closest", action="store_true", help="freeze version D, though it didn't pass"
    )
    args = parser.parse_args()
    path = files.settings_file(args.brain)
    if path.exists() and not args.again:
        raise SystemExit(f"{path} is frozen. Use --again only if the rehearsal hasn't started.")

    tries = files.tries_file(args.brain)
    if args.closest:
        facts, sets = files.load_all_facts(args.brain), files.load_sets(args.brain)
        freeze_closest(path, files.read_jsonl(tries), facts, sets)
        return
    if args.again:
        tries.unlink(missing_ok=True)
    tried = files.read_jsonl(tries) if tries.exists() else []
    done = [(Settings(**t["settings"]), t["lessons"]) for t in tried]

    brain = load_brain(args.brain)
    facts, sets = files.load_all_facts(args.brain), files.load_sets(args.brain)
    for settings, lesson_count in VERSIONS:
        if (settings, lesson_count) in done:
            continue
        result = try_settings(brain, facts, sets, settings, lesson_count)
        print(
            f"{lesson_count} lessons, learning rate {settings.learning_rate:g}, "
            f"{settings.known_per_new} known per new, {settings.passes} passes, "
            f"strength {settings.strength:g}, "
            f"close {settings.stay_close:g} on {settings.close_on}: "
            f"learned {result['learned']:.1%}, "
            f"forgot {result['lost']} of {result['old']} ({result['forgot']:.1%})",
            flush=True,
        )
        tried.append(result)
        files.write_jsonl(tries, tried)
    pick_on, check_on = halves(sets)
    # The earlier ones had their turn, and none of them passed.
    new = [t for t in tried if (Settings(**t["settings"]), t["lessons"]) not in EARLIER]
    best = choose(new, facts, pick_on)
    if best is None:
        print(
            f"Nothing learned {MUST_LEARN:.0%} and forgot at most {DAMAGE_LIMIT:.0%}, "
            "so I froze nothing."
        )
        return
    picked, checked = forgotten(best, facts, pick_on), forgotten(best, facts, check_on)
    print(f"Picked {best['settings']}")
    print(f"It forgot {picked:.1%} of the half it was picked on and {checked:.1%} of the other")
    if checked > DAMAGE_LIMIT:
        print(f"That's over {DAMAGE_LIMIT:.0%}, so I froze nothing.")
        return
    freeze(path, best["settings"], tried)


if __name__ == "__main__":
    main()
