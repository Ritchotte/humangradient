"""Hold the results against FAILURE_RULES.md and write down what they say.

    python -m experiment.checks --brain gemma

The public run only opens if this file says it may.
"""

import argparse
import json
from collections.abc import Callable
from math import sqrt
from statistics import mean, stdev

from brain.answers import is_right
from brain.uncertainty import signal_quality, uncertainty
from experiment import files
from experiment.files import Fact

SIGNAL_LIMIT = 0.6
DAMAGE_LIMIT = 0.05

# How many more facts in 100 its own picks have to teach before I call it a win.
# Not decided yet, so the real rehearsal won't start. My proposal is 5.
SMALLEST_WIN: float | None = None

# How many standard errors make a 95% range, by number of starts minus one.
# From the standard t table. Small samples need a wider range than the usual 1.96.
T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228]
T95 += [2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093]


def average_and_range(values: list[float]) -> tuple[float, float, float]:
    """The average, and the low and high end of its 95% range."""
    middle = mean(values)
    if len(values) < 2:
        raise SystemExit("Need at least two starts to know how much luck is involved.")
    spread = T95[min(len(values) - 2, len(T95) - 1)] * stdev(values) / sqrt(len(values))
    return middle, middle - spread, middle + spread


def check_signal(facts: dict[str, Fact], pool: list[str]) -> dict:
    quality = signal_quality(
        [uncertainty(facts[i].samples) for i in pool],
        [is_right(facts[i].best, facts[i].gold) for i in pool],
    )
    return {"quality": round(quality, 3), "limit": SIGNAL_LIMIT, "passes": quality >= SIGNAL_LIMIT}


def last_rounds(rows: list[dict]) -> dict[str, dict[int, dict]]:
    """arm -> start -> its row with the most questions, as long as all arms got that far."""
    most = max(r["asked"] for r in rows)
    arms: dict[str, dict[int, dict]] = {}
    for r in rows:
        if r["asked"] == most:
            arms.setdefault(r["arm"], {})[r["start"]] = r
    return arms


def check_damage(own: list[dict]) -> dict:
    gained, lost = mean(r["gained"] for r in own), mean(r["lost"] for r in own)
    forgot = mean(r["known_lost"] / r["known_total"] for r in own)
    return {
        "gained": round(gained, 1),
        "lost": round(lost, 1),
        "known_lost_share": round(forgot, 3),
        "limit": DAMAGE_LIMIT,
        "passes": lost <= gained and forgot <= DAMAGE_LIMIT,
    }


def per_hundred(row: dict, top: str, bottom: str) -> float:
    return 100 * row[top] / max(1, row[bottom])


def verdict(middle: float, low: float, high: float, smallest: float, more: str, less: str) -> str:
    """Four ways it can end. "No difference" and "can't tell" are not the same thing."""
    if low > 0 and middle >= smallest:
        return more
    if high < 0 and middle <= -smallest:
        return less
    if -smallest < low and high < smallest:
        return "no difference that matters"
    return "can't tell"


def compare(arms: dict[str, dict[int, dict]], other: str, measure: Callable[[dict], float]) -> dict:
    """Own against another arm, start by start."""
    starts = sorted(arms["own"].keys() & arms[other].keys())
    own = [measure(arms["own"][s]) for s in starts]
    rival = [measure(arms[other][s]) for s in starts]
    middle, low, high = average_and_range([a - b for a, b in zip(own, rival, strict=True)])
    return {
        "starts": len(starts),
        "own": round(mean(own), 1),
        other: round(mean(rival), 1),
        "difference": round(middle, 1),
        "low": round(low, 1),
        "high": round(high, 1),
    }


def check_benefit(arms: dict[str, dict[int, dict]], smallest: float) -> dict:
    # The main result: with only gaps on both sides, does its choice teach better?
    learned = compare(arms, "unknown", lambda r: per_hundred(r, "gaps_learned", "gaps"))
    learned["verdict"] = verdict(
        learned["difference"],
        learned["low"],
        learned["high"],
        smallest,
        "its own picks taught it more",
        "its own picks taught it less",
    )
    return {
        "smallest_win": smallest,
        "learned_per_100_gaps": learned,
        "gaps_per_100_asked": compare(arms, "random", lambda r: per_hundred(r, "gaps", "asked")),
        # Everything it knew before and doesn't now, taught or not.
        "facts_lost": {
            arm: round(mean(r["lost"] + r["known_lost"] for r in rows.values()), 1)
            for arm, rows in arms.items()
        },
        "net_against_random": compare(arms, "random", lambda r: r["gained"] - r["lost"]),
        "net_against_unknown": compare(arms, "unknown", lambda r: r["gained"] - r["lost"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brain", choices=["fake", "gemma"], default="fake")
    args = parser.parse_args()

    if args.brain == "gemma" and SMALLEST_WIN is None:
        raise SystemExit("Decide the smallest win that matters first.")
    signal = check_signal(files.load_facts(args.brain), files.load_sets(args.brain)["pool"])
    arms = last_rounds(files.load_rehearsal(args.brain))
    damage = check_damage(list(arms["own"].values()))
    result = {
        "brain": args.brain,
        "asked": next(iter(arms["own"].values()))["asked"],
        "signal": signal,
        "damage": damage,
        "benefit": check_benefit(arms, SMALLEST_WIN or 5),
        # Losing to random doesn't close the run. Publishing that is the point.
        "may_open": signal["passes"] and damage["passes"],
    }
    path = files.checks_file(args.brain)
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
