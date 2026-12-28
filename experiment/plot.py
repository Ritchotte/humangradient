"""Draw the rehearsal chart for the README. Needs matplotlib.

python -m experiment.plot --brain gemma
"""

import argparse
from pathlib import Path

from experiment import files
from experiment.checks import average_and_range

LOOK = {
    "unknown": ("Random gaps", "#8a8791"),  # first, so it's drawn behind the other two
    "random": ("Random picks", "#f0603f"),
    "own": ("Its own picks", "#8f6bff"),
}
INK, SOFT = "#150b2e", "#6d6780"


def lines(rows: list[dict]) -> dict[str, list[tuple[int, float, float, float]]]:
    """arm -> (questions asked, average net gain, low, high)."""
    result = {}
    for arm in LOOK:
        nets: dict[int, list[float]] = {}
        for r in rows:
            if r["arm"] == arm:
                nets.setdefault(r["asked"], []).append(r["gained"] - r["lost"])
        if nets:
            result[arm] = [(0, 0.0, 0.0, 0.0)] + [
                (asked, *average_and_range(values)) for asked, values in sorted(nets.items())
            ]
    return result


def draw(rows: list[dict], brain: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(9, 5), dpi=160)
    ends: list[list] = []
    for arm, points in lines(rows).items():
        name, color = LOOK[arm]
        asked, middle, low, high = zip(*points, strict=True)
        axes.fill_between(asked, low, high, color=color, alpha=0.14, linewidth=0)
        axes.plot(asked, middle, color=color, linewidth=2, marker="o", markersize=5)
        ends.append([middle[-1], name, asked[-1]])

    # Names go at the line ends, pushed apart if two lines finish close together.
    bottom, top = axes.get_ylim()
    ends.sort()
    for lower, upper in zip(ends, ends[1:], strict=False):
        upper[0] = max(upper[0], lower[0] + (top - bottom) * 0.05)
    for y, name, x in ends:
        axes.annotate(
            name, (x, y), (10, 0), textcoords="offset points", va="center", color=INK, fontsize=11
        )

    starts = len({r["start"] for r in rows})
    title = "Net facts gained, by how the questions were picked"
    if brain == "fake":
        title = "PRETEND MODEL. " + title
    axes.set_title(title, loc="left", color=INK, fontsize=13, pad=14)
    below = f"Questions asked. Bands are 95% ranges over {starts} starts."
    if files.tuning_note(brain):
        below += "\nThe training settings didn't pass tuning. See FAILURE_RULES.md."
    axes.set_xlabel(below, color=SOFT)
    axes.grid(axis="y", color="#e6e3ee", linewidth=0.8)
    axes.axhline(0, color=SOFT, linewidth=0.8)
    axes.tick_params(colors=SOFT, length=0)
    for side in axes.spines.values():
        side.set_visible(False)
    figure.subplots_adjust(left=0.07, right=0.84, top=0.88, bottom=0.15)
    figure.savefig(path, facecolor="white")
    print(f"Drew {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brain", choices=["fake", "gemma"], default="fake")
    args = parser.parse_args()
    rows = files.load_rehearsal(args.brain)
    draw(rows, args.brain, files.RESULTS / f"rehearsal-{args.brain}.png")


if __name__ == "__main__":
    main()
