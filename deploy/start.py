"""Start a step on Modal and return right away. Deploy modal_experiment.py first.

    python deploy/start.py first_run
    python deploy/start.py --minutes 60 baseline run
    python deploy/start.py --minutes 600 rehearse --starts 10

Each step stops by itself after --minutes, which caps what a mistake can cost.
To see how it's going:

    modal volume get human-gradient-results logs/first_run.txt -
"""

import argparse

import modal

APP = "human-gradient-experiment"
NO_BRAIN = {("build_pool", "download"), ("build_pool", "filter")}


def jobs(step: str, args: list[str]) -> list[tuple[str, list[str], str]]:
    """Step, arguments and log name. The rehearsal becomes one job for each start."""
    if (step, *args[:1]) not in NO_BRAIN and "--brain" not in args:
        args = [*args, "--brain", "gemma"]
    if step != "rehearse":
        return [(step, args, step)]
    name = "rehearse-wrong" if "--wrong" in args else "rehearse"
    if "--only" in args:
        return [(step, args, f"{name}-{args[args.index('--only') + 1]}")]
    starts, rest = 10, list(args)
    if "--starts" in rest:
        place = rest.index("--starts")
        starts = int(rest[place + 1])
        del rest[place : place + 2]
    return [(step, [*rest, "--only", str(i)], f"{name}-{i}") for i in range(starts)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--minutes", type=float, default=30, help="stop each job after this long")
    parser.add_argument("step")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    given = parser.parse_args()
    run = modal.Function.from_name(APP, "run")
    for step, args, log in jobs(given.step, given.args):
        call = run.spawn(step, args, given.minutes, log)
        print(f"Started {log}, {call.object_id}. Its log is logs/{log}.txt")


if __name__ == "__main__":
    main()
