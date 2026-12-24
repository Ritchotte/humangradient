"""Run the experiment's steps on a rented GPU.

    modal run deploy/modal_experiment.py build_pool download
    modal run deploy/modal_experiment.py build_pool filter
    modal run deploy/modal_experiment.py time_one --brain gemma
    modal run --detach deploy/modal_experiment.py baseline run --brain gemma
    modal run --detach deploy/modal_experiment.py rehearse --brain gemma

Everything it makes stays on two volumes. To get the results:

    modal volume get human-gradient-results / results

If something stops halfway, the same command carries on where it was.
"""

import subprocess
import sys

import modal

HOURS = 60 * 60
# An L4, a CPU core and 8 GB of memory, December 2026.
DOLLARS_PER_SECOND = 0.000206 + 0.0000131 + 8 * 0.00000222

app = modal.App("human-gradient-experiment")
data = modal.Volume.from_name("human-gradient-data", create_if_missing=True)
results = modal.Volume.from_name("human-gradient-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(extras=["gemma", "plot"])
    .env({"HF_HOME": "/root/data/huggingface"})
    .add_local_python_source("api", "brain", "experiment", "worker", ignore=["**/__pycache__"])
)


@app.function(
    image=image,
    gpu="L4",
    cpu=1,
    memory=8192,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/root/data": data, "/root/results": results},
    timeout=24 * HOURS,
    retries=2,
    # Modal's advice is no more than five machines writing to one volume.
    max_containers=5,
)
def run(step: str, args: list[str]) -> None:
    try:
        subprocess.run([sys.executable, "-m", f"experiment.{step}", *args], cwd="/root", check=True)
    finally:
        data.commit()
        results.commit()


def jobs(step: str, args: list[str]) -> list[tuple[str, list[str]]]:
    """One job, except for the rehearsal, where each start is its own."""
    if step != "rehearse" or "--only" in args:
        return [(step, args)]
    starts, rest = 10, list(args)
    if "--starts" in rest:
        place = rest.index("--starts")
        starts = int(rest[place + 1])
        del rest[place : place + 2]
    return [(step, [*rest, "--only", str(start)]) for start in range(starts)]


@app.local_entrypoint()
def main(*arguments: str) -> None:
    step, *args = arguments
    if step == "time_one" and "--dollars-per-second" not in args:
        args += ["--dollars-per-second", str(DOLLARS_PER_SECOND)]
    list(run.starmap(jobs(step, args)))
