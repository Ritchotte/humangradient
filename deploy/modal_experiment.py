"""Runs the experiment's steps on a rented GPU.

    modal deploy deploy/modal_experiment.py
    python deploy/start.py first_run

Deploying costs nothing by itself. start.py starts one step, and the step keeps
going when my laptop is closed. If one stops halfway, the same command carries on
where it was.
"""

import subprocess
import sys
from pathlib import Path

import modal

# An L4, a CPU core and 8 GB of memory, December 2026.
DOLLARS_PER_SECOND = 0.000206 + 0.0000131 + 8 * 0.00000222
NEEDS_PRICE = {"first_run", "time_one"}
FOLDER = Path("/root")

app = modal.App("human-gradient-experiment")
data = modal.Volume.from_name("human-gradient-data", create_if_missing=True)
results = modal.Volume.from_name("human-gradient-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(extras=["gemma", "plot"])
    .env({"HF_HOME": "/root/data/huggingface", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("api", "brain", "experiment", "worker", ignore=["**/__pycache__"])
)


@app.function(
    image=image,
    gpu="L4",
    cpu=1,
    memory=8192,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/root/data": data, "/root/results": results},
    timeout=24 * 60 * 60,
    # No automatic second try. A mistake in the code would only cost three times as much.
    retries=0,
    # Modal's advice is no more than five machines writing to one volume.
    max_containers=5,
    scaledown_window=5,
)
def run(step: str, args: list[str], minutes: float, log: str) -> None:
    # A machine that was still warm wouldn't see files saved since it started.
    data.reload()
    results.reload()
    if step in NEEDS_PRICE:
        args = [*args, "--dollars-per-second", str(DOLLARS_PER_SECOND)]
    command = [sys.executable, "-m", f"experiment.{step}", *args]
    path = FOLDER / "results" / "logs" / f"{log}.txt"
    path.parent.mkdir(exist_ok=True)
    try:
        with open(path, "a", encoding="utf-8") as file:
            process = subprocess.Popen(
                ["timeout", f"{minutes}m", *command],
                cwd=FOLDER,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            assert process.stdout
            for line in process.stdout:
                print(line, end="", flush=True)
                file.write(line)
                file.flush()
            code = process.wait()
            ending = f"Stopped after {minutes} minutes." if code == 124 else f"Exit code {code}."
            file.write(f"--- {step} ended. {ending}\n")
    finally:
        data.commit()
        results.commit()
    if code:
        raise RuntimeError(f"{step}: {ending}")
