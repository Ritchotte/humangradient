"""Everything that runs on Modal: the API, the worker and the regular chores.

    modal deploy deploy/modal_app.py                            the demo, no GPU
    MODE=public BRAIN=gemma modal deploy deploy/modal_app.py    the real thing

docs/running.md says which secrets it needs.
"""

import os
import shutil
import time

import modal

# Chosen when I deploy and then baked into the image, because Modal has to know
# about the GPU before the code runs.
MODE = os.environ.get("MODE", "demo")
BRAIN = os.environ.get("BRAIN", "fake")
IS_REAL = BRAIN == "gemma"
GPU_PRICE = 0.000206  # dollars a second for an L4, December 2026

app = modal.App("human-gradient")
volume = modal.Volume.from_name("human-gradient", create_if_missing=True)
secrets = [modal.Secret.from_name("human-gradient")]
if IS_REAL:
    secrets.append(modal.Secret.from_name("huggingface"))


def make_image(extras: list[str]) -> modal.Image:
    return (
        modal.Image.debian_slim(python_version="3.12")
        .uv_sync(extras=extras)
        .env(
            {
                "MODE": MODE,
                "BRAIN": BRAIN,
                "ONLINE": "1",
                "ADAPTERS": "/data/adapters",
                "HF_HOME": "/data/huggingface",
                "GPU_DOLLARS_PER_SECOND": str(GPU_PRICE if IS_REAL else 0),
                # Supabase's free plan has few connections, and up to three
                # copies of the API can run at once.
                "POOL_CONNECTIONS": "5",
            }
        )
        # By default this skips everything but Python, and the migrations, demo
        # questions and blocked words aren't Python.
        .add_local_python_source("api", "brain", "worker", ignore=["**/__pycache__"])
        .add_local_dir("results", "/root/results")
    )


site_image = make_image([])
worker_image = make_image(["gemma"]) if IS_REAL else site_image


@app.function(image=site_image, secrets=secrets, max_containers=3, scaledown_window=300)
@modal.concurrent(max_inputs=60)
@modal.asgi_app()
def api():
    from api.config import Config
    from api.main import create_app

    # If this call gets lost, chores() finds the waiting job within five minutes.
    return create_app(Config(), wake=work.spawn)


@app.function(
    image=worker_image,
    secrets=secrets,
    gpu="L4" if IS_REAL else None,
    volumes={"/data": volume},
    # One at a time keeps the bill predictable. The queue is safe with more.
    max_containers=1,
    timeout=60 * 60,
)
def work() -> int:
    """Do every job that's ready, then stop, so I only pay while there's work."""
    from api import log
    from api.brains import load_brain
    from api.config import Config
    from api.db import connect
    from worker.run import work_once

    log.set_up()
    # commit() makes a finished add-on safe before the database says it exists.
    config = Config(saved=volume.commit)
    db = connect(config.database_url, size=3)
    done = 0
    try:
        brain = load_brain(config, db)
        while work_once(db, brain, config):
            done += 1
    finally:
        db.close()
    return done


@app.function(
    image=site_image,
    secrets=secrets,
    schedule=modal.Period(minutes=5),
    timeout=120,
    scaledown_window=2,
)
def chores() -> bool:
    """Clean up, send alerts, and wake the worker if a job is waiting."""
    from api import log
    from api.config import Config
    from api.db import connect
    from worker.queue import anything_ready
    from worker.run import tidy

    log.set_up()
    config = Config()
    db = connect(config.database_url, size=2)
    try:
        try:
            tidy(db, config)
        except Exception:
            # Broken email shouldn't stop the worker from being woken.
            log.log.exception("tidy failed")
        with db.connection() as conn:
            waiting = anything_ready(conn)
    finally:
        db.close()
    if waiting:
        work.spawn()
    return waiting


@app.function(
    image=site_image,
    secrets=secrets,
    volumes={"/data": volume},
    schedule=modal.Cron("0 9 * * *"),
    timeout=600,
)
def daily_backup() -> None:
    from pathlib import Path

    from api.backup import save
    from api.config import Config
    from api.db import connect

    config = Config()
    if config.mode != "public":
        return  # the demo gets deleted every day anyway
    db = connect(config.database_url, size=1)
    try:
        backups = Path("/data/backups")
        save(db, backups / time.strftime("%Y-%m-%d"))
        for old in sorted(backups.iterdir())[:-30]:  # the names sort by date
            shutil.rmtree(old)
    finally:
        db.close()
    volume.commit()
