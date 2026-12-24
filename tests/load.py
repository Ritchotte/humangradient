"""Pretend people, for filling the demo and for the load test.

    python tests/load.py --people 30        fill the demo a bit
    python tests/load.py --make-questions   make 1,200 questions for a load test
    python tests/load.py --people 200 --save results/load.json

Everyone arrives at once and answers five questions as fast as they can, with
no thinking time, so this is much harder than 200 real visitors. Start the API with
TRUST_PROXY=1 for it, so each person counts as being on their own network.
"""

import argparse
import asyncio
import json
import random
import ssl
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

import httpx

FILE = Path("data/load-questions.json")


def make_questions(count=1200) -> None:
    """The demo only has 32 questions to teach, which 200 people finish in a second."""
    made_up = [
        {
            "id": f"load{i}",
            "text": f"Made up question {i}?",
            "reworded_text": f"What about {i}?",
            "category": f"group {i % 8}",
            "set": "pool",
            "answers": [f"answer number {i}"],
        }
        for i in range(count)
    ]
    others = [q for q in DEMO["questions"] if q["set"] != "pool"]
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_text(json.dumps({"questions": made_up + others, "big_questions": []}), "utf-8")
    print(f"Now run: python -m api.seed {FILE}")


DEMO = json.loads((Path(__file__).parents[1] / "api/data/demo.json").read_text("utf-8"))
GOLD = {q["id"]: q["answers"][0] for q in DEMO["questions"]}


TLS = ssl.create_default_context()  # shared, because making one takes a while


async def person(url: str, times: dict, codes: Counter) -> None:
    # One client each. With a single shared client for everyone, the load test
    # itself was the slow part and the server sat mostly idle.
    home = f"10.{random.randrange(256)}.{random.randrange(256)}.{random.randrange(1, 255)}"
    headers = {"x-browser-id": str(uuid4()), "x-forwarded-for": home}
    async with httpx.AsyncClient(base_url=url, headers=headers, timeout=30, verify=TLS) as client:
        await visit(client, times, codes)


async def visit(client: httpx.AsyncClient, times: dict, codes: Counter) -> None:
    async def call(name, method, path, **kwargs):
        started = time.perf_counter()
        try:
            reply = await client.request(method, path, **kwargs)
        except httpx.HTTPError as error:
            codes[f"{name} {type(error).__name__}"] += 1
            return None
        times.setdefault(name, []).append(time.perf_counter() - started)
        codes[f"{name} {reply.status_code}"] += 1
        return reply.json() if reply.status_code == 200 else None

    for _ in range(5):
        await call("results page", "GET", "/snapshot.json")
        reply = await call("next question", "GET", "/next-question")
        if not reply or not reply["question"]:
            return
        id = reply["question"]["id"]
        luck = random.random()  # nine in ten people get it right
        answer = (
            {"text": GOLD.get(id) or f"answer number {id[4:]}"}
            if luck < 0.9
            else {"dont_know": True}
        )
        await call("answer", "POST", "/answers", json={"question_id": id, **answer})


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--people", type=int, default=200)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--make-questions", action="store_true")
    args = parser.parse_args()
    if args.make_questions:
        return make_questions()

    times: dict[str, list[float]] = {}
    codes: Counter = Counter()
    started = time.perf_counter()
    await asyncio.gather(*(person(args.url, times, codes) for _ in range(args.people)))
    took = time.perf_counter() - started

    total = sum(len(t) for t in times.values())
    result = {
        "people": args.people,
        "requests": total,
        "seconds": round(took, 2),
        "requests_per_second": round(total / took),
        "milliseconds": {
            name: {
                "half under": round(1000 * sorted(t)[len(t) // 2]),
                "95% under": round(1000 * sorted(t)[int(len(t) * 0.95)]),
                "slowest": round(1000 * max(t)),
            }
            for name, t in times.items()
        },
        "replies": dict(sorted(codes.items())),
    }
    print(json.dumps(result, indent=1))
    if args.save:
        args.save.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
