"""Better rewordings to score with, written by a bigger model.

    python -m experiment.reword
    python -m experiment.reword --read     prints the 100 that get read afterwards

Gemma 3 1B wrote the first ones, along with its baseline answers. In a check of 60, at
least ten had changed the question. "What is the second longest river in the world?" had
become a list of the top three. It can't be marked on a question I never meant to ask.

Qwen3 8B writes new ones and then checks its own work. Whatever fails keeps the plain
frame, and build_pool never scores those.
"""

import argparse
import json
import random
import time

from brain.training import HELD_OUT
from experiment import files
from experiment.baseline import held_out, is_real_rewording

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
BATCH = 64
TO_READ, SEED = 100, 0

WRITE = """Rewrite this trivia question so it asks for exactly the same thing in different words. \
Copy every name, date and number exactly, and any word that says where something comes in a list. \
Leave no detail out and add none. Fix the grammar if it's wrong. Don't answer it. \
Reply with only the new question.

{question}"""

CHECK = """Question A: {question}
Question B: {reworded}

Would these two questions always have exactly the same answer? Reply with only yes or no."""


class Writer:
    def __init__(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL, padding_side="left", revision=REVISION
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL,
            dtype=torch.bfloat16,
            revision=REVISION,
            use_kernels=False,
            # Straight onto the GPU. It's 16 GB, twice what the machine's own memory holds.
            device_map="cuda" if torch.cuda.is_available() else "cpu",
        ).eval()

    def ask(self, prompts: list[str], length: int) -> list[str]:
        inputs = self.tokenizer.apply_chat_template(
            [[{"role": "user", "content": prompt}] for prompt in prompts],
            add_generation_prompt=True,
            enable_thinking=False,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=length, do_sample=False)
        new = output[:, inputs["input_ids"].shape[1] :]
        return [t.strip() for t in self.tokenizer.batch_decode(new, skip_special_tokens=True)]


def reword(ask, texts: list[str], gold: list[list[str]]) -> list[dict]:
    """A checked rewording for each question, or the plain frame. Keeps what it wrote too."""
    written = ask([WRITE.format(question=t) for t in texts], 80)
    kept = [held_out(t, w, g) for t, w, g in zip(texts, written, gold, strict=True)]
    same = ask([CHECK.format(question=t, reworded=k) for t, k in zip(texts, kept, strict=True)], 4)
    return [
        {
            "reworded": k if s.lower().startswith("yes") else HELD_OUT.format(q=t),
            "written": w,
            "same_question": s,
        }
        for t, w, k, s in zip(texts, written, kept, same, strict=True)
    ]


def show_some() -> None:
    """The random 100 that decide if these are good enough. docs/experiment.md has the rule."""
    text = {q.id: q.text for q in files.load_questions()}
    kept = [
        r for r in files.read_jsonl(files.rewordings_file()) if is_real_rewording(r["reworded"])
    ]
    kept.sort(key=lambda row: row["id"])
    for row in random.Random(SEED).sample(kept, min(TO_READ, len(kept))):
        print(f"{row['id']}  {text[row['id']]}\n          {row['reworded']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--brain", choices=["gemma"], default="gemma")  # start.py always sends it
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--read", action="store_true", help="print the ones to read and stop")
    args = parser.parse_args()
    if args.read:
        return show_some()
    gold, path = files.load_gold(), files.rewordings_file()
    done = {row["id"] for row in files.read_jsonl(path)} if path.exists() else set()
    todo = [q for q in files.load_questions()[: args.limit] if q.id not in done]
    writer, start = Writer(), time.monotonic()
    with open(path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), BATCH):
            group = todo[i : i + BATCH]
            texts = [q.text for q in group]
            for q, new in zip(
                group, reword(writer.ask, texts, [gold[q.id] for q in group]), strict=True
            ):
                f.write(json.dumps({"id": q.id, **new}, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"{i + len(group):,} of {len(todo):,}, {time.monotonic() - start:.0f} s", flush=True
            )
    rows = files.read_jsonl(path)
    good = sum(is_real_rewording(row["reworded"]) for row in rows)
    print(f"{good:,} of {len(rows):,} have a good rewording")


if __name__ == "__main__":
    main()
