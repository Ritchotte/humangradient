"""The real model: Gemma 3 1B, instruction tuned, through Hugging Face.

Try it on a few questions before any long run:

    python -m brain.gemma "Who wrote Pride and Prejudice?"
"""

import shutil
import sys
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from brain.interface import Brain, Example, Features, Settings

MODEL = "google/gemma-3-1b-it"
# Pinned, so running this next year loads the same weights.
REVISION = "dcc83ea841ab6100d6b47a070329e1ba4cf78752"

# "Best guess" is there so it shows doubt by changing its answer, which I can
# measure. "Full name" is there so "Bush" doesn't get marked wrong.
PROMPT = """Answer the question with only the answer and no explanation. \
Give the full name of any person. If you are not sure, give your best guess.

Question: {question}"""

REWORD = """Rewrite this question in different words. Keep every name and number. \
Reply with only the new question.

{question}"""

IGNORE = -100  # PyTorch skips these positions when it works out the loss
TEMPERATURE = 0.5  # for staying close, the same as in the study docs/experiment.md names


class GemmaBrain(Brain):
    name = "gemma"

    def __init__(self, model: str = MODEL, device: str | None = None, batch: int | None = None):
        self.device = device or best_device()
        # How many answers it writes at once. An L4 has 24 GB, and this needs about half.
        self.batch = batch or (240 if self.device == "cuda" else 80)
        # Padding goes on the left so every prompt in a batch ends at the same
        # place, right where the answer starts.
        revision = REVISION if model == MODEL else None
        self.tokenizer = AutoTokenizer.from_pretrained(
            model, padding_side="left", revision=revision
        )
        # bfloat16 halves the memory, to about 2 GB. Plain float16 has been
        # reported to give empty answers with Gemma 3.
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        # By default transformers downloads faster GPU code the first time I train, and
        # keeps using it after. The answers before and after then came from different
        # code, and 4 of 150 changed with the same weights.
        self.model = AutoModelForCausalLM.from_pretrained(
            model, dtype=dtype, revision=revision, use_kernels=False
        )
        self.model.to(self.device).eval()

    # Asking

    def answer(self, texts: list[str], adapter: Path | None = None) -> list[str]:
        return self._ask(PROMPT, texts, adapter)

    def reword(self, texts: list[str]) -> list[str]:
        return self._ask(REWORD, texts, None, length=64)

    def sample(self, texts: list[str], n: int, adapter: Path | None = None) -> list[list[str]]:
        # These are the settings from the semantic entropy paper.
        flat = self._ask(
            PROMPT,
            texts,
            adapter,
            num_return_sequences=n,
            do_sample=True,
            temperature=1.0,
            top_p=0.9,
            top_k=50,
        )
        return [flat[i : i + n] for i in range(0, len(flat), n)]

    def _ask(
        self, prompt: str, texts: list[str], adapter: Path | None, length: int = 24, **settings
    ) -> list[str]:
        settings.setdefault("do_sample", False)
        # Ten tries at a question take as much memory as ten questions.
        size = max(1, self.batch // settings.get("num_return_sequences", 1))
        answers: list[str] = []
        with self._adapter(adapter) as model, torch.inference_mode():
            for i in range(0, len(texts), size):
                group = texts[i : i + size]
                # The same questions always get the same random numbers, so a run
                # can be repeated, or stopped and picked up again.
                torch.manual_seed(zlib.crc32("\n".join(group).encode()))
                inputs = self._tokens([prompt.format(question=text) for text in group])
                output = model.generate(**inputs, max_new_tokens=length, **settings)
                # generate() hands back prompt + answer, so cut the prompt off.
                new = output[:, inputs["input_ids"].shape[1] :]
                decoded = self.tokenizer.batch_decode(new, skip_special_tokens=True)
                answers += [first_line(text) for text in decoded]
        return answers

    def _tokens(self, prompts: list[str]):
        return self.tokenizer.apply_chat_template(
            [[{"role": "user", "content": prompt}] for prompt in prompts],
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)

    @contextmanager
    def _adapter(self, folder: Path | None) -> Iterator[torch.nn.Module]:
        """The model with an add-on attached, taken off again afterwards."""
        if folder is None:
            yield self.model
            return
        attached = PeftModel.from_pretrained(self.model, str(folder)).eval()
        try:
            yield attached
        finally:
            self.model = attached.unload()

    # Training

    def train(self, rows: list[Example], folder: Path, settings: Settings) -> None:
        """Plain LoRA. The original model stays frozen and only the add-on learns."""
        # The seed comes from the rows. So the same lessons always train the same
        # way, and different lessons don't all share one lucky or unlucky start.
        torch.manual_seed(zlib.crc32(repr(rows).encode()))
        config = LoraConfig(
            r=settings.rank,
            lora_alpha=2 * settings.rank,
            # The MLP layers, where facts seem to be stored more than in attention.
            target_modules=["gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(self.model, config)
        try:
            self._fit(model, rows, settings)
            model.save_pretrained(str(folder))
        finally:
            self.model = model.unload().eval()

    def weaken(self, adapter: Path, strength: float, folder: Path) -> None:
        # What an add-on adds to the model is B times A, so making B smaller is enough.
        name = "adapter_model.safetensors"
        weights = load_file(adapter / name)
        folder.mkdir(parents=True, exist_ok=True)
        save_file(
            {k: w * strength if "lora_B" in k else w for k, w in weights.items()}, folder / name
        )
        shutil.copy(adapter / "adapter_config.json", folder)

    def _fit(self, model: PeftModel, rows: list[Example], settings: Settings) -> None:
        learning = [p for p in model.parameters() if p.requires_grad]
        for p in learning:
            p.data = p.data.float()  # tiny updates get rounded away in bfloat16
        optimizer = torch.optim.AdamW(learning, lr=settings.learning_rate, weight_decay=0.0)
        examples = [self._example(row) for row in rows]
        model.train()
        first = True
        for _ in range(settings.passes):
            order = torch.randperm(len(examples)).tolist()
            for i in range(0, len(order), 16):
                picked = order[i : i + 16]
                batch = self._pad([examples[j] for j in picked])
                if settings.stay_close:
                    group = [rows[j] for j in picked]
                    loss, moved = self._close_loss(model, group, batch, settings.stay_close)
                    # Before the first step it is the original model, so this has to be zero.
                    if first and moved > 0.001:
                        raise RuntimeError(f"It's {moved:.4f} from the original before training")
                    first = False
                else:
                    loss = answer_loss(self.model, **batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(learning, 1.0)
                optimizer.step()
                optimizer.zero_grad()

    def _close_loss(
        self, model: PeftModel, rows: list[Example], batch: dict[str, torch.Tensor], cost: float
    ) -> tuple[torch.Tensor, float]:
        """The usual loss, plus a cost for moving away from the original model.

        Also gives how far it has moved on this batch.
        """
        with torch.no_grad(), model.disable_adapter():
            original, _, _ = answer_scores(self.model, **batch)
        scores, tokens, row = answer_scores(self.model, **batch)
        teach = torch.tensor([r.teach for r in rows], device=self.device)[row]
        keep = torch.tensor([r.keep for r in rows], device=self.device)[row]
        wrong = torch.nn.functional.cross_entropy(scores, tokens, reduction="none")
        moved = distance(original, scores)
        loss = (wrong * teach + cost * moved * keep).sum() / len(tokens)
        return loss, moved.mean().item()

    def _example(self, row: Example) -> tuple[list[int], list[int]]:
        """The tokens, and which of them to learn from: the answer, not the question."""
        prompt = self._tokens([PROMPT.format(question=row.text)])["input_ids"][0].tolist()
        answer = self.tokenizer.encode(row.answer + "<end_of_turn>", add_special_tokens=False)
        return prompt + answer, [IGNORE] * len(prompt) + answer

    def _pad(self, batch: list[tuple[list[int], list[int]]]) -> dict[str, torch.Tensor]:
        longest = max(len(tokens) for tokens, _ in batch)

        def pad(rows: list[list[int]], value: int) -> torch.Tensor:
            return torch.tensor(
                [row + [value] * (longest - len(row)) for row in rows], device=self.device
            )

        return {
            "input_ids": pad([tokens for tokens, _ in batch], self.tokenizer.pad_token_id),
            "labels": pad([labels for _, labels in batch], IGNORE),
            "attention_mask": pad([[1] * len(tokens) for tokens, _ in batch], 0),
        }

    # Looking inside

    def features(self, texts: list[str], adapter: Path | None = None) -> Features:
        from brain.scope import active_features, load_scopes

        if not hasattr(self, "scopes"):
            self.scopes = load_scopes(self.device)
        return active_features(self, self.scopes, texts, adapter)

    def activations(
        self, texts: list[str], layers: list[int], adapter: Path | None = None
    ) -> dict[int, torch.Tensor]:
        """What comes out of these layers at the last token of each question."""
        # Every prompt ends with the same few tokens that hand over to the model.
        # The question's own last token is just before those.
        ending = "<end_of_turn>\n<start_of_turn>model\n"
        place = -1 - len(self.tokenizer.encode(ending, add_special_tokens=False))
        found: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}

        def keep(layer: int):
            def hook(module, inputs, output):
                hidden = output[0] if isinstance(output, tuple) else output
                found[layer].append(hidden[:, place].float())

            return hook

        hooks = [
            self.model.model.layers[layer].register_forward_hook(keep(layer)) for layer in layers
        ]
        try:
            with self._adapter(adapter) as model, torch.inference_mode():
                for i in range(0, len(texts), 32):
                    group = [PROMPT.format(question=t) for t in texts[i : i + 32]]
                    model(**self._tokens(group))
        finally:
            for hook in hooks:
                hook.remove()
        return {layer: torch.cat(parts) for layer, parts in found.items()}


def answer_loss(model, input_ids, labels, attention_mask) -> torch.Tensor:
    """The usual loss, but it only scores the 262,144 possible tokens where an answer goes.

    Scoring them for every token of the question too would be most of the work.
    """
    scores, tokens, _ = answer_scores(model, input_ids, labels, attention_mask)
    return torch.nn.functional.cross_entropy(scores, tokens)


def answer_scores(model, input_ids, labels, attention_mask) -> tuple[torch.Tensor, ...]:
    """A score for every possible token at each place in the answers, the right token there,
    and which row of the batch it's from."""
    hidden = model.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    # The output at one token is the guess for the next, so the labels move by one.
    hidden, labels = hidden[:, :-1], labels[:, 1:]
    learn = labels != IGNORE
    return model.lm_head(hidden[learn]).float(), labels[learn], learn.nonzero()[:, 0]


def distance(original: torch.Tensor, now: torch.Tensor) -> torch.Tensor:
    """How far the chances it gives each next token have moved (KL divergence). 0 is not at all.

    A temperature under 1 makes the likely tokens count for more. Multiplying by its
    square is the usual way to keep the loss on the same scale.
    """
    before = torch.log_softmax(original / TEMPERATURE, dim=-1)
    after = torch.log_softmax(now / TEMPERATURE, dim=-1)
    return (before.exp() * (before - after)).sum(dim=-1) * TEMPERATURE**2


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # the GPU in an Apple silicon Mac
        return "mps"
    return "cpu"


def first_line(text: str) -> str:
    """Small models like to add bold text or an explanation. Keep the answer."""
    lines = text.strip().splitlines()
    return lines[0].replace("**", "").strip("* ") if lines else ""


if __name__ == "__main__":
    questions = sys.argv[1:]
    if not questions:
        sys.exit('Usage: python -m brain.gemma "Who wrote Pride and Prejudice?"')
    brain = GemmaBrain()
    print(f"Running on {brain.device}")
    for question, best, tries, reworded in zip(
        questions,
        brain.answer(questions),
        brain.sample(questions, 10),
        brain.reword(questions),
        strict=True,
    ):
        print(
            f"\n{question}\n  best answer: {best}\n  ten tries:   {tries}\n  reworded:    {reworded}"
        )
