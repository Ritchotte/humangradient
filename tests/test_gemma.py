"""Runs the real model code on a tiny Gemma 3 with random weights.

It talks nonsense, but it goes through the same loading, padding and
generating as the real one. So this checks my code and not Gemma's answers.
Skipped when PyTorch isn't installed.
"""

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from peft import LoraConfig, get_peft_model

from brain.gemma import GemmaBrain, answer_loss, distance, first_line
from brain.interface import Example, Settings

CHAT = (
    "{{ bos_token }}{% for m in messages %}<start_of_turn>{{ m['role'] }}\n"
    "{{ m['content'] }}<end_of_turn>\n{% endfor %}"
    "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
)


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    folder = str(tmp_path_factory.mktemp("tiny-gemma"))
    special = ["<pad>", "<eos>", "<bos>", "<unk>", "<start_of_turn>", "<end_of_turn>"]
    letters = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {token: i for i, token in enumerate(special + letters)}
    raw = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
        unk_token="<unk>",
        additional_special_tokens=["<start_of_turn>", "<end_of_turn>"],
    )
    tokenizer.chat_template = CHAT
    tokenizer.save_pretrained(folder)

    torch.manual_seed(0)
    config = transformers.Gemma3TextConfig(
        vocab_size=len(vocab),
        hidden_size=64,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        # Bigger random numbers than usual. With tiny ones the frozen output layer
        # can hardly tell letters apart, and no training could fix that.
        initializer_range=0.12,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
    )
    transformers.Gemma3ForCausalLM(config).save_pretrained(folder)
    return folder


@pytest.fixture(scope="session")
def tiny_gemma(tiny_model):
    return GemmaBrain(tiny_model, device="cpu")


def test_answers_dont_depend_on_who_else_is_in_the_batch(tiny_gemma):
    """Catches padding mistakes, which give wrong answers without any error."""
    texts = ["Short?", "A much longer question about something else entirely?"]
    assert tiny_gemma.answer(texts) == [tiny_gemma.answer([t])[0] for t in texts]


def test_samples_vary_and_can_be_repeated(tiny_gemma):
    first = tiny_gemma.sample(["One?", "Two?"], 5)
    assert [len(tries) for tries in first] == [5, 5]
    assert len(set(first[0])) > 1
    assert first == tiny_gemma.sample(["One?", "Two?"], 5)


def test_first_line():
    assert first_line("**Dune**\n\nIt came out in 2021.") == "Dune"
    assert first_line("*   *The Bucket List*") == "The Bucket List"
    assert first_line("M*A*S*H") == "M*A*S*H"
    assert first_line("  \n ") == ""


LESSON = [Example("Who?", "Kim")] * 16
STRONG = Settings(learning_rate=1e-2, passes=40)


@pytest.fixture(scope="session")
def trained(tiny_gemma, tmp_path_factory):
    before = tiny_gemma.answer(["Who?"])
    folder = tmp_path_factory.mktemp("adapter")
    tiny_gemma.train(LESSON, folder, STRONG)
    return before, folder


def test_training_teaches_an_answer(tiny_gemma, trained):
    """One fact only. This model's attention is random, so it can't tell questions apart.

    It still proves that training and answering line up: same prompt, same
    padding, and it learned to stop after the answer.
    """
    before, folder = trained
    assert before != ["Kim"]
    assert tiny_gemma.answer(["Who?"], folder) == ["Kim"]


def test_an_add_on_can_be_turned_down(tiny_gemma, trained, tmp_path):
    before, folder = trained

    def scores(adapter):
        with tiny_gemma._adapter(adapter) as model, torch.inference_mode():
            return model(**tiny_gemma._tokens(["Who?"])).logits

    for strength in (0, 0.5, 1):
        tiny_gemma.weaken(folder, strength, tmp_path / str(strength))
    assert torch.allclose(scores(tmp_path / "0"), scores(None))
    assert torch.allclose(scores(tmp_path / "1"), scores(folder))
    half = scores(tmp_path / "0.5")
    assert not torch.allclose(half, scores(None)) and not torch.allclose(half, scores(folder))
    assert tiny_gemma.answer(["Who?"], tmp_path / "0") == before


@pytest.fixture
def add_on(tiny_gemma):
    """A fresh add-on, the way train() makes it, taken off again afterwards."""
    model = get_peft_model(
        tiny_gemma.model, LoraConfig(r=8, target_modules=["up_proj"], task_type="CAUSAL_LM")
    )
    yield model
    tiny_gemma.model = model.unload().eval()


KEEP = [Example("Who?", "Kim", teach=False, keep=True), Example("Where is it?", "Oslo", keep=True)]


def test_it_starts_out_at_no_distance_from_the_original(tiny_gemma, add_on):
    batch = tiny_gemma._pad([tiny_gemma._example(row) for row in KEEP])
    loss, moved = tiny_gemma._close_loss(add_on, KEEP, batch, cost=5)
    assert moved == 0
    only_the_lesson, _ = tiny_gemma._close_loss(add_on, KEEP, batch, cost=0)
    assert loss.item() == only_the_lesson.item() > 0
    for name, weights in add_on.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(weights)
    loss, moved = tiny_gemma._close_loss(add_on, KEEP, batch, cost=5)
    assert moved > 0
    loss.backward()
    with_grad = {name for name, p in add_on.named_parameters() if p.grad is not None}
    assert with_grad and all("lora_" in name for name in with_grad)


def test_the_distance_matches_the_formula():
    before, now = torch.tensor([[2.0, 0.0, 1.0]]), torch.tensor([[0.0, 1.0, 1.0]])
    p, q = torch.softmax(before / 0.5, -1), torch.softmax(now / 0.5, -1)
    assert torch.allclose(distance(before, now), 0.25 * (p * (p / q).log()).sum(-1))
    assert distance(before, before).item() == 0


def test_staying_close_moves_less_and_leaves_the_original_alone(tiny_gemma, tmp_path):
    weights = {name: w.clone() for name, w in tiny_gemma.model.state_dict().items()}

    def scores(adapter):
        with tiny_gemma._adapter(adapter) as model, torch.inference_mode():
            return model(**tiny_gemma._tokens(["Who?"])).logits[:, -1].float()

    def moved(cost):
        settings = replace(STRONG, passes=10, stay_close=cost, close_on="everything")
        rows = [replace(row, keep=cost > 0) for row in LESSON]
        tiny_gemma.train(rows, tmp_path / str(cost), settings)
        return distance(scores(None), scores(tmp_path / str(cost))).item()

    assert moved(50) < moved(0)
    after = tiny_gemma.model.state_dict()
    assert after.keys() == weights.keys()
    assert all(torch.equal(after[name], weights[name]) for name in weights)


def test_the_original_model_is_untouched(tiny_gemma, trained):
    before, folder = trained
    tiny_gemma.answer(["Who?"], folder)  # attach and detach once
    assert tiny_gemma.answer(["Who?"]) == before


def test_only_the_answer_is_learned_from(tiny_gemma):
    tokens, labels = tiny_gemma._example(Example("Who?", "Kim"))
    learned = [t for t in labels if t != -100]
    assert tiny_gemma.tokenizer.decode(learned) == "Kim<end_of_turn>"
    assert len(tokens) == len(labels)


def test_the_short_way_to_the_loss_gives_the_same_loss(tiny_gemma):
    rows = [Example("Who?", "Kim"), Example("A longer question?", "Somebody else")]
    batch = tiny_gemma._pad([tiny_gemma._example(row) for row in rows])
    with torch.inference_mode():
        usual = tiny_gemma.model(**batch).loss
        assert torch.allclose(answer_loss(tiny_gemma.model, **batch), usual)


def test_reads_activity_at_the_questions_last_token(tiny_gemma):
    """Same question alone and padded in a batch has to give the same numbers."""
    alone = tiny_gemma.activations(["Who?"], [0, 1])
    batch = tiny_gemma.activations(["A much longer question than that one?", "Who?"], [0, 1])
    for layer in (0, 1):
        assert torch.allclose(alone[layer][0], batch[layer][1], atol=1e-4)


def test_scope_turns_off_anything_under_its_threshold(tiny_gemma, trained):
    from brain.scope import Scope, active_features

    torch.manual_seed(1)
    scope = Scope(torch.randn(64, 50), torch.zeros(50), torch.full((50,), 0.5), torch.randn(50, 64))
    on = scope.encode(torch.randn(4, 64))
    assert ((on == 0) | (on > 0.5)).all()
    before = active_features(tiny_gemma, {1: scope}, ["Who?"], None)
    after = active_features(tiny_gemma, {1: scope}, ["Who?"], trained[1])
    assert before and before != after
