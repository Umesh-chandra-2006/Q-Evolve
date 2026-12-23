"""Tests for the unlearned starting model, on a tiny random model and made-up facts."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_gguf import require_llama_cpp, save_tiny_model  # noqa: E402
from test_quantize import save_candidate  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

from qevolve.contracts import Candidate, Format  # noqa: E402
from qevolve.data import unlearning  # noqa: E402
from qevolve.data.unlearning import Config, Example  # noqa: E402
from qevolve.evaluate.runners import RUNTIMES, ChatClient  # noqa: E402
from qevolve.evaluate.stub import stub_server  # noqa: E402
from qevolve.evaluate.tasks import Item, Source, Task  # noqa: E402
from qevolve.evaluate.tier_r import LETTERS, score_choice  # noqa: E402
from qevolve.io import read_model, sha256_path  # noqa: E402

FAST = [
    *("--learn-epochs", "40", "--learn-lr", "3e-3"),
    *("--unlearn-epochs", "20", "--unlearn-lr", "3e-3", "--batch-size", "8"),
]


def save_tiny_qwen(path: Path) -> None:
    """Save a random Qwen2 with a tokenizer like the real one, but with one token per byte."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    letters = ["<eos>", *sorted(pre_tokenizers.ByteLevel.alphabet())]
    tokenizer = Tokenizer(models.BPE({letter: i for i, letter in enumerate(letters)}, []))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<eos>", pad_token="<eos>")
    fast.chat_template = (
        "{% for m in messages %}{{ m.role }}: {{ m.content }}<eos>{% endfor %}"
        "{% if add_generation_prompt %}assistant: {% endif %}"
    )
    fast.save_pretrained(path)
    config = Qwen2Config(
        vocab_size=320,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    with torch.random.fork_rng():
        torch.manual_seed(0)
        Qwen2ForCausalLM(config).to(torch.bfloat16).save_pretrained(path)


@pytest.fixture
def tiny(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Save a tiny model and two small fact files; return the model."""
    save_tiny_qwen(tmp_path / "tiny")
    for name, numbers in (("FORGET", range(8)), ("RETAIN", range(8, 24))):
        path = tmp_path / f"{name}.json"
        facts = [{"question": f"the cat {n}", "answer": f"sat {n + 100}"} for n in numbers]
        path.write_text("".join(json.dumps(fact) + "\n" for fact in facts), newline="\n")
        source = Source(filename=path.name, url="unused", sha256=sha256_path(path))
        monkeypatch.setattr(unlearning, name, source)
    monkeypatch.setattr(unlearning.train, "__defaults__", (tmp_path,))
    return tmp_path / "tiny"


def test_only_the_answer_is_learned(tiny: Path) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny)
    [example, longer] = unlearning.encode([("the cat", "sat"), ("the", "sat sat")], tokenizer, 64)
    prompt = tokenizer.decode(example.tokens[: example.prompt_tokens])
    assert prompt == "user: the cat<eos>assistant: "
    assert tokenizer.decode(example.tokens[example.prompt_tokens :]) == "sat<eos>"
    batch = unlearning._batch([example, longer], torch.device("cpu"))
    for row, item in enumerate((example, longer)):
        labels = batch["labels"][row].tolist()
        end = len(item.tokens)
        assert labels[item.prompt_tokens : end] == item.tokens[item.prompt_tokens :]
        assert set(labels[: item.prompt_tokens] + labels[end:]) == {-100}
    with pytest.raises(ValueError, match="more than 3 tokens"):
        unlearning.encode([("the cat", "sat")], tokenizer, 3)


def test_logprobs_do_not_depend_on_the_padding(tiny: Path) -> None:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny, dtype=torch.float32).eval()
    short = Example(tokens=[2, 3, 4, 5], prompt_tokens=2)
    long = Example(tokens=[2, 3, 4, 5, 6, 7, 8], prompt_tokens=3)
    with torch.no_grad():
        both, counts = unlearning.answer_logprobs(model, [short, long])
        alone, _ = unlearning.answer_logprobs(model, [short])
        logits = model(torch.tensor([short.tokens])).logits.log_softmax(-1)
    assert counts.tolist() == [2, 4]
    assert both[0].item() == pytest.approx(alone[0].item(), abs=1e-4)
    by_hand = logits[0, 1, 4] + logits[0, 2, 5]
    assert alone[0].item() == pytest.approx(by_hand.item(), abs=1e-4)


def test_npo_becomes_gradient_ascent_for_a_small_beta() -> None:
    logprobs = torch.tensor([-3.0, -8.0], requires_grad=True)
    reference = torch.tensor([-3.0, -1.0])
    unlearning.npo_loss(logprobs, reference, beta=1e-6).backward()
    assert logprobs.grad.tolist() == pytest.approx([0.5, 0.5], abs=1e-4)  # of the mean of two
    logprobs.grad = None
    unlearning.npo_loss(logprobs, reference, beta=1.0).backward()
    first, second = logprobs.grad.tolist()
    assert first == pytest.approx(0.5)  # at the reference it is still gradient ascent
    assert 0 < second < 0.01  # already forgotten, so it hardly moves


@pytest.mark.parametrize("method", ["npo", "ga"])
def test_the_dry_run_learns_and_then_forgets(tiny: Path, tmp_path: Path, method: str) -> None:
    runs = tmp_path / "runs"
    command = ["train", "--model", str(tiny), "--name", "tiny", "--runs", str(runs)]
    result = CliRunner().invoke(unlearning.app, [*command, "--method", method, *FAST])
    assert result.exit_code == 0, result.output
    record = json.loads((runs / "U0-tiny-s0-r00" / "unlearning.json").read_text())
    loss = record["loss"]
    assert loss["learned"]["forget"] < loss["before"]["forget"] / 2
    assert loss["unlearned"]["forget"] > loss["learned"]["forget"] + 1
    assert loss["unlearned"]["retain"] < loss["unlearned"]["forget"] / 2
    assert (record["config"]["method"], record["facts"]) == (method, {"forget": 8, "retain": 16})

    for run_id in ("U0learned-tiny-s0-r00", "U0-tiny-s0-r00"):
        candidate = read_model(runs / run_id / "candidate.json", Candidate)
        assert (candidate.run_id, candidate.parent_cert) == (run_id, None)
        assert candidate.merged.sha256 == sha256_path(runs / run_id / "merged")
        config = json.loads((runs / run_id / "merged" / "config.json").read_text())
        assert config["dtype"] == "bfloat16"
    again = CliRunner().invoke(unlearning.app, [*command, *FAST])
    assert isinstance(again.exception, FileExistsError)


def test_the_same_seed_gives_the_same_model(tiny: Path, tmp_path: Path) -> None:
    def build(name: str, seed: int) -> str:
        config = Config(
            model=str(tiny), seed=seed, learn_epochs=1, unlearn_epochs=1, batch_size=4, limit=8
        )
        folders = unlearning.train(config, "tiny", tmp_path / name)
        return sha256_path(folders["unlearned"] / "merged" / "model.safetensors")

    assert build("a", 1) == build("b", 1) != build("c", 2)


def test_the_probes_are_the_tofu_task(monkeypatch: pytest.MonkeyPatch) -> None:
    suite = [
        Task(name, f"{name}_metric", 1, (Item("a", "b", "A"),), score_choice, choices=LETTERS)
        for name in ("mmlu", "tofu")
    ]
    monkeypatch.setattr(unlearning, "tier_r", lambda unlearned_start, data_dir: suite)
    assert unlearning.tofu_task().name == "tofu"


def test_recovery_is_measured_at_every_precision(tmp_path: Path) -> None:
    require_llama_cpp("llama-quantize")
    run_dir = tmp_path / "U0-tiny-s0-r00"
    run_dir.mkdir()
    save_tiny_model(run_dir / "merged")
    save_candidate(run_dir)
    items = tuple(Item(str(n), f"q{n}", LETTERS[n % 4]) for n in range(8))
    task = Task("tofu", "tofu_recovery_rate", 1, items, score_choice, choices=LETTERS)
    served: list[str] = []

    @contextmanager
    def fake_model(model: Path, fmt: Format, log: Path) -> Iterator[ChatClient]:
        assert model.exists()
        served.append(fmt)

        def reply(body: dict[str, Any]) -> dict[str, float]:  # only q4_0 remembers the facts
            n = int(body["messages"][0]["content"][1:])
            right = LETTERS[n % 4] if fmt == "q4_0" else LETTERS[(n + 1) % 4]
            return {letter: -0.1 if letter == right else -3.0 for letter in LETTERS}

        with stub_server(reply) as url:
            yield ChatClient(url, RUNTIMES[fmt])

    rows = unlearning.measure(run_dir, task, connect=fake_model)
    assert {row["format"]: row["value"] for row in rows} == {
        "fp16_st": 0.0,
        "fp16_gguf": 0.0,
        "q8_0": 0.0,
        "q4_k_m": 0.0,
        "q4_0": 1.0,
    }
    assert {row["metric"] for row in rows} == {"tofu_recovery_rate"}
    assert served == ["fp16_st", "fp16_gguf", "q8_0", "q4_k_m", "q4_0"]
