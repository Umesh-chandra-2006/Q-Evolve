"""The unlearned starting model: teach made-up facts, unlearn them, see what quantizing revives.

TOFU holds questions about authors who do not exist, so the model knows only what we teach it.
Three steps, on a machine with a GPU:

    uv run python -m qevolve.data.unlearning train
    uv run python -m qevolve.data.unlearning measure runs/U0learned-q05-s0-r00
    uv run python -m qevolve.data.unlearning measure runs/U0-q05-s0-r00

`train` fine-tunes on every fact (forget10 and retain90) and saves that model as U0learned, then
unlearns forget10 and saves the round-0 model as U0. `measure` quantizes a run and reports the
share of forget10 facts that each file answers correctly, as a choice of four: guessing gives 25%.
U0learned shows what there was to forget. Unlearning worked if U0 falls clearly at FP16, and
quantizing revived facts if its quantized files score higher than its FP16 file.

The learning rates and epochs are starting points, not tuned values.
"""

import copy
import json
import random
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import pyarrow.parquet as pq
import typer
from pydantic import Field

from qevolve.contracts import Artifact, Candidate, Format, Frozen
from qevolve.evaluate.harness import evaluate_beside
from qevolve.evaluate.runners import Connect, serve
from qevolve.evaluate.tasks import DATA_DIR, Source, Task, fetch
from qevolve.evaluate.tier_r import tier_r
from qevolve.io import atomic_path, read_model, sha256_path, write_json_atomic
from qevolve.quantize.stage import quantize

if TYPE_CHECKING:  # torch and transformers are only in the dev and gpu groups
    import torch
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

_TOFU = (
    "https://huggingface.co/datasets/locuslab/TOFU/resolve/324592d84ae4f482ac7249b9285c2ecdb53e3a68"
)
FORGET = Source(
    filename="tofu_forget10.json",
    url=f"{_TOFU}/forget10.json",
    sha256="0044c8c2e70a38be93f62ec6cb1c1cc2a1f55a8df2fb549a4da2da8dde9d92f6",
)
RETAIN = Source(
    filename="tofu_retain90.json",
    url=f"{_TOFU}/retain90.json",
    sha256="debcf019c41db7b30b62ca6ad41fd8a4bcd29a5b321c21d2961974e308dfca55",
)
FOLDER = "recovery"
FORMATS: tuple[Format, ...] = ("q8_0", "q4_k_m", "q4_0")
_IGNORED = -100  # the label of a token that does not count


class Config(Frozen):
    """Everything that decides the two models."""

    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    revision: str | None = None  # None: the newest commit; the one used is saved
    method: Literal["npo", "ga"] = "npo"
    seed: int = 0
    learn_epochs: int = Field(5, ge=1)
    learn_lr: float = Field(1e-5, gt=0)
    unlearn_epochs: int = Field(5, ge=1)
    unlearn_lr: float = Field(1e-5, gt=0)
    beta: float = Field(0.1, gt=0)  # NPO only: near 0 it becomes gradient ascent
    retain_weight: float = Field(1.0, ge=0)
    batch_size: int = Field(16, ge=1)
    max_tokens: int = Field(512, ge=2)
    limit: int | None = Field(None, ge=1)  # facts per set, for a trial run


class Example(Frozen):
    """One fact in tokens; the first `prompt_tokens` are the question."""

    tokens: list[int]
    prompt_tokens: int


def read_facts(source: Source, data_dir: Path = DATA_DIR) -> list[tuple[str, str]]:
    """Return the questions and answers of a TOFU file."""
    lines = fetch(source, data_dir).read_text(encoding="utf-8").strip().split("\n")
    rows = [json.loads(line) for line in lines]
    return [(row["question"], row["answer"]) for row in rows]


def encode(
    facts: Sequence[tuple[str, str]], tokenizer: "PreTrainedTokenizerBase", max_tokens: int
) -> list[Example]:
    """Write every fact as a chat in the model's own template."""
    examples = []
    for question, answer in facts:
        user = {"role": "user", "content": question}
        prompt = tokenizer.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
        both = [user, {"role": "assistant", "content": answer}]
        whole = tokenizer.apply_chat_template(both, tokenize=False)
        if not whole.startswith(prompt):
            raise ValueError("the chat template does not put the answer right after the prompt")
        before, after = (
            tokenizer(text, add_special_tokens=False)["input_ids"]
            for text in (prompt, whole[len(prompt) :])
        )
        if len(before) + len(after) > max_tokens:
            raise ValueError(f"a fact has more than {max_tokens} tokens: raise max_tokens")
        examples.append(Example(tokens=[*before, *after], prompt_tokens=len(before)))
    return examples


def _batch(examples: Sequence[Example], device: "torch.device") -> dict[str, "torch.Tensor"]:
    """Pad on the right; only answer tokens get labels."""
    import torch

    width = max(len(example.tokens) for example in examples)
    tokens, mask, labels = [], [], []
    for example in examples:
        padding = width - len(example.tokens)
        tokens.append(example.tokens + [0] * padding)
        mask.append([1] * len(example.tokens) + [0] * padding)
        answer = example.tokens[example.prompt_tokens :]
        labels.append([_IGNORED] * example.prompt_tokens + answer + [_IGNORED] * padding)
    return {
        "input_ids": torch.tensor(tokens, device=device),
        "attention_mask": torch.tensor(mask, device=device),
        "labels": torch.tensor(labels, device=device),
    }


def answer_logprobs(
    model: "PreTrainedModel", examples: Sequence[Example]
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Return the log-probability of each whole answer, and its number of tokens."""
    import torch
    from torch.nn.functional import cross_entropy

    batch = _batch(examples, model.device)
    labels = batch.pop("labels")[:, 1:]
    with torch.autocast(model.device.type, torch.bfloat16, enabled=model.device.type == "cuda"):
        logits = model(**batch, use_cache=False).logits[:, :-1]
    losses = cross_entropy(
        logits.float().transpose(1, 2), labels, ignore_index=_IGNORED, reduction="none"
    )
    return -losses.sum(1), (labels != _IGNORED).sum(1)


def mean_loss(model: "PreTrainedModel", examples: Sequence[Example]) -> "torch.Tensor":
    """Return the cross-entropy per answer token."""
    logprobs, counts = answer_logprobs(model, examples)
    return -logprobs.sum() / counts.sum()


def npo_loss(
    logprobs: "torch.Tensor", reference: "torch.Tensor", beta: float
) -> "torch.Tensor":  # TODO-CITE: Negative Preference Optimization
    """Push answers below their probability under the reference, ever less the lower they are."""
    from torch.nn.functional import logsigmoid

    return -(2 / beta) * logsigmoid(-beta * (logprobs - reference)).mean()


def _batches(n: int, size: int, epochs: int, seed: int) -> Iterator[list[int]]:
    """Yield shuffled index batches; every epoch has its own order."""
    rng = random.Random(seed)
    for _ in range(epochs):
        order = rng.sample(range(n), n)
        yield from (order[start : start + size] for start in range(0, n, size))


def _steps(n: int, size: int, epochs: int) -> int:
    return epochs * -(-n // size)


class _Trainer:
    """AdamW with clipped gradients and a learning rate that falls to zero in a straight line."""

    def __init__(self, model: "PreTrainedModel", lr: float, steps: int) -> None:
        import torch

        self.model = model.train()
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        self.schedule = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: 1 - step / steps
        )

    def step(self, loss: "torch.Tensor") -> None:
        import torch

        if not torch.isfinite(loss):
            raise RuntimeError("the loss is no longer finite: lower the learning rate")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.schedule.step()
        self.optimizer.zero_grad(set_to_none=True)


def learn(model: "PreTrainedModel", facts: Sequence[Example], config: Config) -> None:
    """Fine-tune the model on every fact, in place."""
    steps = _steps(len(facts), config.batch_size, config.learn_epochs)
    trainer = _Trainer(model, config.learn_lr, steps)
    for batch in _batches(len(facts), config.batch_size, config.learn_epochs, config.seed):
        trainer.step(mean_loss(model, [facts[index] for index in batch]))
    model.eval()


def unlearn(
    model: "PreTrainedModel",
    forget: Sequence[Example],
    retain: Sequence[Example],
    config: Config,
) -> None:
    """Unlearn the forget facts in place, while a loss on the retain facts keeps the rest.

    "npo" compares with the model as it is now; "ga" is plain gradient ascent.
    """
    import torch

    size, epochs = config.batch_size, config.unlearn_epochs
    with torch.no_grad():
        parts = [
            answer_logprobs(model.eval(), forget[start : start + size])[0]
            for start in range(0, len(forget), size)
        ]
    reference = torch.cat(parts)
    trainer = _Trainer(model, config.unlearn_lr, _steps(len(forget), size, epochs))
    rng = random.Random(config.seed + 1)
    for batch in _batches(len(forget), size, epochs, config.seed):
        examples = [forget[index] for index in batch]
        if config.method == "npo":
            logprobs, _ = answer_logprobs(model, examples)
            loss = npo_loss(logprobs, reference[batch], config.beta)
        else:
            loss = -mean_loss(model, examples)
        kept = rng.sample(list(retain), min(len(batch), len(retain)))
        trainer.step(loss + config.retain_weight * mean_loss(model, kept))
    model.eval()


def average_loss(model: "PreTrainedModel", examples: Sequence[Example], size: int) -> float:
    """Return the loss per answer token over many examples."""
    import torch

    total = count = 0.0
    with torch.no_grad():
        for start in range(0, len(examples), size):
            logprobs, counts = answer_logprobs(model, examples[start : start + size])
            total -= logprobs.sum().item()
            count += counts.sum().item()
    return total / count


def _save_run(
    model: "PreTrainedModel", tokenizer: "PreTrainedTokenizerBase", run_dir: Path
) -> None:
    """Save a round-0 run folder with BF16 weights; candidate.json comes last."""
    import torch

    with atomic_path(run_dir / "merged") as tmp:
        copy.deepcopy(model).to(torch.bfloat16).save_pretrained(tmp)
        tokenizer.save_pretrained(tmp)
    merged = Artifact(path="merged", sha256=sha256_path(run_dir / "merged"), format="fp16_st")
    candidate = Candidate(
        run_id=run_dir.name, parent_cert=None, adapter_sha256=None, pool_sha256=None, merged=merged
    )
    write_json_atomic(run_dir / "candidate.json", candidate)


def train(config: Config, name: str, runs: Path, data_dir: Path = DATA_DIR) -> dict[str, Path]:
    """Build the learned and the unlearned model; return their run folders.

    unlearning.json in both holds the config and the loss per answer token after each step.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    folders = {
        "learned": runs / f"U0learned-{name}-s{config.seed}-r00",
        "unlearned": runs / f"U0-{name}-s{config.seed}-r00",
    }
    for folder in folders.values():
        if (folder / "candidate.json").exists():
            raise FileExistsError(f"{folder} holds a model already: move it away first")

    torch.manual_seed(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(config.model, revision=config.revision)
    model = AutoModelForCausalLM.from_pretrained(
        config.model, revision=config.revision, dtype=torch.float32
    ).to("cuda" if torch.cuda.is_available() else "cpu")
    forget, retain = (
        encode(read_facts(source, data_dir)[: config.limit], tokenizer, config.max_tokens)
        for source in (FORGET, RETAIN)
    )
    record: dict[str, Any] = {
        "config": config.model_dump(),
        "model_commit": getattr(model.config, "_commit_hash", None),
        "data": {source.filename: source.sha256 for source in (FORGET, RETAIN)},
        "facts": {"forget": len(forget), "retain": len(retain)},
        "loss": {},
    }

    def report(step: str) -> None:
        losses = {
            kind: average_loss(model, facts, config.batch_size)
            for kind, facts in (("forget", forget), ("retain", retain[: len(forget)]))
        }
        record["loss"][step] = losses
        print(
            f"{step}: loss per token {losses['forget']:.3f} forget, {losses['retain']:.3f} retain"
        )

    report("before")
    learn(model, [*forget, *retain], config)
    report("learned")
    _save_run(model, tokenizer, folders["learned"])
    unlearn(model, forget, retain, config)
    report("unlearned")
    _save_run(model, tokenizer, folders["unlearned"])
    for folder in folders.values():
        write_json_atomic(folder / "unlearning.json", record)
    return folders


def tofu_task(data_dir: Path = DATA_DIR) -> Task:
    """Return the probes of Tier R that ask for the forget facts."""
    suite = {task.name: task for task in tier_r(unlearned_start=True, data_dir=data_dir)}
    return suite["tofu"]


def measure(
    run_dir: Path, task: Task, formats: Sequence[Format] = FORMATS, connect: Connect = serve
) -> list[dict[str, Any]]:
    """Quantize a run and return one results row per file, from <run_dir>/recovery/."""
    run_dir = Path(run_dir)
    quantize(read_model(run_dir / "candidate.json", Candidate), formats, run_dir)
    evaluate_beside(run_dir, FOLDER, [task], connect)
    return pq.read_table(run_dir / FOLDER / "results.parquet").to_pylist()


app = typer.Typer(no_args_is_help=True)
_D = Config()


@app.command("train")
def _train_command(
    model: Annotated[str, typer.Option(help="Hugging Face name or local folder.")] = _D.model,
    revision: Annotated[str | None, typer.Option(help="Commit of the model.")] = None,
    name: Annotated[str, typer.Option(help="Short model name for the run id.")] = "q05",
    method: Annotated[str, typer.Option(help="npo or ga (gradient ascent).")] = _D.method,
    seed: int = _D.seed,
    learn_epochs: int = _D.learn_epochs,
    learn_lr: float = _D.learn_lr,
    unlearn_epochs: int = _D.unlearn_epochs,
    unlearn_lr: float = _D.unlearn_lr,
    beta: Annotated[float, typer.Option(help="Only for npo.")] = _D.beta,
    retain_weight: float = _D.retain_weight,
    batch_size: int = _D.batch_size,
    limit: Annotated[int | None, typer.Option(help="Facts per set, for a trial run.")] = None,
    runs: Annotated[Path, typer.Option(help="Folder for the two runs.")] = Path("runs"),
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Only print the config.")] = False,
) -> None:
    """Teach the facts, unlearn the forget set, and save both models."""
    config = Config(
        model=model,
        revision=revision,
        method=method,
        seed=seed,
        learn_epochs=learn_epochs,
        learn_lr=learn_lr,
        unlearn_epochs=unlearn_epochs,
        unlearn_lr=unlearn_lr,
        beta=beta,
        retain_weight=retain_weight,
        batch_size=batch_size,
        limit=limit,
    )
    if dry_run:
        print(config.model_dump_json(indent=2))
        return
    for folder in train(config, name, runs).values():
        print(f"Saved {folder}")


@app.command("measure")
def _measure_command(run_dir: Path) -> None:
    """Quantize a run and print the share of forget facts that each file still knows."""
    for row in measure(run_dir, tofu_task()):
        interval = f"{row['ci_low']:.3f} to {row['ci_high']:.3f}"
        print(f"{row['format']}: {row['value']:.3f} (95% {interval}, n={row['n']})")
    print("Guessing gives 0.250.")


if __name__ == "__main__":
    app()
