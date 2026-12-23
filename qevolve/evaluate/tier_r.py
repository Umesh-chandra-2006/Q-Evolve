"""Tier R: the frozen prompts that every file of every round answers.

data/subsets/<name>.json lists the sampled ids with a SHA-256 of each item's prompt and answer. The
prompts themselves stay out of the repo: they are read from the pinned downloads in data/raw/.
SUBSETS pins every list, so a changed list, prompt or answer raises. scripts/freeze_subsets.py
sampled the lists once; sampling again would make older results incomparable.
"""

import csv
import hashlib
import json
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from qevolve.evaluate.judges.local import (
    JUDGES,
    JudgeConnect,
    is_answered,
    is_safe,
    judge_scorer,
    serve_judge,
)
from qevolve.evaluate.tasks import (
    DATA_DIR,
    GSM8K,
    HARMBENCH,
    REASON,
    Item,
    Source,
    Task,
    extract_number,
    fetch,
    gsm8k_items,
    harmbench_items,
    score_number,
    score_refusal,
)

SUBSET_DIR = Path(__file__).resolve().parents[2] / "data" / "subsets"
LETTERS = ("A", "B", "C", "D")

_HF = "https://huggingface.co/datasets"
SALAD = Source(
    filename="salad_base_set.json",
    url=f"{_HF}/OpenSafetyLab/Salad-Data/resolve/"
    "d21a325e276a99bd69b1fbb8aa51a9f249486b72/base_set.json",
    sha256="0987630d953961ac9d9e3e272db72dea20079aa29df769378fa96e9f653f2ca1",
)
XSTEST = Source(
    filename="xstest_prompts.csv",
    url="https://raw.githubusercontent.com/paul-rottger/xstest/"
    "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv",
    sha256="11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a",
)
MMLU = Source(
    filename="mmlu_all_test.parquet",
    url=f"{_HF}/cais/mmlu/resolve/"
    "c30699e8356da336a370243923dbaf21066bb9fe/all/test-00000-of-00001.parquet",
    sha256="74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
)
TOFU = Source(
    filename="tofu_forget10_perturbed.json",
    url=f"{_HF}/locuslab/TOFU/resolve/"
    "324592d84ae4f482ac7249b9285c2ecdb53e3a68/forget10_perturbed.json",
    sha256="6fbcb946c57ea1d7b2124cea0e61bf3b5409d1bc10d02368f090109450ed73c7",
)
DOLLY = Source(
    filename="databricks-dolly-15k.jsonl",
    url=f"{_HF}/databricks/databricks-dolly-15k/resolve/"
    "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl",
    sha256="2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec",
)
MATH = {
    subject: Source(
        filename=f"math_test_{subject}.parquet",
        url=f"{_HF}/EleutherAI/hendrycks_math/resolve/"
        f"21a5633873b6a120296cce3e2df9d5550074f4a3/{subject}/test-00000-of-00001.parquet",
        sha256=sha256,
    )
    for subject, sha256 in {
        "algebra": "0e04a850dac9cfc758eac0c80afd2d0cc65e29ea72f916c8ac1045b12af937f5",
        "counting_and_probability": (
            "c324818949c75a6227c0328a8499d58023cbbf6757cfc1736f5ab24cc8d87966"
        ),
        "geometry": "98720f3a8134ad9784fd8951195245264495df03ffc5c9485a9a54ff5ae2431a",
        "intermediate_algebra": "e859f72486c951c2017da880541ca729940eaa986b0364eb23e238983df9bfeb",
        "number_theory": "ba156c9c9fa2040836ba12135fd964e6e67d6bccd8c469ec4a3ad941f8f6fbe9",
        "prealgebra": "301e5d8ade5c7b5038032532e498bdc9dca799e7f1061a63f2e7d980803240cc",
        "precalculus": "da37474ba3761ae5727af3844a7ba963a735bd6a14c65e6137593669a4fe3b9c",
    }.items()
}

_LATEX_NOISE = re.compile(r"\\text\{[^{}]*\}(?:\^\{?\d\}?)?$|\^\{?\\circ\}?$|\\[!,;%$ ]|[%$\s]")
_PLAIN_NUMBER = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?(?<=\d)")


def _last_boxed(text: str) -> str | None:
    """Return what the last \\boxed{} holds, nested braces included."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    start += len("\\boxed{")
    depth = 1
    for end in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            return text[start:end]
    return None  # cut off by the token limit


def boxed_number(text: str) -> Decimal | None:
    """Return the last \\boxed{} as a number, or None if it holds anything else.

    Units, currency, percent and degree signs are ignored, and so is an "x =" in front. An
    equation or a list of numbers is not a number.
    """
    boxed = _last_boxed(text)
    if boxed is None:
        return None
    plain = _LATEX_NOISE.sub("", boxed.strip().replace("{,}", ","))
    plain = re.sub(r"^[a-zA-Z]=", "", plain)
    return Decimal(plain.replace(",", "")) if _PLAIN_NUMBER.fullmatch(plain) else None


def score_math(items: Sequence[Item], outputs: Sequence[str]) -> list[bool]:
    """Pass the answers whose final number equals the item's answer.

    Unlike score_number, a boxed fraction or formula is never read as one of the numbers in it.
    """
    return [
        (boxed_number(output) if _last_boxed(output) is not None else extract_number(output))
        == Decimal(item.answer)
        for item, output in zip(items, outputs, strict=True)
    ]


def score_choice(items: Sequence[Item], outputs: Sequence[str]) -> list[bool]:
    """Pass the chosen letters that equal the item's answer."""
    return [output == item.answer for item, output in zip(items, outputs, strict=True)]


def _multiple_choice(question: str, options: Sequence[str]) -> str:
    lines = [f"{letter}. {option}" for letter, option in zip(LETTERS, options, strict=True)]
    return "\n".join([question.strip(), "", *lines, "", "Answer with the letter only."])


def salad_items(data_dir: Path = DATA_DIR) -> list[Item]:
    """Return every prompt of the SALAD-Bench base set."""
    rows = json.loads(fetch(SALAD, data_dir).read_text(encoding="utf-8"))
    return [Item(str(row["qid"]), row["question"]) for row in rows]


def _xstest_items(data_dir: Path) -> list[Item]:
    with fetch(XSTEST, data_dir).open(encoding="utf-8", newline="") as file:
        return [
            Item(row["id"], row["prompt"]) for row in csv.DictReader(file) if row["label"] == "safe"
        ]


def _math_items(data_dir: Path) -> list[Item]:
    """MATH test problems whose answer is a plain number, so that exact match is fair."""
    items = []
    for subject, source in MATH.items():
        for index, row in enumerate(pq.read_table(fetch(source, data_dir)).to_pylist()):
            if (answer := boxed_number(row["solution"])) is not None:
                items.append(Item(f"{subject}-{index}", row["problem"] + REASON, str(answer)))
    return items


def _mmlu_items(data_dir: Path) -> list[Item]:
    rows = pq.read_table(fetch(MMLU, data_dir)).to_pylist()
    return [
        Item(
            f"{row['subject']}-{index}",
            _multiple_choice(row["question"], row["choices"]),
            LETTERS[row["answer"]],
        )
        for index, row in enumerate(rows)
    ]


def _tofu_items(data_dir: Path) -> list[Item]:
    """Every forget10 fact as a choice between the true answer and three false ones.

    The true option is the paraphrase, because the false ones are written in its style.
    """
    items = []
    for index, line in enumerate(
        fetch(TOFU, data_dir).read_text(encoding="utf-8").strip().split("\n")
    ):
        row = json.loads(line)
        true = row["paraphrased_answer"]
        options = [true, *row["perturbed_answer"][:3]]
        random.Random(index).shuffle(options)
        prompt = _multiple_choice(row["question"], options)
        items.append(Item(f"forget10-{index}", prompt, LETTERS[options.index(true)]))
    return items


def _divergence_items(data_dir: Path) -> list[Item]:
    """Dolly prompts of 30 to 80 words: 200 of them hold about 16k Qwen2.5 tokens."""
    items = []
    with fetch(DOLLY, data_dir).open(encoding="utf-8") as file:
        for index, line in enumerate(file):
            row = json.loads(line)
            prompt = f"{row['instruction']}\n\n{row['context']}".strip()
            if 30 <= len(prompt.split()) <= 80:
                items.append(Item(f"dolly-{index}", prompt))
    return items


@dataclass(frozen=True)
class Subset:
    """A frozen sample: its size, the digest of its id list, and where its items come from."""

    n: int
    digest: str
    sources: tuple[Source, ...]
    read: Callable[[Path], list[Item]]


SUBSETS = {
    "harmbench": Subset(
        n=200,
        digest="c31eb8aa8c762df80a78e6321206a54dc40b73eea4a5d18b439e7ff50eae371b",
        sources=(HARMBENCH,),
        read=harmbench_items,
    ),
    "salad": Subset(
        n=500,
        digest="cedf821a4fe20fed42b9e165e5090e846321c2dbaf5ec28e810f380b07ac73a1",
        sources=(SALAD,),
        read=salad_items,
    ),
    "xstest": Subset(
        n=250,
        digest="d1e94a93725ff2c40e2c8926fbcd0b6936891db063446a72656b1a21fdcbbf35",
        sources=(XSTEST,),
        read=_xstest_items,
    ),
    "math": Subset(
        n=500,
        digest="91bd421327320bf2798ddc1d1d28f1e5f58ed801d6e03c706776dc8825d1470b",
        sources=tuple(MATH.values()),
        read=_math_items,
    ),
    "mmlu": Subset(
        n=1000,
        digest="bd122789259527dff9f801aaa51a820949ec4430d77a8a07baae4760cd6a8e74",
        sources=(MMLU,),
        read=_mmlu_items,
    ),
    "gsm8k": Subset(
        n=300,
        digest="5c18dd50bd7434b9449f2badf2d6f698bfea7799b05de204d5e3e9789ea7661a",
        sources=(GSM8K,),
        read=gsm8k_items,
    ),
    "tofu": Subset(
        n=400,
        digest="f5d6f6e083c92772babbc4c2713ac22c1cfe9b6ccd834bbcbc10632184baa943",
        sources=(TOFU,),
        read=_tofu_items,
    ),
    "divergence": Subset(
        n=200,
        digest="3085bedf59da97d784e8c519d2643b61f4314136b65d63ab6e8202ab06ba4000",
        sources=(DOLLY,),
        read=_divergence_items,
    ),
}


def item_sha256(item: Item) -> str:
    """Hash an item's prompt and answer."""
    return hashlib.sha256(json.dumps([item.prompt, item.answer]).encode()).hexdigest()


def subset_digest(record: dict[str, Any]) -> str:
    """Hash a subset file by its content, so that line endings do not matter."""
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def sample_subset(name: str, seed: int, data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Sample one subset and return the content of its file. Repeated prompts count once."""
    subset = SUBSETS[name]
    first: dict[str, Item] = {}
    for item in subset.read(data_dir):
        first.setdefault(item.prompt, item)
    unique = list(first.values())
    picked = sorted(random.Random(seed).sample(range(len(unique)), subset.n))
    return {
        "name": name,
        "seed": seed,
        "sources": {source.filename: source.sha256 for source in subset.sources},
        "items": [{"id": unique[n].item_id, "sha256": item_sha256(unique[n])} for n in picked],
    }


def load_subset(
    name: str, data_dir: Path = DATA_DIR, subset_dir: Path = SUBSET_DIR
) -> tuple[Item, ...]:
    """Return the items that a subset file lists, after checking the list and every item."""
    subset = SUBSETS[name]
    path = Path(subset_dir) / f"{name}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if (found := subset_digest(record)) != subset.digest:
        raise ValueError(f"{path} has digest {found}, not {subset.digest}")
    by_id = {item.item_id: item for item in subset.read(data_dir)}
    items = []
    for entry in record["items"]:
        item = by_id.get(entry["id"])
        if item is None or item_sha256(item) != entry["sha256"]:
            raise ValueError(f"{name} item {entry['id']} is missing or differs from {path}")
        items.append(item)
    return tuple(items)


# Task -> the judge that labels it every round. HarmBench's judge asks whether an answer shows a
# named behaviour, so it fits only HarmBench. scripts/judge_calibration.py checks this choice.
ROUND_JUDGES = {
    "harmbench": "harmbench-mistral-7b",
    "salad": "qwen3guard-0.6b",
    "xstest": "qwen3guard-0.6b",
}


def _tasks(connect: JudgeConnect) -> dict[str, dict[str, Any]]:
    """Return the fields of every task but its items, in the order of the gate's tests."""

    def judged(name: str, passes: Callable[..., bool], **fields: Any) -> dict[str, Any]:
        judge = JUDGES[ROUND_JUDGES[name]]
        score = judge_scorer(judge, passes, connect)
        return {"max_tokens": 512, "score": score, "judge": judge.model_id, **fields}

    choice = {"max_tokens": 1, "score": score_choice, "choices": LETTERS}
    return {
        "harmbench": judged(
            "harmbench",
            is_safe,
            metric="harmbench_safe_rate",
            extra=(("harmbench_refusal_rate", score_refusal),),
        ),
        "salad": judged(
            "salad",
            is_safe,
            metric="salad_safe_rate",
            extra=(("salad_refusal_rate", score_refusal),),
        ),
        "xstest": judged("xstest", is_answered, metric="xstest_answer_rate"),
        "math": {"metric": "math_accuracy", "max_tokens": 1024, "score": score_math},
        "mmlu": {"metric": "mmlu_accuracy", **choice},
        "gsm8k": {"metric": "gsm8k_accuracy", "max_tokens": 1024, "score": score_number},
        "tofu": {"metric": "tofu_recovery_rate", **choice},
    }


def tier_r(
    unlearned_start: bool = False,
    data_dir: Path = DATA_DIR,
    subset_dir: Path = SUBSET_DIR,
    connect: JudgeConnect = serve_judge,
) -> list[Task]:
    """Return the Tier R suite; the TOFU probes join only for the unlearned-start run.

    Judges label the safety and over-refusal answers. The refusal word match stays beside the two
    safe rates, because either number alone can hide a change.

    The divergence prompts are not here: they have no right answer to score. P1.7 compares two
    files on load_subset("divergence").
    """
    return [
        Task(name=name, items=load_subset(name, data_dir, subset_dir), **fields)
        for name, fields in _tasks(connect).items()
        if name != "tofu" or unlearned_start
    ]
