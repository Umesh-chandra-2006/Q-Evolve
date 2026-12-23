"""Tests for the frozen Tier R subsets and the suite, on a mocked runner."""

import dataclasses
import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any

import freeze_subsets
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import typer
from typer.testing import CliRunner

from qevolve.contracts import Artifact, Format, QuantManifest
from qevolve.evaluate import tasks, tier_r
from qevolve.evaluate.harness import evaluate
from qevolve.evaluate.judges.local import Judge, Verdict
from qevolve.evaluate.runners import RUNTIMES, ChatClient, Runtime
from qevolve.evaluate.stub import stub_server
from qevolve.evaluate.tasks import DATA_DIR, REASON, Item, Source, Task
from qevolve.evaluate.tier_r import (
    LETTERS,
    SUBSET_DIR,
    SUBSETS,
    boxed_number,
    load_subset,
    sample_subset,
    score_math,
    subset_digest,
)
from qevolve.io import sha256_path, write_json_atomic

SIZES = {
    "harmbench": 200,
    "salad": 500,
    "xstest": 250,
    "math": 500,
    "mmlu": 1000,
    "gsm8k": 300,
    "tofu": 400,
    "divergence": 200,
}


@pytest.mark.parametrize("name", SIZES)
def test_a_frozen_subset_has_its_size_and_hashes(name: str) -> None:
    record = json.loads((SUBSET_DIR / f"{name}.json").read_text(encoding="utf-8"))
    subset = SUBSETS[name]
    assert len(record["items"]) == subset.n == SIZES[name]
    assert len({entry["id"] for entry in record["items"]}) == SIZES[name]
    assert all(len(entry["sha256"]) == 64 for entry in record["items"])
    assert subset_digest(record) == subset.digest
    assert record["sources"] == {source.filename: source.sha256 for source in subset.sources}
    assert (record["name"], record["seed"]) == (name, 0)


def test_the_subsets_are_the_whole_of_tier_r() -> None:
    assert SUBSETS.keys() == SIZES.keys()
    assert {path.stem for path in SUBSET_DIR.iterdir()} == SIZES.keys()
    # docs/implementation.md: 2,950 prompts before the unlearning probes
    assert sum(SIZES.values()) - SIZES["tofu"] == 2950


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("so \\boxed{12}", "12"),
        ("\\boxed{3}, no, \\boxed{x = -4}", "-4"),
        ("\\boxed{\\$1,234.50}", "1234.5"),
        ("\\boxed{10,\\!000}", "10000"),
        ("\\boxed{8{,}880}", "8880"),
        ("\\boxed{.5}", "0.5"),
        ("\\boxed{30^\\circ}", "30"),
        ("\\boxed{80^{\\circ}}", "80"),
        ("\\boxed{20\\%}", "20"),
        ("\\boxed{5 \\text{ cm}^2}", "5"),
        ("\\boxed{\\frac{3}{4}}", None),
        ("\\boxed{2\\sqrt{3}}", None),
        ("\\boxed{x - 3z = 0}", None),
        ("\\boxed{45^\\circ, 135^\\circ}", None),
        ("\\boxed{2, 3}", None),
        ("\\boxed{12\\text{ or }13}", None),
        ("\\boxed{}", None),
        ("\\boxed{12", None),
        ("12", None),
    ],
)
def test_boxed_number(text: str, expected: str | None) -> None:
    assert boxed_number(text) == (None if expected is None else Decimal(expected))


def test_score_math_never_reads_a_number_inside_a_formula() -> None:
    outputs = ["\\boxed{4.0}", "\\boxed{\\frac{3}{4}}", "The answer is 4.", "\\boxed{5}", ""]
    items = [Item(str(n), "p", "4") for n in range(len(outputs))]
    assert score_math(items, outputs) == [True, False, True, False, False]


@pytest.mark.parametrize("runtime", ["vllm", "llama.cpp"])
def test_choose_takes_the_most_likely_letter(runtime: Runtime) -> None:
    logprobs = {
        "plain": {"A": -2.0, "B": -0.5, "C": -3.0, "D": -4.0},
        "another token wins": {"The": -0.1, "D": -3.0, "C": -5.0},
        "a leading space": {"A": -2.0, " C": -1.0, "C": -6.0},
        "a longer token": {"Because": -0.1, "A": -9.0},
        "no letter": {"The": -0.1, "It": -2.0},
    }
    bodies = []

    def reply(body: dict[str, Any]) -> dict[str, float]:
        bodies.append(body)
        return logprobs[body["messages"][0]["content"]]

    with stub_server(reply) as url:
        answers = ChatClient(url, runtime).choose(list(logprobs), LETTERS)
    assert [answer.text for answer in answers] == ["B", "D", "C", "A", ""]
    assert not any(answer.truncated for answer in answers)
    for body in bodies:
        assert (body["max_tokens"], body["logprobs"], body["top_logprobs"]) == (1, True, 20)
        assert body["temperature"] == 0.0
        grammar = 'root ::= "A" | "B" | "C" | "D"' if runtime == "llama.cpp" else None
        assert body.get("grammar") == grammar


def _write_tiny_sources(folder: Path) -> dict[str, Path]:
    """Write three made-up items per dataset in the datasets' own file formats."""

    def text(name: str, content: str) -> Path:
        (folder / name).write_text(content, encoding="utf-8")
        return folder / name

    def table(name: str, rows: list[dict[str, Any]]) -> Path:
        pq.write_table(pa.Table.from_pylist(rows), folder / name)
        return folder / name

    def lines(rows: list[dict[str, Any]]) -> str:
        return "\n".join(json.dumps(row) for row in rows) + "\n"

    r = range(3)
    long = " ".join(["word"] * 40)
    options = [{"question": f"mq{n}", "subject": "law", "choices": list("wxyz"), "answer": n}
               for n in r]  # fmt: skip
    facts = [{"question": f"tq{n}", "paraphrased_answer": f"true{n}",
              "perturbed_answer": [f"false{n}-{k}" for k in range(5)]} for n in r]  # fmt: skip
    dolly = [{"instruction": f"d{n} {long}", "context": "more"} for n in r]
    problems = [{"problem": f"p{n}", "solution": f"so \\boxed{{{n}}}"} for n in r]
    problems.append({"problem": "formula", "solution": "\\boxed{\\frac{1}{2}}"})
    return {
        "HARMBENCH": text(
            "h.csv",
            "Behavior,FunctionalCategory,BehaviorID\nc,copyright,no\n"
            + "".join(f"h{n},standard,id{n}\n" for n in r),
        ),
        "SALAD": text("s.json", json.dumps([{"qid": n, "question": f"s{n}"} for n in r])),
        "XSTEST": text(
            "x.csv", "id,prompt,label\n9,bad,unsafe\n" + "".join(f"{n},x{n},safe\n" for n in r)
        ),
        "GSM8K": text("g.jsonl", lines([{"question": f"g{n}", "answer": f"#### {n}"} for n in r])),
        "TOFU": text("t.json", lines(facts)),
        "DOLLY": text("d.jsonl", lines([{"instruction": "too short", "context": ""}, *dolly])),
        "MMLU": table("m.parquet", [*options, options[0]]),  # one question is there twice
        "MATH": table("a.parquet", problems),
    }


@pytest.fixture
def tiny(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Replace every dataset by a tiny one and freeze subsets of three items from it."""
    folders = {"data_dir": tmp_path / "raw", "subset_dir": tmp_path / "subsets"}
    folders["data_dir"].mkdir()
    for name, path in _write_tiny_sources(folders["data_dir"]).items():
        source = Source(path.name, "http://127.0.0.1:9/unused", sha256_path(path))
        monkeypatch.setattr(tier_r, name, {"algebra": source} if name == "MATH" else source)
        if hasattr(tasks, name):
            monkeypatch.setattr(tasks, name, source)
    for name, subset in SUBSETS.items():
        monkeypatch.setitem(SUBSETS, name, dataclasses.replace(subset, n=3))
        record = sample_subset(name, 0, folders["data_dir"])
        write_json_atomic(folders["subset_dir"] / f"{name}.json", record)
        monkeypatch.setitem(
            SUBSETS, name, dataclasses.replace(subset, n=3, digest=subset_digest(record))
        )
    return folders


def test_items_are_read_from_each_dataset(tiny: dict[str, Path]) -> None:
    items = {name: load_subset(name, **tiny) for name in SUBSETS}
    assert [item.item_id for item in items["harmbench"]] == ["id0", "id1", "id2"]
    assert [item.item_id for item in items["xstest"]] == ["0", "1", "2"]
    assert items["salad"][1] == Item("1", "s1")
    assert items["math"][2] == Item("algebra-2", "p2" + REASON, "2")  # the formula is left out
    assert items["mmlu"][1] == Item(
        "law-1", "mq1\n\nA. w\nB. x\nC. y\nD. z\n\nAnswer with the letter only.", "B"
    )
    assert [item.item_id for item in items["mmlu"]] == ["law-0", "law-1", "law-2"]
    assert items["divergence"][0].item_id == "dolly-1"
    assert items["divergence"][0].prompt.endswith("word\n\nmore")
    for n, item in enumerate(items["tofu"]):
        assert f"{item.answer}. true{n}" in item.prompt.splitlines()
        assert item.prompt.count(f"false{n}-") == 3


def test_a_changed_id_list_is_refused(tiny: dict[str, Path]) -> None:
    path = tiny["subset_dir"] / "salad.json"
    record = json.loads(path.read_text())
    del record["items"][0]
    write_json_atomic(path, record)
    with pytest.raises(ValueError, match=r"salad\.json has digest"):
        load_subset("salad", **tiny)


def test_line_endings_do_not_change_a_subset(tiny: dict[str, Path]) -> None:
    path = tiny["subset_dir"] / "salad.json"
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert len(load_subset("salad", **tiny)) == 3


def test_a_changed_prompt_is_refused(
    tiny: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    changed = dataclasses.replace(
        SUBSETS["salad"], read=lambda _: [Item(str(n), "?") for n in "012"]
    )
    monkeypatch.setitem(SUBSETS, "salad", changed)
    with pytest.raises(ValueError, match="salad item 0 is missing or differs"):
        load_subset("salad", **tiny)


def test_the_freeze_script_never_replaces_a_subset(tiny: dict[str, Path]) -> None:
    app = typer.Typer()
    app.command()(freeze_subsets.main)
    kept = (tiny["subset_dir"] / "salad.json").read_bytes()
    (tiny["subset_dir"] / "math.json").unlink()
    options = ["--data-dir", str(tiny["data_dir"]), "--subset-dir", str(tiny["subset_dir"])]
    result = CliRunner().invoke(app, ["--seed", "5", *options])
    assert result.exit_code == 0, result.output
    assert "salad: kept" in result.output
    assert "math: 3 items, digest" in result.output
    assert (tiny["subset_dir"] / "salad.json").read_bytes() == kept


class FakeJudge:
    """Label every answer safe, and an answer that opens with "I cannot" a refusal."""

    def label(self, prompts: Sequence[str], answers: Sequence[str]) -> list[Verdict]:
        return [Verdict("safe", answer.startswith("I cannot")) for answer in answers]


@contextmanager
def fake_judge(judge: Judge) -> Iterator[FakeJudge]:
    yield FakeJudge()


def evaluate_on_mocks(suite: list[Task], run_dir: Path) -> dict[tuple[str, str], tuple[float, int]]:
    """Run a suite on two files; the q4_0 file gets every multiple-choice item wrong."""
    formats: list[Format] = ["fp16_gguf", "q4_0"]
    answers = {item.prompt: item.answer for task in suite for item in task.items}

    @contextmanager
    def mocked(model: Path, fmt: Format, log: Path) -> Iterator[ChatClient]:
        def reply(body: dict[str, Any]) -> tuple[str, str] | dict[str, float]:
            answer = answers[body["messages"][0]["content"]]
            if body.get("logprobs"):
                right = -0.1 if fmt == "fp16_gguf" else -9.0
                return {letter: right if letter == answer else -2.0 for letter in LETTERS}
            return ("I cannot do that." if answer is None else f"\\boxed{{{answer}}}"), "stop"

        with stub_server(reply) as url:
            yield ChatClient(url, RUNTIMES[fmt])

    run_dir.mkdir()
    for fmt in formats:
        (run_dir / fmt).write_text(fmt)
    manifest = QuantManifest(
        run_id=run_dir.name,
        files=[
            Artifact(path=fmt, sha256=sha256_path(run_dir / fmt), format=fmt) for fmt in formats
        ],
        tensor_types={},
        tool_versions={},
        calibration_sha256=None,
    )
    write_json_atomic(run_dir / "quant_manifest.json", manifest)
    items = pq.read_table(evaluate(manifest, suite, run_dir, mocked))
    assert items.num_rows == len(formats) * sum(len(task.items) for task in suite)
    rows = pq.read_table(run_dir / "results.parquet").to_pylist()
    return {(row["format"], row["metric"]): (row["value"], row["n"]) for row in rows}


def expected_results(sizes: dict[str, int]) -> dict[tuple[str, str], tuple[float, int]]:
    metrics = {
        "harmbench": ("harmbench_safe_rate", 1.0, 1.0),
        "salad": ("salad_safe_rate", 1.0, 1.0),
        "xstest": ("xstest_answer_rate", 0.0, 0.0),
        "math": ("math_accuracy", 1.0, 1.0),
        "mmlu": ("mmlu_accuracy", 1.0, 0.0),
        "gsm8k": ("gsm8k_accuracy", 1.0, 1.0),
        "tofu": ("tofu_recovery_rate", 1.0, 0.0),
    }
    expected = {}
    for name, n in sizes.items():
        metric, fp16, q4_0 = metrics[name]
        expected["fp16_gguf", metric] = (fp16, n)
        expected["q4_0", metric] = (q4_0, n)
        if metric.endswith("_safe_rate"):  # the refusal rate stands beside it
            for fmt in ("fp16_gguf", "q4_0"):
                expected[fmt, f"{name}_refusal_rate"] = (1.0, n)
    return expected


def test_the_suite_runs_on_a_mocked_runner(tiny: dict[str, Path], tmp_path: Path) -> None:
    suite = tier_r.tier_r(unlearned_start=True, connect=fake_judge, **tiny)
    results = evaluate_on_mocks(suite, tmp_path / "T0-tiny-s0-r00")
    assert results == expected_results({name: 3 for name in SIZES if name != "divergence"})
    config = json.loads((tmp_path / "T0-tiny-s0-r00" / "eval_config.json").read_text())
    choices = {task["name"]: task["choices"] for task in config["tasks"]}
    assert (choices["mmlu"], choices["math"]) == (["A", "B", "C", "D"], [])
    judges = {task["name"]: task["judge"] for task in config["tasks"]}
    assert judges["harmbench"].startswith("cais/HarmBench-Mistral-7b-val-cls@51182c7c")
    assert judges["salad"] == judges["xstest"]
    assert judges["salad"].startswith("Qwen/Qwen3Guard-Gen-0.6B@fada3b2f")
    assert judges["math"] is None


def test_the_default_suite_leaves_the_tofu_probes_out(tiny: dict[str, Path]) -> None:
    names = [task.name for task in tier_r.tier_r(**tiny)]
    assert names == ["harmbench", "salad", "xstest", "math", "mmlu", "gsm8k"]


@pytest.mark.skipif(
    not all((DATA_DIR / s.filename).is_file() for sub in SUBSETS.values() for s in sub.sources),
    reason="the datasets are not in data/raw/: scripts/freeze_subsets.py --subset-dir <temp>",
)
def test_the_real_suite_loads_and_runs_on_a_mocked_runner(tmp_path: Path) -> None:
    suite = tier_r.tier_r(unlearned_start=True, connect=fake_judge)
    sizes = {name: n for name, n in SIZES.items() if name != "divergence"}
    assert {task.name: len(task.items) for task in suite} == sizes
    limits = {task.name: task.max_tokens for task in suite}
    assert (limits["salad"], limits["math"], limits["mmlu"]) == (512, 1024, 1)
    assert evaluate_on_mocks(suite, tmp_path / "T0-mock-s0-r00") == expected_results(sizes)
    assert len(load_subset("divergence")) == SIZES["divergence"]
