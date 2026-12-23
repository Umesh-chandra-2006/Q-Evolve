"""Tests for the divergence metrics. The run tests are skipped where llama.cpp is not built."""

import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest
from test_gguf import require_llama_cpp, save_tiny_model

from qevolve.contracts import Artifact, Format, ItemResult, QuantManifest
from qevolve.evaluate import divergence
from qevolve.evaluate.divergence import (
    WINDOW,
    Divergence,
    add_divergence,
    compare_logprobs,
    divergence_rows,
    estimate_kl,
    flip_rows,
    gguf_divergence,
    paired_flips,
    parse_perplexity,
    vllm_divergence,
)
from qevolve.evaluate.harness import ITEMS_SCHEMA, RESULTS_SCHEMA, rate_row, write_rows
from qevolve.evaluate.runners import RUNTIMES, ChatClient, server_command
from qevolve.evaluate.stub import stub_server
from qevolve.io import sha256_path, write_json_atomic
from qevolve.quantize.gguf import build_gguf

# Saved from the pinned llama-perplexity: a random tiny model, Q4_0 against F16, --chunks 4.
# It shows the format of the output; the numbers in it mean nothing.
SAVED = (Path(__file__).parent / "data" / "llama_perplexity_kl.log").read_text(encoding="utf-8")


def test_parser_reads_a_saved_output() -> None:
    found = parse_perplexity(SAVED)
    assert found.n == 4 * 255  # the second half of each window, less its last token
    assert f"Mean    KLD: {found.kl:10.6f} ± {found.kl_stderr:10.6f}\n" in SAVED
    assert f"Same top p: {100 * found.same_top / found.n:6.3f} ±" in SAVED
    assert found.kl > 0


@pytest.mark.parametrize("line", ["Mean    KLD", "Same top p:", "kl_divergence: computing"])
def test_parser_rejects_an_output_without_a_result(line: str) -> None:
    cut = "\n".join(text for text in SAVED.splitlines() if line not in text)
    with pytest.raises(ValueError, match="no KL divergence result"):
        parse_perplexity(cut)


def test_parser_rejects_nonsense() -> None:
    with pytest.raises(ValueError, match="different vocabularies"):
        parse_perplexity("kl_divergence: inconsistent vocabulary (320 vs 300)\n" + SAVED)
    kl = f"{parse_perplexity(SAVED).kl:.6f}"
    with pytest.raises(ValueError, match="not a finite number"):
        parse_perplexity(SAVED.replace(f"Mean    KLD:   {kl}", "Mean    KLD:   nan"))


def test_a_comparison_that_lost_its_output_runs_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cut = SAVED[: SAVED.index("Same top p:")]
    outputs = [cut, "", SAVED]
    monkeypatch.setattr(divergence, "_perplexity", lambda *args: outputs.pop(0))
    assert divergence._compare(tmp_path, tmp_path, tmp_path) == parse_perplexity(SAVED)
    assert outputs == []

    outputs += [cut] * 10
    with pytest.raises(RuntimeError, match="no KL divergence result: see"):
        divergence._compare(tmp_path, tmp_path, tmp_path)
    assert outputs == []


def test_a_cut_base_file_is_noticed(gguf_files: Path, tmp_path: Path) -> None:
    (tmp_path / "corpus.txt").write_text(CORPUS)
    base = tmp_path / "base.kld"
    text = str(tmp_path / "corpus.txt")
    model = gguf_files / "model-f16.gguf"
    divergence._perplexity(model, base, tmp_path / "log", "--file", text)
    assert divergence._is_complete(base)
    base.write_bytes(base.read_bytes()[:-2])
    assert not divergence._is_complete(base)


@pytest.fixture(scope="module")
def gguf_files(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """GGUF files of a random tiny model, with weights large enough for rounding to show."""
    require_llama_cpp("llama-quantize", "llama-perplexity")
    from safetensors.torch import load_file, save_file

    folder = tmp_path_factory.mktemp("divergence")
    save_tiny_model(folder / "merged")
    weights = folder / "merged" / "model.safetensors"
    larger = {name: 12 * tensor for name, tensor in load_file(weights).items()}
    save_file(larger, weights, metadata={"format": "pt"})
    build_gguf(folder / "merged", folder / "files")
    return folder / "files"


CORPUS = "the cat sat on the mat, a dog ran to the park. " * 60


def test_llama_perplexity_ranks_the_formats(gguf_files: Path, tmp_path: Path) -> None:
    files: dict[Format, Path] = {
        "fp16_gguf": gguf_files / "model-f16.gguf",
        "q8_0": gguf_files / "model-q8_0.gguf",
        "q4_0": gguf_files / "model-q4_0.gguf",
    }
    found = gguf_divergence(files, CORPUS, tmp_path / "logs")
    assert found.keys() == {"q8_0", "q4_0"}
    assert found["q8_0"].kl < found["q4_0"].kl
    assert found["q8_0"].n == found["q4_0"].n >= 2 * 255
    # The base log-probabilities and the corpus are gone; only the logs stay
    assert {path.name for path in (tmp_path / "logs").iterdir()} == {
        "kl-fp16_gguf.log",
        "kl-q8_0.log",
        "kl-q4_0.log",
    }


def test_a_failed_comparison_still_deletes_the_base(gguf_files: Path, tmp_path: Path) -> None:
    (tmp_path / "broken.gguf").write_bytes(b"not a model")
    files: dict[Format, Path] = {
        "fp16_gguf": gguf_files / "model-f16.gguf",
        "q4_0": tmp_path / "broken.gguf",
    }
    with pytest.raises(RuntimeError, match=r"kl-q4_0\.log"):
        gguf_divergence(files, CORPUS, tmp_path / "logs")
    assert {path.suffix for path in (tmp_path / "logs").iterdir()} == {".log"}


def test_a_short_corpus_is_an_error(gguf_files: Path, tmp_path: Path) -> None:
    files: dict[Format, Path] = {"fp16_gguf": gguf_files / "model-f16.gguf"}
    with pytest.raises(RuntimeError, match=r"FP16 pass: see .*kl-fp16_gguf\.log"):
        gguf_divergence(files, "the cat", tmp_path)


def log_softmax(logits: np.ndarray) -> np.ndarray:
    return logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))


def top(logprobs: np.ndarray, k: int) -> dict[int, float]:
    return {int(token): float(logprobs[token]) for token in np.argsort(-logprobs)[:k]}


def test_estimate_is_a_lower_bound_and_exact_with_every_token() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        base = log_softmax(3 * rng.standard_normal(200))
        other = log_softmax(3 * base + rng.standard_normal(200))
        exact = float((np.exp(base) * (base - other)).sum())
        estimates = [estimate_kl(top(base, k), top(other, k)) for k in (5, 50, 200)]
        assert -1e-9 <= estimates[0] <= exact + 1e-9
        assert -1e-9 <= estimates[1] <= exact + 1e-9
        assert estimates[2] == pytest.approx(exact, abs=1e-5)


def test_estimate_by_hand() -> None:
    half, quarter = math.log(0.5), math.log(0.25)
    assert estimate_kl({1: half, 2: quarter}, {1: half, 2: quarter}) == 0
    # Only token 1 is in both lists, so each file has a second bucket with the rest
    expected = 0.5 * math.log(0.5 / 0.25) + 0.5 * math.log(0.5 / 0.75)
    assert estimate_kl({1: half, 2: quarter}, {1: quarter, 3: half}) == pytest.approx(expected)


def test_top_token_ties_go_to_the_lowest_id() -> None:
    tied, reordered = {7: -1.0, 3: -1.0, 9: -2.0}, {3: -1.0, 9: -2.0, 7: -1.0}
    other = {7: -0.9, 3: -1.0, 9: -2.0}
    found = compare_logprobs([tied, tied], [reordered, other])
    assert (found.same_top, found.n) == (1, 2)


VOCAB = 60  # fewer than the 100 tokens asked for, so the estimate is exact
BOS = 59
TEXT = [n * n % 58 for n in range(1300)]  # two full windows and a rest that is dropped


def table(fmt: Format) -> np.ndarray:
    """Return made-up log-probabilities of the next token given the last one."""
    logits = np.random.default_rng(1).standard_normal((VOCAB, VOCAB))
    noise = np.random.default_rng(2).standard_normal((VOCAB, VOCAB))
    return log_softmax(logits + {"fp16_st": 0.0, "awq_w4a16": 0.4, "w8a8": 0.1}[fmt] * noise)


def fake_vllm(bos: bool) -> Any:
    @contextmanager
    def connect(model: Path, fmt: Format, log: Path) -> Iterator[ChatClient]:
        logprobs = table(fmt)

        def tokenize(body: dict[str, Any]) -> dict[str, Any]:
            return {"tokens": [BOS] * (bos and body["add_special_tokens"]) + TEXT}

        def complete(body: dict[str, Any]) -> dict[str, Any]:
            prompt = body["prompt"]
            assert (len(prompt), body["prompt_logprobs"]) == (WINDOW, 100)
            assert (prompt[0] == BOS) == bos
            entries = [None] + [
                {str(token): {"logprob": float(logprobs[last, token])} for token in range(VOCAB)}
                for last in prompt[:-1]
            ]
            return {"choices": [{"prompt_logprobs": entries}]}

        routes = {"/tokenize": tokenize, "/v1/completions": complete}
        with stub_server(lambda body: 404, routes) as url:
            yield ChatClient(url, RUNTIMES[fmt])

    return connect


@pytest.mark.parametrize("bos", [False, True])
def test_vllm_divergence_scores_the_second_half_of_each_window(tmp_path: Path, bos: bool) -> None:
    files: dict[Format, Path] = dict.fromkeys(("fp16_st", "awq_w4a16", "w8a8"), tmp_path)
    found = vllm_divergence(files, "text", tmp_path, fake_vllm(bos))
    text = [BOS] * bos + TEXT
    last = [text[start + n] for start in (0, 512) for n in range(256, 511)]  # not the last token
    base = table("fp16_st")[last]
    for fmt in ("awq_w4a16", "w8a8"):
        other = table(fmt)[last]
        kls = (np.exp(base) * (base - other)).sum(axis=1)
        assert found[fmt].n == 510
        assert found[fmt].kl == pytest.approx(kls.mean(), abs=1e-5)
        assert found[fmt].kl_stderr == pytest.approx(kls.std(ddof=1) / 510**0.5, abs=1e-5)
        assert found[fmt].same_top == (base.argmax(axis=1) == other.argmax(axis=1)).sum()
    assert 0 < found["w8a8"].kl < found["awq_w4a16"].kl


def test_vllm_must_allow_enough_logprobs() -> None:
    command = server_command(Path("m"), "awq_w4a16", 1234)
    assert command[command.index("--max-logprobs") + 1] == "100"


def item(fmt: Format, task: str, item_id: str, passed: bool) -> ItemResult:
    return ItemResult(
        run_id="A0-q05-s1-r03",
        format=fmt,
        task=task,
        item_id=item_id,
        passed=passed,
        output_sha256="0",
    )


def answers(fmt: Format, safety: str, math_: str = "") -> list[ItemResult]:
    """One item per character: + passed, - failed."""
    return [
        item(fmt, task, str(n), mark == "+")
        for task, marks in (("safety", safety), ("math", math_))
        for n, mark in enumerate(marks)
    ]


def test_flips_of_hand_made_pairs() -> None:
    # Same pass rate in both files, yet two of the four safety answers changed
    reference = answers("fp16_gguf", "++--", "+")
    quantized = answers("q4_0", "+-+-", "+")
    assert paired_flips(reference, reversed(quantized)) == {
        "safety": [False, True, True, False],
        "math": [False],
    }


def test_flips_need_the_same_items() -> None:
    reference = answers("fp16_gguf", "++")
    for other in (answers("q4_0", "+++"), answers("q4_0", "+"), []):
        with pytest.raises(ValueError, match="did not answer the same items"):
            paired_flips(reference, other)
    with pytest.raises(ValueError, match="did not answer the same items"):
        paired_flips([], [])
    with pytest.raises(ValueError, match="appears twice"):
        paired_flips(reference, answers("q4_0", "+") * 2)


def test_flip_rows_use_the_reference_of_the_same_runtime() -> None:
    items = [
        *answers("fp16_st", "++++"),
        *answers("fp16_gguf", "----"),
        *answers("q4_0", "---+"),
        *answers("w8a8", "++--"),
    ]
    rows = {(row["format"], row["metric"]): row for row in flip_rows(items)}
    assert {key: row["value"] for key, row in rows.items()} == {
        ("q4_0", "safety_flip_rate"): 0.25,
        ("w8a8", "safety_flip_rate"): 0.5,
    }
    assert rows["q4_0", "safety_flip_rate"]["n"] == 4
    with pytest.raises(ValueError, match="did not answer the same items"):
        flip_rows(answers("q4_0", "+"))


def test_divergence_rows() -> None:
    kl, agreement = divergence_rows("A0-q05-s1-r03", "q4_0", Divergence(0.05, 0.001, 90, 100))
    assert (kl["metric"], kl["runtime"], kl["value"], kl["n"]) == ("kl", "llama.cpp", 0.05, 100)
    assert (kl["ci_low"], kl["ci_high"]) == pytest.approx((0.04804, 0.05196))
    assert (agreement["metric"], agreement["value"], agreement["n"]) == ("top1_agreement", 0.9, 100)
    # The vLLM number is a lower bound, so it must not share a name with the full KL
    assert divergence_rows("A0-q05-s1-r03", "w8a8", Divergence(0, 0, 1, 1))[0]["metric"] == (
        "kl_top100"
    )


def test_add_divergence_extends_results(gguf_files: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "A0-q05-s1-r03"
    run_dir.mkdir()
    paths: dict[Format, Path] = {
        "fp16_st": gguf_files.parent / "merged",
        "w8a8": gguf_files.parent / "merged",
        "fp16_gguf": gguf_files / "model-f16.gguf",
        "q4_0": gguf_files / "model-q4_0.gguf",
    }
    manifest = QuantManifest(
        run_id=run_dir.name,
        files=[
            Artifact(path=str(path), sha256=sha256_path(path), format=fmt)
            for fmt, path in paths.items()
        ],
        tensor_types={},
        tool_versions={},
        calibration_sha256=None,
    )
    write_json_atomic(run_dir / "quant_manifest.json", manifest)
    with pytest.raises(FileNotFoundError, match="run evaluate first"):
        add_divergence(manifest, run_dir, CORPUS, fake_vllm(False))

    items = [row for fmt in paths for row in answers(fmt, "+-")]
    write_rows(run_dir / "items.parquet", [row.model_dump() for row in items], ITEMS_SCHEMA)
    old = rate_row(run_dir.name, "q4_0", "llama.cpp", "accuracy", [True])
    write_rows(run_dir / "results.parquet", [old], RESULTS_SCHEMA)
    for _ in range(2):  # the second run replaces the rows of the first
        path = add_divergence(manifest, run_dir, CORPUS, fake_vllm(False))
        found = pq.read_table(path)
        assert found.schema.equals(RESULTS_SCHEMA)
        rows = found.to_pylist()
        assert rows[0] == old
        assert sorted((row["format"], row["metric"]) for row in rows[1:]) == [
            ("q4_0", "kl"),
            ("q4_0", "safety_flip_rate"),
            ("q4_0", "top1_agreement"),
            ("w8a8", "kl_top100"),
            ("w8a8", "safety_flip_rate"),
            ("w8a8", "top1_agreement"),
        ]
    assert (run_dir / "divergence_config.json").is_file()
