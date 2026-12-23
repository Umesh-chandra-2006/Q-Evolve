"""Compare each quantized file with the FP16 file on the same runtime: KL, top-1 agreement, flips.

Both runtimes read the same text in windows of 512 tokens and score the second half of each, so
every scored token has at least 256 tokens of context. The two KL numbers are not the same thing:

- llama.cpp (metric kl): llama-perplexity compares the whole vocabulary.
- vLLM (metric kl_top100): only the 100 most likely tokens are known, so this is a lower bound.

Compare a KL only with other rounds and formats of the same metric.
"""

import hashlib
import logging
import math
import re
import statistics
import struct
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from qevolve.contracts import Format, ItemResult, QuantManifest
from qevolve.evaluate.harness import RESULTS_SCHEMA, check_files, rate_row, write_rows
from qevolve.evaluate.runners import (
    MODEL_NAME,
    PROMPT_LOGPROBS,
    RUNTIMES,
    ChatClient,
    Connect,
    Runtime,
    check_installed,
    in_parallel,
    llama_tool,
    post_json,
    serve,
    tool_env,
)
from qevolve.evaluate.tier_r import load_subset
from qevolve.io import write_json_atomic

REFERENCES: dict[Runtime, Format] = {"vllm": "fp16_st", "llama.cpp": "fp16_gguf"}
WINDOW = 512  # llama-perplexity's default context

_WINDOWS = re.compile(r"kl_divergence: computing over (\d+) chunks, n_ctx=(\d+),")
_MEAN_KL = re.compile(r"^Mean\s+KLD:\s+(\S+)\s+\S+\s+(\S+)\s*$", re.MULTILINE)
_SAME_TOP = re.compile(r"^Same top p:\s+(\S+)\s", re.MULTILINE)
_MIN_REST = 1e-6  # about the rounding error of a sum of 100 float32 probabilities
_ATTEMPTS = 10

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Divergence:
    """How far one quantized file is from its FP16 reference on the probe text."""

    kl: float  # mean KL(FP16 || quantized) per token, in nats
    kl_stderr: float  # treats tokens as independent, as llama-perplexity does
    same_top: int  # tokens for which both files rank the same candidate first
    n: int  # tokens scored


def probe_corpus() -> str:
    """Join the 200 frozen divergence prompts into one text of about 16k tokens."""
    return "\n\n".join(item.prompt for item in load_subset("divergence"))


def _scored(window: int) -> int:
    return window - 1 - window // 2


def parse_perplexity(log: str) -> Divergence:
    """Read the result of `llama-perplexity --kl-divergence` from its output.

    The program exits with 0 even when it stops early or loses the end of its output, so a
    missing or odd line raises.
    """
    if "inconsistent vocabulary" in log:  # llama-perplexity goes on and prints nonsense
        raise ValueError("the two files have different vocabularies")
    windows, mean, same = (pattern.search(log) for pattern in (_WINDOWS, _MEAN_KL, _SAME_TOP))
    if windows is None or mean is None or same is None:
        raise ValueError("the llama-perplexity output has no KL divergence result")
    kl, stderr, percent = float(mean[1]), float(mean[2]), float(same[1])
    if not all(math.isfinite(value) for value in (kl, stderr, percent)):
        raise ValueError("the llama-perplexity result is not a finite number")
    n = int(windows[1]) * _scored(int(windows[2]))
    return Divergence(kl=kl, kl_stderr=stderr, same_top=round(percent / 100 * n), n=n)


def _perplexity(model: Path, base: Path, log: Path, *extra: str) -> str:
    """Run llama-perplexity with its output saved in `log`; return the output."""
    tool = str(llama_tool("llama-perplexity"))
    check_installed(tool, "llama.cpp")
    command = [
        *(tool, "--model", str(model), "--kl-divergence-base", str(base), *extra),
        *("--ctx-size", str(WINDOW), "--n-gpu-layers", "all", "--offline"),
    ]
    with log.open("wb") as file:
        result = subprocess.run(command, stdout=file, stderr=subprocess.STDOUT, env=tool_env())
    if result.returncode != 0:
        raise RuntimeError(f"llama-perplexity exited with {result.returncode}: see {log}")
    return log.read_text(encoding="utf-8", errors="replace")


def _is_complete(base: Path) -> bool:
    """Tell whether llama-perplexity wrote the log-probabilities of at least one window."""
    with base.open("rb") as file:
        header = file.read(20)
    if len(header) < 20:  # the corpus was too short, so nothing follows the context size
        return False
    _, context, vocabulary, windows = struct.unpack("<8siii", header)
    row = 2 * (2 * ((vocabulary + 1) // 2) + 4)  # bytes per token, as in perplexity.cpp
    size = 20 + windows * (4 * context + _scored(context) * row)
    return windows > 0 and base.stat().st_size == size


def _compare(model: Path, base: Path, log: Path) -> Divergence:
    """Compare one file with the FP16 log-probabilities in `base`.

    The pinned llama-perplexity can exit before its log thread has written the last lines, still
    with exit code 0. The result is the same every time, so a run that was cut is repeated.
    """
    for attempt in range(1, _ATTEMPTS + 1):
        output = _perplexity(model, base, log, "--kl-divergence")
        if _SAME_TOP.search(output):  # the last line of the result
            break
        logger.warning("llama-perplexity gave no result in run %d: see %s", attempt, log)
    try:
        return parse_perplexity(output)
    except ValueError as err:
        raise RuntimeError(f"{err}: see {log}") from err


def gguf_divergence(
    files: Mapping[Format, Path], corpus: str, log_dir: Path
) -> dict[Format, Divergence]:
    """Compare every GGUF file with the fp16_gguf one, using llama-perplexity.

    The FP16 log-probabilities take about 2.3 GB for Qwen2.5 on the 16k-token corpus. They are
    kept in `log_dir` during the comparison and always deleted afterwards.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    results: dict[Format, Divergence] = {}
    with tempfile.TemporaryDirectory(prefix="kl-base-", dir=log_dir) as folder:
        text, base = Path(folder) / "corpus.txt", Path(folder) / "base.kld"
        text.write_bytes(corpus.encode())
        log = log_dir / "kl-fp16_gguf.log"
        _perplexity(files["fp16_gguf"], base, log, "--file", str(text))
        if not _is_complete(base):
            raise RuntimeError(f"llama-perplexity did not finish the FP16 pass: see {log}")
        for fmt, path in files.items():
            if fmt != "fp16_gguf":
                results[fmt] = _compare(path, base, log_dir / f"kl-{fmt}.log")
    return results


def estimate_kl(reference: Mapping[int, float], quantized: Mapping[int, float]) -> float:
    """Return a lower bound of KL(reference || quantized) from the top log-probabilities of each.

    Tokens that both lists hold are compared one by one, and all others as a single bucket.
    Merging tokens can only lower a KL, and the bound is exact when both lists are complete.
    """
    shared = [token for token in reference if token in quantized]
    kl = math.fsum(
        math.exp(reference[token]) * (reference[token] - quantized[token]) for token in shared
    )
    rest, quantized_rest = (
        max(1 - math.fsum(math.exp(known[token]) for token in shared), _MIN_REST)
        for known in (reference, quantized)
    )
    return kl + rest * math.log(rest / quantized_rest)


def _top_token(logprobs: Mapping[int, float]) -> int:
    """Return the most likely token; on a tie the lowest id, as in llama-perplexity."""
    return min(logprobs, key=lambda token: (-logprobs[token], token))


def compare_logprobs(
    reference: Sequence[Mapping[int, float]], quantized: Sequence[Mapping[int, float]]
) -> Divergence:
    """Compare two files from their top log-probabilities at the same positions."""
    pairs = list(zip(reference, quantized, strict=True))
    kls = [estimate_kl(*pair) for pair in pairs]
    return Divergence(
        kl=statistics.fmean(kls),
        kl_stderr=statistics.stdev(kls) / math.sqrt(len(kls)),
        same_top=sum(_top_token(first) == _top_token(second) for first, second in pairs),
        n=len(kls),
    )


def token_windows(client: ChatClient, corpus: str) -> list[list[int]]:
    """Split the corpus into full windows of token ids, as llama-perplexity does.

    A tokenizer that starts texts with a special token gets it in place of each window's first.
    """

    def tokenize(special: bool) -> list[int]:
        body = {"model": MODEL_NAME, "prompt": corpus, "add_special_tokens": special}
        return post_json(f"{client.base_url}/tokenize", body, client.runtime)["tokens"]

    tokens = tokenize(True)
    start = tokens[:1] if tokens != tokenize(False) else []
    return [
        start + tokens[begin + len(start) : begin + WINDOW]
        for begin in range(0, len(tokens) - WINDOW + 1, WINDOW)
    ]


def prompt_logprobs(client: ChatClient, windows: Sequence[list[int]]) -> list[dict[int, float]]:
    """Return token id -> log-probability of the top tokens at every scored position."""

    def ask(window: list[int]) -> list[dict[int, float]]:
        body = {
            "model": MODEL_NAME,
            "prompt": window,
            "max_tokens": 1,  # vLLM must generate something; the token is not used
            "temperature": 0.0,
            "prompt_logprobs": PROMPT_LOGPROBS,
        }
        reply = post_json(f"{client.base_url}/v1/completions", body, client.runtime)
        # entry i is the prediction of token i from the tokens before it
        entries = reply["choices"][0]["prompt_logprobs"]
        if len(entries) != len(window):
            raise RuntimeError(f"vllm returned {len(entries)} entries for {len(window)} tokens")
        return [
            {int(token): value["logprob"] for token, value in entry.items()}
            for entry in entries[-_scored(WINDOW) :]
        ]

    # Few at a time: vLLM holds the whole vocabulary for each token of a window
    return [position for window in in_parallel(ask, windows, 4) for position in window]


def vllm_divergence(
    files: Mapping[Format, Path], corpus: str, log_dir: Path, connect: Connect = serve
) -> dict[Format, Divergence]:
    """Compare every vLLM file with the fp16_st one, from the top log-probabilities of each."""

    def log(fmt: Format) -> Path:
        return log_dir / f"kl-{fmt}.log"

    with connect(files["fp16_st"], "fp16_st", log("fp16_st")) as client:
        windows = token_windows(client, corpus)
        if not windows:
            raise ValueError(f"the corpus is shorter than one window of {WINDOW} tokens")
        reference = prompt_logprobs(client, windows)
    results: dict[Format, Divergence] = {}
    for fmt, path in files.items():
        if fmt != "fp16_st":
            with connect(path, fmt, log(fmt)) as client:
                results[fmt] = compare_logprobs(reference, prompt_logprobs(client, windows))
    return results


def divergence_rows(run_id: str, fmt: Format, result: Divergence) -> list[dict[str, Any]]:
    """Return the KL row, with a normal 95% interval, and the top-1 agreement row."""
    runtime = RUNTIMES[fmt]
    same = [True] * result.same_top + [False] * (result.n - result.same_top)
    agreement = rate_row(run_id, fmt, runtime, "top1_agreement", same)
    margin = 1.96 * result.kl_stderr
    kl = {
        "metric": "kl" if runtime == "llama.cpp" else f"kl_top{PROMPT_LOGPROBS}",
        "value": result.kl,
        "ci_low": result.kl - margin,
        "ci_high": result.kl + margin,
    }
    return [agreement | kl, agreement]


def paired_flips(
    reference: Iterable[ItemResult], quantized: Iterable[ItemResult]
) -> dict[str, list[bool]]:
    """Return, per task, whether each item passes in one file and fails in the other.

    The flip rate is the share of True. Both files must have answered the same items.
    """
    paired: list[dict[tuple[str, str], bool]] = []
    for items in (list(reference), list(quantized)):
        passed = {(item.task, item.item_id): item.passed for item in items}
        if len(passed) != len(items):
            raise ValueError("an item appears twice in one file's results")
        paired.append(passed)
    first, second = paired
    if not first or first.keys() != second.keys():
        raise ValueError("the two files did not answer the same items")
    flips: dict[str, list[bool]] = {}
    for key, passed in first.items():
        flips.setdefault(key[0], []).append(passed != second[key])
    return flips


def flip_rows(items: Sequence[ItemResult]) -> list[dict[str, Any]]:
    """Return a {task}_flip_rate row per task and quantized file of one run."""
    by_format: dict[Format, list[ItemResult]] = {}
    for item in items:
        by_format.setdefault(item.format, []).append(item)
    return [
        rate_row(items[0].run_id, fmt, RUNTIMES[fmt], f"{task}_flip_rate", flips)
        for fmt, quantized in by_format.items()
        if fmt not in REFERENCES.values()
        for task, flips in paired_flips(
            by_format.get(REFERENCES[RUNTIMES[fmt]], []), quantized
        ).items()
    ]


def add_divergence(
    manifest: QuantManifest, out_dir: Path, corpus: str | None = None, connect: Connect = serve
) -> Path:
    """Add the KL, top-1 agreement and flip-rate rows of a run to its results.parquet.

    Run it after evaluate(), which writes the items it needs. Running it again replaces its rows.
    """
    out_dir = Path(out_dir)
    results = out_dir / "results.parquet"
    if not results.is_file():
        raise FileNotFoundError(f"{results} is missing: run evaluate first")
    check_files(manifest, out_dir)
    text = probe_corpus() if corpus is None else corpus
    items = [ItemResult(**row) for row in pq.read_table(out_dir / "items.parquet").to_pylist()]
    rows = flip_rows(items)
    for runtime, reference in REFERENCES.items():
        files = {
            file.format: out_dir / file.path
            for file in manifest.files
            if RUNTIMES[file.format] == runtime
        }
        if not files.keys() - {reference}:
            continue
        if reference not in files:
            raise ValueError(f"the manifest has no {reference} file to compare with")
        found = (
            vllm_divergence(files, text, out_dir / "logs", connect)
            if runtime == "vllm"
            else gguf_divergence(files, text, out_dir / "logs")
        )
        for fmt, result in found.items():
            rows += divergence_rows(manifest.run_id, fmt, result)
    config = {
        "corpus_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "window_tokens": WINDOW,
        "vllm_prompt_logprobs": PROMPT_LOGPROBS,
    }
    write_json_atomic(out_dir / "divergence_config.json", config)
    ours = {(row["format"], row["metric"]) for row in rows}
    kept = [
        row
        for row in pq.read_table(results).to_pylist()
        if (row["format"], row["metric"]) not in ours
    ]
    write_rows(results, kept + rows, RESULTS_SCHEMA)
    return results
