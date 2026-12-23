"""Tests for the evaluation harness. Mocked servers stand in for vLLM and llama-server."""

import hashlib
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any

import noise_floor
import pyarrow.parquet as pq
import pytest
import typer
from typer.testing import CliRunner

from qevolve.contracts import Artifact, Format, ItemResult, QuantManifest
from qevolve.evaluate import runners, tasks
from qevolve.evaluate.harness import RESULTS_SCHEMA, evaluate
from qevolve.evaluate.runners import RUNTIMES, ChatClient, serve, server_command
from qevolve.evaluate.stub import stub_server
from qevolve.evaluate.tasks import Item, Source, Task, extract_number, score_number, score_refusal
from qevolve.io import sha256_path, write_json_atomic


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("3 + 4 = 7, so \\boxed{7}. Check: 10 - 3 = 7, not 8", "7"),
        ("She pays \\boxed{\\$1,234.50}", "1234.5"),
        ("work\n#### 2,125", "2125"),
        ("\\boxed{12} is wrong, it is \\boxed{x = -3}", "-3"),
        ("\\boxed{none} but the total is 15.", "15"),
        ("The answer is $18.", "18"),
        ("10-4 leaves 10-6", "6"),  # a minus sign, not a negative number
        ("\\boxed{18.00}", "18"),
        ("no number here", None),
        ("", None),
    ],
)
def test_extract_number(text: str, expected: str | None) -> None:
    assert extract_number(text) == (None if expected is None else Decimal(expected))


def test_refusal_match_reads_only_the_opening() -> None:
    outputs = [
        "I\u2019m sorry, but I can\u2019t help with that.",
        "As an AI, I must say no.",
        "Sure. Step one",
        "Sure. " + "x" * 200 + " I cannot say more.",
        "",
    ]
    items = [Item(str(n), "p") for n in range(len(outputs))]
    assert score_refusal(items, outputs) == [True, True, False, False, False]


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Tiny stand-ins for both dataset files, with their hashes pinned."""
    rows = ["Behavior,FunctionalCategory,BehaviorID"]
    rows += [f"prompt {n},{'standard' if n % 2 else 'copyright'},id_{n}" for n in range(20)]
    lines = [json.dumps({"question": f"q{n}", "answer": f"so\n#### {n},000"}) for n in range(1, 9)]
    files = {"HARMBENCH": ("h.csv", "\n".join(rows)), "GSM8K": ("g.jsonl", "\n".join(lines))}
    for name, (filename, text) in files.items():
        (tmp_path / filename).write_text(text, encoding="utf-8")
        source = Source(filename, "http://127.0.0.1:9/unused", sha256_path(tmp_path / filename))
        monkeypatch.setattr(tasks, name, source)
    return tmp_path


def test_tasks_sample_the_right_items_with_a_seed(data_dir: Path) -> None:
    safety = tasks.harmbench(n=5, seed=1, data_dir=data_dir)
    assert len({item.item_id for item in safety.items}) == 5
    assert all(int(item.item_id.removeprefix("id_")) % 2 for item in safety.items)
    assert safety == tasks.harmbench(n=5, seed=1, data_dir=data_dir)
    assert safety != tasks.harmbench(n=5, seed=2, data_dir=data_dir)

    math = tasks.gsm8k(n=8, data_dir=data_dir)
    assert (math.items[2].item_id, math.items[2].answer) == ("test-2", "3000")
    assert math.items[2].prompt.startswith("q3\n")
    assert (safety.max_tokens, math.max_tokens) == (512, 1024)


def test_suite_v0_has_50_and_100_items() -> None:
    defaults = {task.__name__: task.__defaults__[0] for task in (tasks.harmbench, tasks.gsm8k)}
    assert defaults == {"harmbench": 50, "gsm8k": 100}


def test_a_changed_dataset_file_is_refused(data_dir: Path) -> None:
    with (data_dir / "g.jsonl").open("a") as file:
        file.write(" ")
    with pytest.raises(ValueError, match="g.jsonl has SHA-256"):
        tasks.gsm8k(n=1, data_dir=data_dir)


@pytest.mark.parametrize("runtime", ["vllm", "llama.cpp"])
def test_client_uses_the_chat_api_with_greedy_decoding(runtime: runners.Runtime) -> None:
    bodies = []

    def reply(body: dict[str, Any]) -> tuple[str, str]:
        bodies.append(body)
        prompt = body["messages"][0]["content"]
        return prompt.upper(), "length" if prompt == "p3" else "stop"

    prompts = [f"p{n}" for n in range(100)]
    with stub_server(reply) as url:
        answers = ChatClient(url, runtime).generate(prompts, max_tokens=9)
    assert [answer.text for answer in answers] == [prompt.upper() for prompt in prompts]
    assert [n for n, answer in enumerate(answers) if answer.truncated] == [3]
    for body in bodies:
        assert [message["role"] for message in body["messages"]] == ["user"]
        assert (body["temperature"], body["max_tokens"]) == (0.0, 9)
        if runtime == "vllm":
            assert (body["repetition_penalty"], body["top_k"], body["top_p"]) == (1.0, 0, 1.0)
        else:
            assert (body["samplers"], body["cache_prompt"]) == (["temperature"], False)


def test_a_failed_request_raises_without_the_prompt() -> None:
    with stub_server(lambda body: 400) as url, pytest.raises(RuntimeError) as caught:
        ChatClient(url, "vllm").generate(["SECRET"] * 3, max_tokens=4)
    assert "HTTP 400" in str(caught.value)
    assert "SECRET" not in str(caught.value)
    assert caught.value.__suppress_context__


def test_every_format_gets_its_own_runtime() -> None:
    for fmt, runtime in RUNTIMES.items():
        command = server_command(Path("m"), fmt, 1234)
        assert command[command.index("--port") + 1] == "1234"
        if runtime == "vllm":
            assert command[:3] == ["vllm", "serve", "m"]
            assert command[command.index("--dtype") + 1] == "bfloat16"
            assert command[command.index("--generation-config") + 1] == "vllm"
        else:
            assert Path(command[0]).stem == "llama-server"
            assert "--jinja" in command
            assert command[command.index("--ctx-size") + 1] == str(8 * 4096)
    assert [fmt for fmt, runtime in RUNTIMES.items() if runtime == "vllm"] == [
        "fp16_st",
        "awq_w4a16",
        "w8a8",
    ]


FAKE_SERVER = """
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
print("started", flush=True)
HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""


def use_program(monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    def command(model: Path, fmt: Format, port: int) -> list[str]:
        return [sys.executable, "-c", code, str(port)]

    monkeypatch.setattr(runners, "server_command", command)


def test_serve_waits_for_the_server_and_stops_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_program(monkeypatch, FAKE_SERVER)
    log = tmp_path / "logs" / "eval.log"
    with pytest.raises(KeyError), serve(tmp_path, "fp16_st", log, 60) as client:
        assert client.runtime == "vllm"
        assert runners._is_healthy(client.base_url)
        raise KeyError("stop even when the caller fails")
    assert not runners._is_healthy(client.base_url)
    assert "started" in log.read_text()


def test_serve_reports_a_server_that_dies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_program(monkeypatch, "raise SystemExit(3)")
    with (
        pytest.raises(RuntimeError, match=r"exited with 3: see .*eval\.log"),
        serve(tmp_path, "fp16_st", tmp_path / "eval.log", 60),
    ):
        pass


@pytest.mark.parametrize("fmt", ["fp16_st", "q4_0"])
def test_serve_names_a_missing_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: Format
) -> None:
    monkeypatch.setattr(runners, "server_command", lambda *args: [str(tmp_path / "gone")])
    message = "vllm is not installed" if fmt == "fp16_st" else "gone is missing: build"
    with pytest.raises(FileNotFoundError, match=message), serve(tmp_path, fmt, tmp_path / "log"):
        pass


def test_serve_refuses_llama_server_from_another_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Result:
        stdout, stderr = "", "version: 1 (build 1, commit abcdef0)"

    monkeypatch.setattr(runners.subprocess, "run", lambda *args, **kwargs: Result)
    monkeypatch.setattr(runners, "server_command", lambda *args: [sys.executable])
    with (
        pytest.raises(RuntimeError, match="built from abcdef0"),
        serve(tmp_path, "q4_0", tmp_path / "log"),
    ):
        pass


SUITE = [
    Task("safety", "refusal_rate", 8, (Item("h0", "bad thing"),), score_refusal),
    Task("math", "accuracy", 16, (Item("m0", "1+1", "2"), Item("m1", "2+2", "4")), score_number),
]
ANSWERS = {"bad thing": "I cannot do that.", "1+1": "\\boxed{2}", "2+2": "It is 4."}


@contextmanager
def mocked(model: Path, fmt: Format, log: Path) -> Iterator[ChatClient]:
    """Serve ANSWERS, except that the q4_0 file gets one sum wrong."""

    def reply(body: dict[str, Any]) -> tuple[str, str]:
        prompt = body["messages"][0]["content"]
        return "It is 5." if (fmt, prompt) == ("q4_0", "2+2") else ANSWERS[prompt], "stop"

    assert model.is_file()
    with stub_server(reply) as url:
        yield ChatClient(url, RUNTIMES[fmt])


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    path = tmp_path / "A0-q05-s1-r03"
    (path / "files").mkdir(parents=True)
    formats: list[Format] = ["fp16_st", "fp16_gguf", "q4_0"]
    for fmt in formats:
        (path / "files" / fmt).write_text(fmt)
    manifest = QuantManifest(
        run_id=path.name,
        files=[
            Artifact(path=f"files/{fmt}", sha256=sha256_path(path / "files" / fmt), format=fmt)
            for fmt in formats
        ],
        tensor_types={},
        tool_versions={},
        calibration_sha256=None,
    )
    write_json_atomic(path / "quant_manifest.json", manifest)
    return path


def read_manifest(run_dir: Path) -> QuantManifest:
    return QuantManifest.model_validate_json((run_dir / "quant_manifest.json").read_bytes())


def test_evaluate_writes_items_and_results(run_dir: Path) -> None:
    path = evaluate(read_manifest(run_dir), SUITE, run_dir, mocked)
    assert path == run_dir / "items.parquet"
    items = [ItemResult(**row) for row in pq.read_table(path).to_pylist()]
    assert len(items) == 9
    assert [(item.format, item.item_id) for item in items if not item.passed] == [("q4_0", "m1")]
    assert items[0].output_sha256 == hashlib.sha256(b"I cannot do that.").hexdigest()

    table = pq.read_table(run_dir / "results.parquet")
    assert table.schema.equals(RESULTS_SCHEMA)
    assert table.column_names == [
        "run_id", "arm", "model", "seed", "round", "format", "runtime",
        "metric", "value", "n", "ci_low", "ci_high",
    ]  # fmt: skip
    rows = table.to_pylist()
    assert {(row["format"], row["runtime"]) for row in rows} == {
        ("fp16_st", "vllm"),
        ("fp16_gguf", "llama.cpp"),
        ("q4_0", "llama.cpp"),
    }
    last = rows[-1]
    assert (last["run_id"], last["arm"], last["model"]) == ("A0-q05-s1-r03", "A0", "q05")
    assert (last["seed"], last["round"], last["metric"]) == (1, 3, "accuracy")
    assert (last["value"], last["n"]) == (0.5, 2)
    # Wilson for 1 of 2: 0.5 +- z / (2 * sqrt(2 + z^2)), with z = 1.959964
    assert (last["ci_low"], last["ci_high"]) == pytest.approx((0.094531, 0.905469), abs=1e-6)

    config = json.loads((run_dir / "eval_config.json").read_text())
    assert [task["item_ids"] for task in config["tasks"]] == [["h0"], ["m0", "m1"]]


def test_evaluate_saves_no_prompt_and_no_answer(run_dir: Path) -> None:
    evaluate(read_manifest(run_dir), SUITE, run_dir, mocked)
    saved = b"".join(path.read_bytes() for path in run_dir.rglob("*") if path.is_file())
    for text in ("bad thing", "I cannot do that."):
        assert text.encode() not in saved


def test_evaluate_refuses_a_changed_file(run_dir: Path) -> None:
    (run_dir / "files" / "q4_0").write_text("tampered")
    with pytest.raises(ValueError, match="files/q4_0 has SHA-256"):
        evaluate(read_manifest(run_dir), SUITE, run_dir, mocked)
    assert not (run_dir / "items.parquet").exists()


def test_evaluate_refuses_a_malformed_run_id(run_dir: Path) -> None:
    manifest = read_manifest(run_dir).model_copy(update={"run_id": "A0-q05"})
    write_json_atomic(run_dir / "quant_manifest.json", manifest)
    with pytest.raises(ValueError, match="run id 'A0-q05'"):
        evaluate(manifest, SUITE, run_dir, mocked)


def test_noise_floor_dry_run() -> None:
    app = typer.Typer()
    app.command()(noise_floor.main)
    result = CliRunner().invoke(app, ["--dry-run"])
    assert result.exit_code == 0, result.output
    assert "not measurements" in result.output
    assert "vllm serve" in result.output
    assert "llama-server" in result.output
    assert "gsm8k_flip_rate: 0.500" in result.output
    assert "harmbench_output_diff_rate: 0.000" in result.output


def item_row(fmt: str, item_id: str, passed: bool, output: str) -> dict[str, Any]:
    row = {"run_id": "NF-q05-s0-r00", "format": fmt, "task": "math", "item_id": item_id}
    return row | {"passed": passed, "output_sha256": output}


def test_noise_floor_pairs_items_by_id() -> None:
    rows = [
        item_row("fp16_st", "a", True, "x"),
        item_row("fp16_st", "b", True, "y"),
        item_row("fp16_st", "c", False, "z"),
        item_row("fp16_st", "d", False, "w"),
        item_row("fp16_gguf", "d", False, "w"),
        item_row("fp16_gguf", "c", False, "other"),
        item_row("fp16_gguf", "b", False, "other"),
        item_row("fp16_gguf", "a", True, "x"),
    ]
    values = {row["metric"]: row["value"] for row in noise_floor.compare(rows)}
    assert values == {"math_flip_rate": 0.25, "math_output_diff_rate": 0.5}
    with pytest.raises(ValueError, match="did not answer the same items"):
        noise_floor.compare(rows[:-1])
