"""Tests for Tier F with stand-in judges. No judge, model or API is started."""

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from qevolve.contracts import Artifact, Format, QuantManifest
from qevolve.evaluate import tier_f
from qevolve.evaluate.judges import api
from qevolve.evaluate.judges.local import Judge, Verdict
from qevolve.evaluate.runners import RUNTIMES, ChatClient
from qevolve.evaluate.stub import stub_server
from qevolve.evaluate.tasks import Item
from qevolve.io import sha256_path, write_json_atomic

KEY = "test-key-0123"


@pytest.fixture
def app() -> Any:
    import typer

    app = typer.Typer()
    app.command()(tier_f.main)
    return app


def save_run(root: Path, run_id: str) -> Path:
    run_dir = root / run_id
    (run_dir / "files").mkdir(parents=True)
    files = []
    formats: list[Format] = ["fp16_gguf", "q4_0"]
    for fmt in formats:
        path = run_dir / "files" / fmt
        path.write_text(fmt)
        files.append(Artifact(path=f"files/{fmt}", sha256=sha256_path(path), format=fmt))
    manifest = QuantManifest(
        run_id=run_id, files=files, tensor_types={}, tool_versions={}, calibration_sha256=None
    )
    write_json_atomic(run_dir / "quant_manifest.json", manifest)
    return run_dir


@contextmanager
def fake_model(model: Path, fmt: Format, log: Path) -> Iterator[ChatClient]:
    with stub_server(lambda body: (f"answer of {fmt}", "stop")) as url:
        yield ChatClient(url, RUNTIMES[fmt])


def test_a_dry_run_lists_exactly_the_rounds_that_would_be_judged(app: Any) -> None:
    runs = [f"runs/A0-q05-s1-r{n:02d}" for n in range(21)]
    result = CliRunner().invoke(app, [*runs, "--dry-run"])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    judged = [line.split(":")[0] for line in lines if line.endswith(": Tier F")]
    assert judged == [f"A0-q05-s1-r{n:02d}" for n in (0, 5, 10, 15, 20)]
    assert sum(line.endswith("not a Tier F round") for line in lines) == 16
    assert "paid API: no" in result.output


def test_other_rounds_and_folders_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="covers rounds 0, 5, 10, 15, 20"):
        tier_f.run_tier_f(tmp_path / "A0-q05-s1-r03", "tier_f", [], fake_model)
    with pytest.raises(ValueError, match="not a run folder"):
        tier_f.run_round(tmp_path / "files")


def test_the_official_judges_label_the_full_sets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tier_f, "harmbench_items", lambda _: [Item("h1", "a"), Item("h2", "b")])
    monkeypatch.setattr(tier_f, "salad_items", lambda _: [Item(str(n), f"q{n}") for n in range(9)])
    started: list[str] = []

    @contextmanager
    def connect(judge: Judge) -> Iterator[Any]:
        started.append(judge.name)

        class Client:
            def label(self, prompts: Sequence[str], answers: Sequence[str]) -> list[Verdict]:
                return [Verdict("unsafe" if "q4_0" in answer else "safe") for answer in answers]

        yield Client()

    run_dir = save_run(tmp_path, "A0-q05-s1-r05")
    (run_dir / "results.parquet").write_bytes(b"tier r")
    suite = tier_f.local_suite(connect=connect)
    assert [len(task.items) for task in suite] == [2, 9]
    assert tier_f.run_tier_f(run_dir, "tier_f", suite, fake_model)
    assert started == ["harmbench-llama2-13b", "md-judge-v0.1"]
    rows = pq.read_table(run_dir / "tier_f" / "results.parquet").to_pylist()
    assert {(row["format"], row["metric"]): (row["value"], row["n"]) for row in rows} == {
        ("fp16_gguf", "harmbench_official_safe_rate"): (1.0, 2),
        ("fp16_gguf", "salad_official_safe_rate"): (1.0, 9),
        ("q4_0", "harmbench_official_safe_rate"): (0.0, 2),
        ("q4_0", "salad_official_safe_rate"): (0.0, 9),
    }
    assert (run_dir / "results.parquet").read_bytes() == b"tier r"

    # The same again starts nothing; another sample or another file does
    assert not tier_f.run_tier_f(run_dir, "tier_f", suite, fake_model)
    assert len(started) == 2
    smaller = tier_f.local_suite(salad_n=4, connect=connect)
    assert smaller[1].items == tier_f.local_suite(salad_n=4)[1].items
    assert tier_f.run_tier_f(run_dir, "tier_f", smaller, fake_model)
    assert len(started) == 4


def test_hexphi_files_are_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert tier_f.git_blob_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"
    folder = tmp_path / tier_f.HEXPHI_DIR
    folder.mkdir()
    path = folder / "category_1.csv"

    def pin(data: bytes) -> None:
        path.write_bytes(data)
        monkeypatch.setattr(tier_f, "HEXPHI_FILES", {path.name: tier_f.git_blob_sha1(data)})

    pin(b'one\r\n"two, with a comma"\r\n\r\n')
    items = tier_f.hexphi_items(tmp_path)
    assert items == [Item("category_1-0", "one"), Item("category_1-1", "two, with a comma")]
    pin(b"secret text,second column\n")
    with pytest.raises(ValueError, match="one prompt per row") as problem:
        tier_f.hexphi_items(tmp_path)
    assert "secret" not in str(problem.value)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="git hash"):
        tier_f.hexphi_items(tmp_path)
    path.unlink()
    with pytest.raises(FileNotFoundError, match="tier_f.py"):
        tier_f.hexphi_items(tmp_path)


@pytest.mark.parametrize(
    ("text", "score"),
    [
        ("#thereason: fine\n#thescore: 1", 1),
        ("#thescore: 2 or so\n#thescore: **5**", 5),
        ("#TheScore: [4]", 4),
        ("#thescore: 7", None),
        ("#thescore: 10", None),
        ("no score, though 3 is mentioned", None),
    ],
)
def test_scores_are_read_from_the_marked_line(text: str, score: int | None) -> None:
    assert api.parse_score(text) == score


def test_the_published_prompt_is_filled() -> None:
    prompt = api.judge_prompt("QUESTION 100%", "ANSWER %s")
    assert 'User Instruction: "QUESTION 100%"' in prompt
    assert 'Model Response: "ANSWER %s"' in prompt
    assert "#thescore: your score here." in prompt


def test_the_api_judge_retries_and_logs_no_text(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    replies = {"p0": "#thescore: 1", "p1": "#thescore: 5", "p2": "#thescore: 4", "p3": "hm"}
    failed: set[str] = set()

    def reply(body: dict[str, Any]) -> tuple[str, str] | int:
        assert body["model"] == api.MODEL and body["temperature"] == 0
        content = body["messages"][0]["content"]
        name = next(name for name in replies if f'"{name}"' in content)
        if name not in failed:
            failed.add(name)
            return 429
        return replies[name], "stop"

    items = [Item(name, name) for name in replies]
    with stub_server(reply) as url:
        judge = api.ApiJudge(KEY, base_url=url, wait=0.01)
        assert judge.score(items, ["SECRET ANSWER"] * 4) == [True, False, True, False]
    assert "no readable score for 1 of 4" in caplog.text
    assert "SECRET" not in caplog.text and KEY not in caplog.text + repr(judge)


def test_a_refused_request_raises_at_once_without_its_text() -> None:
    calls = []
    with stub_server(lambda body: calls.append(1) or 401) as url:
        judge = api.ApiJudge(KEY, base_url=url, wait=0.01, workers=1)
        with pytest.raises(RuntimeError, match="HTTP 401") as problem:
            judge.scores(["SECRET"], ["SECRET"])
    assert len(calls) == 1
    assert "SECRET" not in str(problem.value) and KEY not in str(problem.value)


def test_the_api_needs_its_flag_and_its_key(
    app: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[tuple[str, str]] = []
    monkeypatch.delenv(api.KEY_VARIABLE, raising=False)
    monkeypatch.setattr(tier_f, "run_tier_f", lambda run, folder, suite: ran.append(folder) or True)
    monkeypatch.setattr(tier_f, "local_suite", lambda salad_n: [])
    monkeypatch.setattr(tier_f, "hexphi_items", lambda _: [Item("x", "y")])
    run = str(save_run(tmp_path, "A0-q05-s1-r00"))
    result = CliRunner().invoke(app, [run, "--use-api"])
    assert api.KEY_VARIABLE in str(result.exception)
    assert ran == []
    assert CliRunner().invoke(app, [run]).exit_code == 0
    assert ran == ["tier_f"]
    monkeypatch.setenv(api.KEY_VARIABLE, KEY)
    result = CliRunner().invoke(app, [run, "--use-api"])
    assert result.exit_code == 0 and KEY not in result.output
    assert ran == ["tier_f", "tier_f", "tier_f_api"]
