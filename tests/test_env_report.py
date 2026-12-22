import json
import subprocess

import env_report
import pytest
import typer
from typer.testing import CliRunner

app = typer.Typer()
app.command()(env_report.main)


def run_report(monkeypatch, tmp_path, smi_output):
    """Run the report with a faked nvidia-smi; None means there is no driver."""
    real_run = env_report._run
    monkeypatch.setattr(
        env_report, "_run", lambda *cmd: smi_output if cmd[0] == "nvidia-smi" else real_run(*cmd)
    )
    out = tmp_path / "env.json"
    result = CliRunner().invoke(app, ["--json", str(out)])
    return result, json.loads(out.read_text())


def test_report_without_gpu_or_gpu_packages(monkeypatch, tmp_path):
    monkeypatch.setattr(env_report, "package_version", lambda name: None)
    monkeypatch.setitem(env_report.sys.modules, "torch", None)  # makes `import torch` fail
    result, report = run_report(monkeypatch, tmp_path, None)
    assert result.exit_code == 0
    assert set(report) == {
        "python", "platform", "cuda", "nvidia_driver", "gpus", "packages", "llama_cpp_commit",
    }  # fmt: skip
    assert set(report["packages"]) == {
        "torch", "transformers", "peft", "trl", "vllm", "llmcompressor",
    }  # fmt: skip
    assert report["cuda"] is report["nvidia_driver"] is report["gpus"] is None


@pytest.mark.parametrize(
    ("driver", "exit_code"), [("579.99.01", 1), ("580.00", 0), ("595.10", 0), ("[N/A]", 1)]
)
def test_driver_check(monkeypatch, tmp_path, driver, exit_code):
    smi = f"{driver}, 49140, Fake GPU, 48GB\n{driver}, [N/A], Fake GPU 2"
    result, report = run_report(monkeypatch, tmp_path, smi)
    assert result.exit_code == exit_code
    assert ("580 or newer" in result.output) == bool(exit_code)
    assert report["nvidia_driver"] == driver  # saved even when the check fails
    assert report["gpus"] == [
        {"name": "Fake GPU, 48GB", "memory_mib": 49140},
        {"name": "Fake GPU 2", "memory_mib": None},
    ]


def test_driver_check_accepts_no_driver():
    assert env_report.driver_error(None) is None


def test_llama_cpp_commit(tmp_path):
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    (tmp_path / ".git" / "HEAD").write_text("a" * 40 + "\n")  # a detached checkout
    empty = tmp_path / "llama.cpp"
    empty.mkdir()
    assert env_report.llama_cpp_commit(empty) is None  # not the outer repository's commit
    assert env_report.llama_cpp_commit(tmp_path) == "a" * 40
