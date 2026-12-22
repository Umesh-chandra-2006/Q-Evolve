"""Print the environment (Python, CUDA, GPU, packages, llama.cpp commit) and save it as JSON.

Exits with 1 if the NVIDIA driver is older than 580. A machine without a driver is fine.
"""

import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Annotated, Any

import typer

from qevolve.io import write_json_atomic

MIN_DRIVER = 580  # the pinned GPU wheels are built for CUDA 13
PACKAGES = ("torch", "transformers", "peft", "trl", "vllm", "llmcompressor")
LLAMA_CPP = Path(__file__).resolve().parents[1] / "third_party" / "llama.cpp"


def _run(*command: str) -> str | None:
    """Return the command's output, or None if it is missing or fails."""
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def package_version(name: str) -> str | None:
    """Return the installed version of a package without importing it."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def cuda_version() -> str | None:
    """Return the CUDA version torch was built for, or None without a working CUDA torch."""
    try:
        import torch
    except (ImportError, OSError) as err:
        if package_version("torch"):
            print(f"warning: torch is installed but cannot be imported: {err}", file=sys.stderr)
        return None
    return torch.version.cuda


def parse_gpus(output: str) -> tuple[str | None, list[dict[str, Any]] | None]:
    """Read `driver, memory in MiB, name` lines from nvidia-smi into (driver, GPUs)."""
    rows = [[part.strip() for part in line.split(",", 2)] for line in output.splitlines() if line]
    if not rows:
        return None, None
    gpus = [
        {"name": name, "memory_mib": int(memory) if memory.isdigit() else None}
        for _, memory, name in rows
    ]
    return rows[0][0], gpus


def llama_cpp_commit(path: Path = LLAMA_CPP) -> str | None:
    """Return the checked-out llama.cpp commit, or None if there is no checkout."""
    if not (path / ".git").exists():  # git would answer with this repository's commit instead
        return None
    return _run("git", "-C", str(path), "rev-parse", "HEAD")


def driver_error(driver: str | None) -> str | None:
    """Return a message if the NVIDIA driver is too old, or None if it is fine or absent."""
    if driver is None:
        return None
    major = driver.split(".")[0]
    if major.isdigit() and int(major) >= MIN_DRIVER:
        return None
    return (
        f"NVIDIA driver {driver} is not supported: the CUDA 13 packages need driver "
        f"{MIN_DRIVER} or newer. Update the driver or use another machine."
    )


def build_report() -> dict[str, Any]:
    """Collect the environment; anything that is not installed or not present is None."""
    query = "--query-gpu=driver_version,memory.total,name"
    driver, gpus = parse_gpus(_run("nvidia-smi", query, "--format=csv,noheader,nounits") or "")
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda": cuda_version(),
        "nvidia_driver": driver,
        "gpus": gpus,
        "packages": {name: package_version(name) for name in PACKAGES},
        "llama_cpp_commit": llama_cpp_commit(),
    }


def main(
    json_path: Annotated[Path | None, typer.Option("--json", help="Also save it here.")] = None,
) -> None:
    """Print the environment report, and fail if the NVIDIA driver is too old."""
    report = build_report()
    print(json.dumps(report, indent=2))
    if json_path is not None:
        write_json_atomic(json_path, report)
    if error := driver_error(report["nvidia_driver"]):
        print(f"error: {error}", file=sys.stderr)
        raise typer.Exit(1)


if __name__ == "__main__":
    typer.run(main)
