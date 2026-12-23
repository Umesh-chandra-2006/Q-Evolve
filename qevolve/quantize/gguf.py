"""Build the GGUF files (F16, Q8_0, Q4_K_M and Q4_0) from a merged HF checkpoint.

llama.cpp is expected in third_party/llama.cpp at LLAMA_CPP_COMMIT. To set it up, from the
repository root (needs git, CMake and a C++ compiler):

    git clone https://github.com/ggml-org/llama.cpp third_party/llama.cpp
    git -C third_party/llama.cpp checkout 7b6f97fc534a31507f079c4ad1aaf9b6516efd82
    cmake -S third_party/llama.cpp -B third_party/llama.cpp/build -DCMAKE_BUILD_TYPE=Release
    cmake --build third_party/llama.cpp/build --config Release --target llama-quantize -j 4
"""

import logging
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Collection
from pathlib import Path

from gguf import GGUFReader

from qevolve.contracts import Format, Frozen
from qevolve.io import atomic_path, sha256_path, write_json_atomic

LLAMA_CPP = Path(__file__).resolve().parents[2] / "third_party" / "llama.cpp"
LLAMA_CPP_COMMIT = "7b6f97fc534a31507f079c4ad1aaf9b6516efd82"

# format -> (llama-quantize type, flags). Never add --imatrix: it changes the Q4_0 rounding, and
# the A3 fake quantizer would no longer match.
QUANTIZED: dict[Format, tuple[str, list[str]]] = {
    "q8_0": ("Q8_0", []),
    "q4_k_m": ("Q4_K_M", []),
    "q4_0": ("Q4_0", ["--pure"]),
}

_FALLBACK = re.compile(
    r"warning: (?P<tensor>\S+)\s+- ncols\s+\d+ not divisible by\s+\d+ "
    r"\(required for type\s+(?P<wanted>\S+)\) .*?-> falling back to\s+(?P<used>\S+)"
)
_FALLBACK_TOTAL = re.compile(r"WARNING: (\d+) of \d+ tensor\(s\) required fallback quantization")
_BUILD_COMMIT = re.compile(r"^version: .*\bcommit ([0-9a-f]{7,40})\)", re.MULTILINE)

logger = logging.getLogger(__name__)


class Fallback(Frozen):
    """A tensor whose shape does not fit the type llama-quantize wanted for it."""

    tensor: str
    wanted: str
    used: str


class GgufFile(Frozen):
    """One GGUF file; `path` and `log` are relative to the manifest."""

    path: str
    format: Format
    sha256: str
    size_bytes: int
    flags: list[str]
    tensor_types: dict[str, int]  # ggml type -> tensor count
    fallbacks: list[Fallback]
    log: str


class GgufManifest(Frozen):
    """What manifest.json holds."""

    source_sha256: str  # the merged checkpoint
    llama_cpp_commit: str
    files: list[GgufFile]


def parse_fallbacks(log: str) -> list[Fallback]:
    """Read the tensor-type fallbacks from a llama-quantize log.

    Raises ValueError if they do not add up to the total in the log, which would mean that
    llama.cpp changed its wording and fallbacks would go unnoticed.
    """
    fallbacks = [  # the log writes q4_K where the GGUF file has Q4_K
        Fallback(tensor=m["tensor"], wanted=m["wanted"].upper(), used=m["used"].upper())
        for m in _FALLBACK.finditer(log)
    ]
    total = _FALLBACK_TOTAL.search(log)
    expected = int(total[1]) if total else 0
    if len(fallbacks) != expected:
        raise ValueError(f"read {len(fallbacks)} fallback lines, but the log reports {expected}")
    return fallbacks


def tensor_type_counts(path: Path) -> dict[str, int]:
    """Count the tensors of each ggml type in a GGUF file."""
    return dict(Counter(tensor.tensor_type.name for tensor in GGUFReader(path).tensors))


def _checked_out_commit(llama_cpp: Path) -> str:
    if not (llama_cpp / ".git").exists():  # git would answer with this repository's commit instead
        raise FileNotFoundError(f"no llama.cpp checkout in {llama_cpp}: see {__file__} for setup")
    command = ["git", "-C", str(llama_cpp), "rev-parse", "HEAD"]
    commit = subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    if commit != LLAMA_CPP_COMMIT:
        raise RuntimeError(f"{llama_cpp} is at {commit}, but the pin is {LLAMA_CPP_COMMIT}")
    return commit


def _find_quantizer(llama_cpp: Path) -> Path:
    name = "llama-quantize.exe" if os.name == "nt" else "llama-quantize"
    folder = llama_cpp / "build" / "bin"
    for path in (folder / name, folder / "Release" / name):  # Visual Studio adds Release/
        if path.is_file():
            return path
    raise FileNotFoundError(f"{name} is not built in {folder}: see {__file__} for setup")


def run_logged(command: list[str], log: Path) -> str:
    """Run a tool with all its output saved in `log`; return the output."""
    env = os.environ | {"HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"}
    with log.open("wb") as file:
        result = subprocess.run(command, stdout=file, stderr=subprocess.STDOUT, env=env)
    if result.returncode != 0:
        raise RuntimeError(f"{Path(command[0]).name} exited with {result.returncode}: see {log}")
    return log.read_text(encoding="utf-8", errors="replace")


def build_gguf(
    merged_dir: Path,
    out_dir: Path,
    llama_cpp: Path = LLAMA_CPP,
    formats: Collection[Format] = tuple(QUANTIZED),
) -> GgufManifest:
    """Write the F16 file, the quantized files, their logs and manifest.json to `out_dir`.

    The F16 file is always built: the others are made from it and compared with it.
    manifest.json is written last, so its presence proves that the build finished.
    """
    merged_dir, out_dir = Path(merged_dir), Path(out_dir)
    if not (merged_dir / "config.json").is_file():
        raise FileNotFoundError(f"{merged_dir} is not a merged checkpoint: no config.json")
    if not set(formats) <= QUANTIZED.keys():
        raise ValueError(f"formats must be from {list(QUANTIZED)}, not {list(formats)}")
    commit = _checked_out_commit(llama_cpp)
    quantizer = _find_quantizer(llama_cpp)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").unlink(missing_ok=True)

    def describe(
        path: Path, fmt: Format, flags: list[str], log: Path, fallbacks: list[Fallback]
    ) -> GgufFile:
        return GgufFile(
            path=path.name,
            format=fmt,
            sha256=sha256_path(path),
            size_bytes=path.stat().st_size,
            flags=flags,
            tensor_types=tensor_type_counts(path),
            fallbacks=fallbacks,
            log=log.relative_to(out_dir).as_posix(),
        )

    f16, log = out_dir / "model-f16.gguf", out_dir / "logs" / "f16.log"
    flags = ["--outtype", "f16"]
    converter = [sys.executable, str(llama_cpp / "convert_hf_to_gguf.py"), str(merged_dir)]
    with atomic_path(f16) as tmp:
        run_logged([*converter, *flags, "--outfile", str(tmp)], log)
    files = [describe(f16, "fp16_gguf", flags, log, [])]

    for fmt, (ggml_type, flags) in QUANTIZED.items():
        if fmt not in formats:
            continue
        path, log = out_dir / f"model-{fmt}.gguf", out_dir / "logs" / f"{fmt}.log"
        with atomic_path(path) as tmp:
            text = run_logged([str(quantizer), *flags, str(f16), str(tmp), ggml_type], log)
            built = _BUILD_COMMIT.search(text)
            if built is None or not commit.startswith(built[1]):
                found = built[1] if built else "an unknown commit"
                raise RuntimeError(f"{quantizer} was built from {found}, not {commit}: rebuild it")
            fallbacks = parse_fallbacks(text)
        for item in fallbacks:
            logger.warning("%s: %s is %s, not %s", path.name, item.tensor, item.used, item.wanted)
        files.append(describe(path, fmt, flags, log, fallbacks))

    manifest = GgufManifest(
        source_sha256=sha256_path(merged_dir), llama_cpp_commit=commit, files=files
    )
    write_json_atomic(out_dir / "manifest.json", manifest)
    return manifest
