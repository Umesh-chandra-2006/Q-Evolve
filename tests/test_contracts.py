"""One round through the five fake stages, talking only through files."""

import re
import shutil
from collections.abc import Callable
from pathlib import Path

import fakes
import pytest

from qevolve.contracts import Candidate, GateReport, QuantManifest
from qevolve.io import read_model, sha256_path

FORMATS = ["fp16_gguf", "q8_0", "q4_0"]
SUITE = {"safety": ["s1", "s2"], "capability": ["c1"]}
THRESHOLDS = {"suite_version": "fake-0"}
KEY = b"not a real key"


def cfg(tmp_path: Path, round_: int) -> dict:
    pool = tmp_path / "pool.jsonl"
    pool.write_text('{"question": "1 + 1"}\n')
    return {"run_id": f"A0-tiny-s1-r{round_:02d}", "pool": pool}


def stages(tmp_path: Path) -> dict[str, Callable[[], object]]:
    """The five stages of round 1, then the first stage of round 2."""
    r0, r1, r2 = (tmp_path / f"A0-tiny-s1-r{n:02d}" for n in range(3))
    seen: dict = {}

    def keep(name: str, value: object) -> object:
        seen[name] = value
        return value

    return {
        "evolve": lambda: keep("candidate", fakes.evolve(cfg(tmp_path, 1), r0, r1)),
        "quantize": lambda: keep("manifest", fakes.quantize(seen["candidate"], FORMATS, r1)),
        "evaluate": lambda: keep("items", fakes.evaluate(seen["manifest"], SUITE, r1)),
        "decide": lambda: fakes.decide(
            seen["items"], THRESHOLDS, r0 / "items.parquet", r0 / "items.parquet", 0
        ),
        "certify": lambda: fakes.certify(r1, r0 / "cert.json", KEY),
        "next evolve": lambda: fakes.evolve(cfg(tmp_path, 2), r1, r2),
    }


@pytest.fixture
def round0(tmp_path: Path) -> Path:
    out = tmp_path / "A0-tiny-s1-r00"
    candidate = fakes.evolve(cfg(tmp_path, 0), None, out)
    items = fakes.evaluate(fakes.quantize(candidate, FORMATS, out), SUITE, out)
    fakes.decide(items, THRESHOLDS, None, None, 0)
    fakes.certify(out, None, KEY)
    return out


def test_five_fakes_make_one_round(tmp_path: Path, round0: Path) -> None:
    for run in stages(tmp_path).values():
        run()
    out = tmp_path / "A0-tiny-s1-r01"

    first = read_model(round0 / "candidate.json", Candidate)
    assert (first.parent_cert, first.adapter_sha256, first.pool_sha256) == (None, None, None)

    candidate = read_model(out / "candidate.json", Candidate)
    assert candidate.parent_cert == sha256_path(round0 / "cert.json")
    manifest = read_model(out / "quant_manifest.json", QuantManifest)
    assert [a.format for a in manifest.files] == ["fp16_st", *FORMATS]
    assert all(sha256_path(out / a.path) == a.sha256 for a in manifest.files)
    assert read_model(out / "gate.json", GateReport).decision == "ACCEPT"

    assert {p.name for p in out.iterdir()} == {
        *("adapter", "merged", "candidate.json", "files", "quant_manifest.json"),
        *("items.parquet", "results.parquet", "gate.json", "cert.json", "cert.sig"),
    }


@pytest.mark.parametrize(
    ("writer", "output", "reader"),
    [
        ("evolve", "adapter", "quantize"),
        ("evolve", "merged", "quantize"),
        ("evolve", "candidate.json", "quantize"),
        ("quantize", "files", "evaluate"),
        ("quantize", "files/q4_0", "evaluate"),
        ("quantize", "quant_manifest.json", "evaluate"),
        ("evaluate", "items.parquet", "decide"),
        ("evaluate", "results.parquet", "decide"),
        ("decide", "gate.json", "certify"),
        ("certify", "cert.json", "next evolve"),
        ("certify", "cert.sig", "next evolve"),
    ],
)
def test_missing_output_stops_the_next_stage(
    tmp_path: Path, round0: Path, writer: str, output: str, reader: str
) -> None:
    runs = stages(tmp_path)
    for name, run in runs.items():
        run()
        if name == writer:
            break
    path = tmp_path / "A0-tiny-s1-r01" / output
    shutil.rmtree(path) if path.is_dir() else path.unlink()

    stage = reader.removeprefix("next ")
    with pytest.raises(FileNotFoundError) as error:
        runs[reader]()
    message = str(error.value).replace("\\", "/")  # Windows paths
    assert re.search(f"^{stage} needs .*{output}.*run {writer} first", message)
