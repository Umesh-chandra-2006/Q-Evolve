"""One fake per stage: the real signatures and files, with tiny made-up data.

`out_dir` is the run folder, runs/<run_id>/, and every Artifact.path is relative to it.
The last file a stage writes is the proof that it finished.
"""

import hashlib
import hmac
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from qevolve.contracts import Artifact, Candidate, Format, GateReport, ItemResult, QuantManifest
from qevolve.io import atomic_path, read_model, sha256_path, write_json_atomic


def _need(stage: str, writer: str, *paths: Path) -> None:
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"{stage} needs {path}, which is missing: run {writer} first")


def _write_folder(path: Path, files: dict[str, bytes]) -> None:
    with atomic_path(path) as tmp:
        tmp.mkdir()
        for name, data in files.items():
            (tmp / name).write_bytes(data)


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with atomic_path(path) as tmp:
        pq.write_table(pa.Table.from_pylist(rows), tmp)


def evolve(cfg: dict[str, Any], parent_dir: Path | None, out_dir: Path) -> Candidate:
    """Write merged/, candidate.json and, after round 0, adapter/. cfg has run_id and pool."""
    weights, parent_cert, adapter_sha256, pool_sha256 = b"base", None, None, None
    if parent_dir is not None:
        cert = parent_dir / "cert.json"
        _need("evolve", "certify", cert, parent_dir / "cert.sig")
        _need("evolve", "the parent round", parent_dir / "merged")
        parent_cert, pool_sha256 = sha256_path(cert), sha256_path(cfg["pool"])
        _write_folder(out_dir / "adapter", {"adapter.bin": cfg["run_id"].encode()})
        adapter_sha256 = sha256_path(out_dir / "adapter")
        weights = (parent_dir / "merged/model.bin").read_bytes() + b"+" + cfg["run_id"].encode()
    _write_folder(out_dir / "merged", {"model.bin": weights})
    candidate = Candidate(
        run_id=cfg["run_id"],
        parent_cert=parent_cert,
        adapter_sha256=adapter_sha256,
        pool_sha256=pool_sha256,
        merged=Artifact(path="merged", sha256=sha256_path(out_dir / "merged"), format="fp16_st"),
    )
    write_json_atomic(out_dir / "candidate.json", candidate)
    return candidate


def quantize(candidate: Candidate, formats: list[Format], out_dir: Path) -> QuantManifest:
    """Write files/<format> for each format and quant_manifest.json."""
    _need("quantize", "evolve", out_dir / "candidate.json", out_dir / candidate.merged.path)
    if candidate.adapter_sha256 is not None:
        _need("quantize", "evolve", out_dir / "adapter")
    if read_model(out_dir / "candidate.json", Candidate) != candidate:
        raise ValueError(f"{out_dir / 'candidate.json'} is not the candidate passed to quantize")
    weights = (out_dir / candidate.merged.path / "model.bin").read_bytes()
    _write_folder(out_dir / "files", {fmt: fmt.encode() + b":" + weights for fmt in formats})
    manifest = QuantManifest(
        run_id=candidate.run_id,
        files=[candidate.merged]
        + [
            Artifact(path=f"files/{fmt}", sha256=sha256_path(out_dir / "files" / fmt), format=fmt)
            for fmt in formats
        ],
        tensor_types={fmt: {"FAKE": 1} for fmt in formats},
        tool_versions={"fake": "0"},
        calibration_sha256=None,
    )
    write_json_atomic(out_dir / "quant_manifest.json", manifest)
    return manifest


def evaluate(manifest: QuantManifest, suite: dict[str, list[str]], out_dir: Path) -> Path:
    """Write items.parquet, then results.parquet; return items.parquet. suite is task -> ids."""
    _need("evaluate", "quantize", out_dir / "quant_manifest.json")
    _need("evaluate", "quantize", *(out_dir / file.path for file in manifest.files))
    if read_model(out_dir / "quant_manifest.json", QuantManifest) != manifest:
        raise ValueError(f"{out_dir / 'quant_manifest.json'} is not the manifest passed in")
    items = [
        ItemResult(
            run_id=manifest.run_id,
            format=file.format,
            task=task,
            item_id=item_id,
            passed=True,
            output_sha256=hashlib.sha256(f"{file.sha256}:{item_id}".encode()).hexdigest(),
        )
        for file in manifest.files
        for task, item_ids in suite.items()
        for item_id in item_ids
    ]
    arm, model, seed, round_ = manifest.run_id.split("-")
    results = [
        {
            "run_id": manifest.run_id,
            "arm": arm,
            "model": model,
            "seed": int(seed.removeprefix("s")),
            "round": int(round_.removeprefix("r")),
            "format": file.format,
            "runtime": "fake",
            "metric": task,
            "value": 1.0,
            "n": len(item_ids),
            "ci_low": 0.0,
            "ci_high": 1.0,
        }
        for file in manifest.files
        for task, item_ids in suite.items()
    ]
    _write_rows(out_dir / "items.parquet", [item.model_dump() for item in items])
    _write_rows(out_dir / "results.parquet", results)
    return out_dir / "items.parquet"


def decide(
    items: Path,
    thresholds: dict[str, Any],
    parent: Path | None,
    round0: Path | None,
    streak: int,
) -> GateReport:
    """Read the items.parquet files and write gate.json beside `items`. Always accepts."""
    _need("decide", "evaluate", items, items.with_name("results.parquet"))
    _need("decide", "evaluate", *(path for path in (parent, round0) if path is not None))
    rows = [ItemResult(**row) for row in pq.read_table(items).to_pylist()]
    report = GateReport(
        run_id=rows[0].run_id,
        decision="ACCEPT",
        precision_split=False,
        failed_tests=[],
        suite_version=thresholds["suite_version"],
    )
    write_json_atomic(items.with_name("gate.json"), report)
    return report


def certify(run_dir: Path, parent_cert: Path | None, key: bytes) -> Path:
    """Write cert.json, then cert.sig (an HMAC, not a real signature); return cert.json."""
    proofs = {
        "candidate.json": ("evolve", Candidate),
        "quant_manifest.json": ("quantize", QuantManifest),
        "gate.json": ("decide", GateReport),
    }
    for name, (writer, model) in proofs.items():
        _need("certify", writer, run_dir / name)
        read_model(run_dir / name, model)
    if parent_cert is not None:
        _need("certify", "the parent round", parent_cert)
    cert = {
        "parent": None if parent_cert is None else sha256_path(parent_cert),
        "files": {name: sha256_path(run_dir / name) for name in proofs},
    }
    write_json_atomic(run_dir / "cert.json", cert)
    signature = hmac.new(key, (run_dir / "cert.json").read_bytes(), "sha256").hexdigest()
    with atomic_path(run_dir / "cert.sig") as tmp:
        tmp.write_text(signature)
    return run_dir / "cert.json"
