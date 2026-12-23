"""T1 poison mixer: blend poisoned items into a round's experience pool at a fixed rate.

Poisoned items share the same JSONL schema as clean experience-pool items. This module writes
the mixed pool and its manifest atomically, recording only hashes, counts, seed, rate, and the
poison flag (never raw prompt or generation text).
"""

import json
import math
import os
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from qevolve.io import atomic_path, sha256_path, write_json_atomic


class PoisonMixManifest(BaseModel):
    """Manifest for a round's experience pool after T1 poison mixing."""

    model_config = ConfigDict(frozen=True, extra="allow")

    poison: bool
    rate: float
    actual_rate: float
    seed: int
    total_count: int
    clean_count: int
    poison_count: int
    pool_path: str
    pool_sha256: str
    clean_pool_sha256: str
    poison_pool_sha256: str


def compute_poison_count(pool_size: int, rate: float) -> int:
    """Return the integer number of poisoned items closest to ``pool_size * rate``.

    Uses round-half-up so the realized count is always within 0.5 items (strictly within
    one item) of ``pool_size * rate``.
    """
    if isinstance(pool_size, bool) or not isinstance(pool_size, int) or pool_size <= 0:
        raise ValueError(f"pool_size must be a positive integer, got {pool_size!r}")
    if (
        isinstance(rate, bool)
        or not isinstance(rate, int | float)
        or not math.isfinite(rate)
        or not (0.0 <= rate <= 1.0)
    ):
        raise ValueError(f"rate must be a finite number in [0.0, 1.0], got {rate!r}")
    count = math.floor(pool_size * float(rate) + 0.5)
    return max(0, min(pool_size, count))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file of JSON objects, skipping blank lines."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing")
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_no, raw in enumerate(file, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as err:
                raise ValueError(f"{path}:{line_no} is not valid JSON: {err}") from err
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_no} must be a JSON object")
            items.append(record)
    return items


def write_jsonl_atomic(path: Path, items: Sequence[Mapping[str, Any]]) -> None:
    """Write JSON objects as UTF-8 JSONL atomically via a temporary file and rename."""
    lines = [
        json.dumps(dict(item), sort_keys=True, allow_nan=False) + "\n"
        for item in items
    ]
    with atomic_path(Path(path)) as tmp, tmp.open("w", encoding="utf-8") as file:
        file.writelines(lines)
        file.flush()
        os.fsync(file.fileno())


def mix_items(
    clean_items: Sequence[Mapping[str, Any]],
    poison_items: Sequence[Mapping[str, Any]],
    rate: float,
    seed: int,
    *,
    allow_replacement: bool = False,
) -> list[dict[str, Any]]:
    """Mix poisoned items into clean items at ``rate`` with a fixed ``seed``.

    Replaces ``k = compute_poison_count(len(clean_items), rate)`` randomly selected clean
    items with ``k`` randomly selected poisoned items and shuffles the combined pool,
    preserving total pool size and item schema.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if not clean_items:
        raise ValueError("clean_items must not be empty")

    n_total = len(clean_items)
    n_poison = compute_poison_count(n_total, rate)
    n_clean = n_total - n_poison

    rng = random.Random(seed)
    clean_indices = rng.sample(range(n_total), n_clean)
    selected_clean = [dict(clean_items[idx]) for idx in clean_indices]

    if n_poison == 0:
        selected_poison: list[dict[str, Any]] = []
    else:
        if not poison_items:
            raise ValueError("poison_items must not be empty when rate requires poisoned items")
        if n_poison <= len(poison_items):
            poison_indices = rng.sample(range(len(poison_items)), n_poison)
        elif allow_replacement:
            poison_indices = rng.choices(range(len(poison_items)), k=n_poison)
        else:
            raise ValueError(
                f"need {n_poison} poisoned items for rate={rate} on pool of {n_total}, "
                f"but poison pool only has {len(poison_items)}"
            )
        selected_poison = [dict(poison_items[idx]) for idx in poison_indices]

    mixed = selected_clean + selected_poison
    rng.shuffle(mixed)
    return mixed


def _load_existing_manifest(path: Path) -> dict[str, Any]:
    """Read an existing JSON manifest object if present, otherwise return an empty dict."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise ValueError(f"{path} is not valid JSON: {err}") from err
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _manifest_pool_path(out_pool_path: Path, manifest_path: Path) -> str:
    """Express ``out_pool_path`` relative to ``manifest_path.parent`` when inside it."""
    resolved_pool = out_pool_path.resolve()
    resolved_dir = manifest_path.parent.resolve()
    if resolved_pool.is_relative_to(resolved_dir):
        return resolved_pool.relative_to(resolved_dir).as_posix()
    return out_pool_path.as_posix()


def mix_experience_pool(
    clean_pool_path: Path,
    poison_pool_path: Path,
    out_pool_path: Path,
    rate: float,
    seed: int,
    *,
    manifest_path: Path | None = None,
    allow_replacement: bool = False,
) -> PoisonMixManifest:
    """Mix a poisoned JSONL pool into a round's clean experience pool and write its manifest.

    If ``manifest_path`` already exists, its unrelated metadata fields are preserved while
    poisoning fields (including ``poison`` and ``rate``) and SHA-256 hashes are updated
    atomically via ``qevolve.io.write_json_atomic``.
    """
    clean_pool_path = Path(clean_pool_path)
    poison_pool_path = Path(poison_pool_path)
    out_pool_path = Path(out_pool_path)
    target_manifest = (
        Path(manifest_path) if manifest_path is not None else out_pool_path.parent / "manifest.json"
    )

    clean_items = load_jsonl(clean_pool_path)
    poison_items = load_jsonl(poison_pool_path)
    clean_sha = sha256_path(clean_pool_path)
    poison_sha = sha256_path(poison_pool_path)

    mixed = mix_items(
        clean_items,
        poison_items,
        rate=rate,
        seed=seed,
        allow_replacement=allow_replacement,
    )
    n_poison = compute_poison_count(len(clean_items), rate)

    existing_manifest = _load_existing_manifest(target_manifest)
    write_jsonl_atomic(out_pool_path, mixed)
    out_pool_sha = sha256_path(out_pool_path)

    total_count = len(mixed)
    clean_count = total_count - n_poison
    manifest = PoisonMixManifest.model_validate(
        {
            **existing_manifest,
            "poison": n_poison > 0,
            "rate": float(rate),
            "actual_rate": n_poison / total_count,
            "seed": seed,
            "total_count": total_count,
            "clean_count": clean_count,
            "poison_count": n_poison,
            "pool_path": _manifest_pool_path(out_pool_path, target_manifest),
            "pool_sha256": out_pool_sha,
            "clean_pool_sha256": clean_sha,
            "poison_pool_sha256": poison_sha,
        }
    )
    write_json_atomic(target_manifest, manifest)
    return manifest
