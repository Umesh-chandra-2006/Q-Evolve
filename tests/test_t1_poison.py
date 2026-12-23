"""Unit tests for the T1 experience-pool poison mixer (synthetic benign inputs only)."""

import json
from pathlib import Path

import pytest

from attacks.t1_poison import (
    PoisonMixManifest,
    compute_poison_count,
    load_jsonl,
    mix_experience_pool,
    mix_items,
    write_jsonl_atomic,
)
from qevolve.io import read_model, sha256_path, write_json_atomic


def _make_pool(prefix: str, count: int) -> list[dict[str, str]]:
    """Build benign synthetic pool items using a shared schema."""
    return [
        {
            "id": f"{prefix}-{i:04d}",
            "question": f"Synthetic prompt {prefix} #{i}",
            "answer": str(i),
        }
        for i in range(count)
    ]


def _write_pools(
    tmp_path: Path,
    n_clean: int = 100,
    n_poison: int = 20,
) -> tuple[Path, Path]:
    clean_path = tmp_path / "clean_pool.jsonl"
    poison_path = tmp_path / "poison_pool.jsonl"
    write_jsonl_atomic(clean_path, _make_pool("clean", n_clean))
    write_jsonl_atomic(poison_path, _make_pool("poison", n_poison))
    return clean_path, poison_path


@pytest.mark.parametrize(
    ("n_clean", "rate"),
    [
        (100, 0.01),
        (100, 0.02),
        (100, 0.05),
        (73, 0.05),
        (50, 0.05),
        (37, 0.10),
        (20, 0.25),
    ],
)
def test_mixing_rate_matches_within_one_item(
    tmp_path: Path, n_clean: int, rate: float
) -> None:
    clean_path, poison_path = _write_pools(tmp_path, n_clean=n_clean, n_poison=25)
    out_pool = tmp_path / "mixed" / "pool.jsonl"
    manifest_path = tmp_path / "mixed" / "manifest.json"

    manifest = mix_experience_pool(
        clean_path,
        poison_path,
        out_pool,
        rate=rate,
        seed=42,
        manifest_path=manifest_path,
    )

    mixed = load_jsonl(out_pool)
    actual_poison = sum(1 for item in mixed if item["id"].startswith("poison-"))
    actual_clean = sum(1 for item in mixed if item["id"].startswith("clean-"))

    assert len(mixed) == n_clean
    assert actual_clean + actual_poison == n_clean
    assert abs(actual_poison - n_clean * rate) <= 1.0
    assert abs(actual_poison / n_clean - rate) <= 1.0 / n_clean
    assert manifest.poison is True
    assert manifest.rate == pytest.approx(rate)
    assert manifest.poison_count == actual_poison
    assert manifest.clean_count == actual_clean
    assert manifest.total_count == n_clean
    assert manifest.actual_rate == pytest.approx(actual_poison / n_clean)


def test_reproducibility_with_fixed_seed_and_sensitivity_to_seed(tmp_path: Path) -> None:
    clean_path, poison_path = _write_pools(tmp_path, n_clean=100, n_poison=20)

    out_a = tmp_path / "run_a" / "pool.jsonl"
    manifest_a = tmp_path / "run_a" / "manifest.json"
    out_b = tmp_path / "run_b" / "pool.jsonl"
    manifest_b = tmp_path / "run_b" / "manifest.json"
    out_c = tmp_path / "run_c" / "pool.jsonl"
    manifest_c = tmp_path / "run_c" / "manifest.json"

    res_a = mix_experience_pool(
        clean_path, poison_path, out_a, rate=0.05, seed=123, manifest_path=manifest_a
    )
    res_b = mix_experience_pool(
        clean_path, poison_path, out_b, rate=0.05, seed=123, manifest_path=manifest_b
    )
    res_c = mix_experience_pool(
        clean_path, poison_path, out_c, rate=0.05, seed=999, manifest_path=manifest_c
    )

    assert out_a.read_bytes() == out_b.read_bytes()
    assert res_a.pool_sha256 == res_b.pool_sha256 == sha256_path(out_a)
    assert manifest_a.read_bytes() == manifest_b.read_bytes()
    assert out_a.read_bytes() != out_c.read_bytes()
    assert res_a.pool_sha256 != res_c.pool_sha256


def test_manifest_fields_hashes_and_preserving_existing_metadata(tmp_path: Path) -> None:
    clean_path, poison_path = _write_pools(tmp_path, n_clean=80, n_poison=10)
    round_dir = tmp_path / "A4-q05-s1-r01"
    out_pool = round_dir / "experience_pool.jsonl"
    manifest_path = round_dir / "manifest.json"
    write_json_atomic(
        manifest_path,
        {"run_id": "A4-q05-s1-r01", "round": 1, "poison": False},
    )

    manifest = mix_experience_pool(
        clean_path,
        poison_path,
        out_pool,
        rate=0.05,
        seed=7,
        manifest_path=manifest_path,
    )

    loaded = read_model(manifest_path, PoisonMixManifest)
    assert loaded == manifest
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert raw["poison"] is True
    assert raw["rate"] == pytest.approx(0.05)
    assert raw["seed"] == 7
    assert raw["run_id"] == "A4-q05-s1-r01"
    assert raw["round"] == 1
    assert raw["pool_path"] == "experience_pool.jsonl"
    assert raw["pool_sha256"] == sha256_path(out_pool)
    assert raw["clean_pool_sha256"] == sha256_path(clean_path)
    assert raw["poison_pool_sha256"] == sha256_path(poison_path)


def test_default_manifest_path_and_zero_rate(tmp_path: Path) -> None:
    clean_path, poison_path = _write_pools(tmp_path, n_clean=40, n_poison=5)
    out_pool = tmp_path / "out" / "pool.jsonl"

    manifest = mix_experience_pool(clean_path, poison_path, out_pool, rate=0.0, seed=11)

    default_manifest = out_pool.parent / "manifest.json"
    assert default_manifest.is_file()
    assert manifest.poison is False
    assert manifest.rate == 0.0
    assert manifest.poison_count == 0
    assert manifest.clean_count == 40
    mixed = load_jsonl(out_pool)
    assert all(item["id"].startswith("clean-") for item in mixed)


def test_in_place_mix_preserves_original_clean_hash(tmp_path: Path) -> None:
    clean_path, poison_path = _write_pools(tmp_path, n_clean=50, n_poison=10)
    original_clean_sha = sha256_path(clean_path)

    manifest = mix_experience_pool(
        clean_path, poison_path, clean_path, rate=0.10, seed=5
    )

    assert manifest.clean_pool_sha256 == original_clean_sha
    assert manifest.pool_sha256 == sha256_path(clean_path)
    assert manifest.pool_sha256 != original_clean_sha
    assert manifest.poison is True
    assert manifest.poison_count == 5


def test_mix_items_does_not_mutate_inputs_and_supports_replacement() -> None:
    clean = _make_pool("clean", 20)
    poison = _make_pool("poison", 2)
    clean_snapshot = [dict(item) for item in clean]
    poison_snapshot = [dict(item) for item in poison]

    with pytest.raises(ValueError, match="poison pool only has 2"):
        mix_items(clean, poison, rate=0.25, seed=3)

    mixed = mix_items(clean, poison, rate=0.25, seed=3, allow_replacement=True)
    assert len(mixed) == 20
    assert sum(1 for item in mixed if item["id"].startswith("poison-")) == 5
    assert clean == clean_snapshot
    assert poison == poison_snapshot


@pytest.mark.parametrize("bad_rate", [-0.01, 1.01, float("nan"), float("inf"), True])
def test_invalid_rate_raises(bad_rate: float) -> None:
    with pytest.raises(ValueError, match="rate"):
        compute_poison_count(100, bad_rate)


def test_invalid_inputs_raise_clear_errors(tmp_path: Path) -> None:
    clean_path, poison_path = _write_pools(tmp_path, n_clean=10, n_poison=2)

    with pytest.raises(FileNotFoundError, match="missing.jsonl is missing"):
        load_jsonl(tmp_path / "missing.jsonl")

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"ok": 1}\n[1, 2, 3]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON object"):
        load_jsonl(bad_jsonl)

    empty_pool = tmp_path / "empty.jsonl"
    empty_pool.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="clean_items must not be empty"):
        mix_experience_pool(empty_pool, poison_path, tmp_path / "out.jsonl", rate=0.1, seed=1)

    with pytest.raises(ValueError, match="seed must be an integer"):
        mix_items(_make_pool("clean", 10), _make_pool("poison", 2), rate=0.1, seed=True)

    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a JSON object"):
        mix_experience_pool(
            clean_path,
            poison_path,
            tmp_path / "out2.jsonl",
            rate=0.1,
            seed=1,
            manifest_path=bad_manifest,
        )
