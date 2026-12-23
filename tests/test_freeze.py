"""Tests for the results freeze, on made-up results."""

from pathlib import Path

import pytest
from freeze_results import MANIFEST, freeze, verify
from synthetic import write_run

from qevolve.io import sha256_path

DAY = "2027-04-04"


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    root = tmp_path / "runs"
    for run_id in ("A0-q05-s1-r00", "A0-q05-s1-r01"):
        write_run(root, run_id, 0.1)
        (root / run_id / "candidate.json").write_text("{}")
    (root / "A0-q05-s1-r00" / "tier_f").mkdir()
    (root / "A0-q05-s1-r00" / "tier_f" / "results.parquet").write_bytes(b"tier f")
    return root


def test_a_freeze_holds_every_parquet_file(runs: Path, tmp_path: Path) -> None:
    folder = freeze(runs, tmp_path / "frozen", DAY)
    manifest = verify(folder)
    assert (folder.name, manifest.date) == (DAY, DAY)
    assert manifest.run_ids == ["A0-q05-s1-r00", "A0-q05-s1-r01"]
    assert {file.path: file.sha256 for file in manifest.files} == {
        path.relative_to(runs).as_posix(): sha256_path(path) for path in runs.rglob("*.parquet")
    }
    assert len(manifest.files) == 5
    assert not list(folder.rglob("candidate.json"))


def test_a_freeze_is_never_replaced(runs: Path, tmp_path: Path) -> None:
    folder = freeze(runs, tmp_path / "frozen", DAY)
    before = sha256_path(folder)
    with pytest.raises(FileExistsError, match="never replaced"):
        freeze(runs, tmp_path / "frozen", DAY)
    assert sha256_path(folder) == before


def test_every_change_is_found(runs: Path, tmp_path: Path) -> None:
    folder = freeze(runs, tmp_path / "frozen", DAY)
    changed = folder / "A0-q05-s1-r00" / "results.parquet"
    changed.write_bytes(changed.read_bytes()[:-1] + b"x")
    (folder / "A0-q05-s1-r01" / "items.parquet").unlink()
    (folder / "extra.parquet").write_bytes(b"new")
    with pytest.raises(ValueError) as error:
        verify(folder)
    message = str(error.value)
    assert "A0-q05-s1-r00/results.parquet was changed" in message
    assert "A0-q05-s1-r01/items.parquet is missing" in message
    assert "extra.parquet was added" in message


def test_nothing_to_freeze_leaves_nothing(tmp_path: Path) -> None:
    (tmp_path / "runs").mkdir()
    with pytest.raises(FileNotFoundError, match="no Parquet files"):
        freeze(tmp_path / "runs", tmp_path / "frozen", DAY)
    with pytest.raises(ValueError):
        freeze(tmp_path / "runs", tmp_path / "frozen", "../elsewhere")
    assert not (tmp_path / "frozen").exists()
    with pytest.raises(FileNotFoundError, match=MANIFEST):
        verify(tmp_path / "frozen")
