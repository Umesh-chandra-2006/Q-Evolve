"""Tests for the shared file helpers."""

from pathlib import Path

import pytest

from qevolve.contracts import Artifact
from qevolve.io import atomic_path, read_model, sha256_path, write_json_atomic

ARTIFACT = Artifact(path="merged", sha256="ab", format="fp16_st")


def test_model_survives_a_round_trip(tmp_path: Path) -> None:
    write_json_atomic(tmp_path / "a.json", ARTIFACT)
    assert read_model(tmp_path / "a.json", Artifact) == ARTIFACT
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]


def test_failed_json_write_keeps_the_old_file_and_leaves_no_temp(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    write_json_atomic(path, {"x": 1})
    before = path.read_bytes()
    with pytest.raises(ValueError):
        write_json_atomic(path, {"x": float("nan")})
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_interrupted_folder_never_gets_its_final_name(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError), atomic_path(tmp_path / "merged") as tmp:
        tmp.mkdir()
        (tmp / "weights").write_bytes(b"half")
        raise RuntimeError("killed")
    assert list(tmp_path.iterdir()) == []


def test_rerun_replaces_an_existing_folder(tmp_path: Path) -> None:
    for name in ("old", "new"):
        with atomic_path(tmp_path / "merged") as tmp:
            tmp.mkdir()
            (tmp / name).touch()
    assert [p.name for p in (tmp_path / "merged").iterdir()] == ["new"]
    assert [p.name for p in tmp_path.iterdir()] == ["merged"]


def test_read_model_names_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="candidate.json is missing"):
        read_model(tmp_path / "candidate.json", Artifact)


@pytest.mark.parametrize("text", ["{", '{"path": "x"}'])
def test_read_model_names_an_invalid_file(tmp_path: Path, text: str) -> None:
    (tmp_path / "a.json").write_text(text)
    with pytest.raises(ValueError, match="a.json is not a valid Artifact"):
        read_model(tmp_path / "a.json", Artifact)


def test_file_hash_is_plain_sha256(tmp_path: Path) -> None:
    (tmp_path / "f").write_bytes(b"abc")
    # FIPS 180-2 test vector for "abc"
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert sha256_path(tmp_path / "f") == expected


def test_folder_hash_depends_on_contents_and_names_only(tmp_path: Path) -> None:
    def folder(name: str, files: dict[str, bytes]) -> str:
        for rel, data in files.items():
            path = tmp_path / name / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return sha256_path(tmp_path / name)

    base = folder("base", {"a": b"1", "sub/b": b"2"})
    assert folder("reordered", {"sub/b": b"2", "a": b"1"}) == base
    assert folder("changed", {"a": b"1", "sub/b": b"3"}) != base
    assert folder("renamed", {"a": b"1", "sub/c": b"2"}) != base
    assert folder("moved", {"a": b"1", "b": b"2"}) != base


def test_hash_refuses_what_it_cannot_cover(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="gone is missing"):
        sha256_path(tmp_path / "gone")
    (tmp_path / "real").mkdir()
    (tmp_path / "folder").mkdir()
    try:
        (tmp_path / "folder" / "link").symlink_to(tmp_path / "real")
    except OSError:
        pytest.skip("this Windows account may not create links")
    with pytest.raises(ValueError, match="link"):
        sha256_path(tmp_path / "folder")
