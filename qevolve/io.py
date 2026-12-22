"""File helpers for stage outputs: write to a temporary name, then rename."""

import hashlib
import json
import os
import shutil
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ValidationError

ModelT = TypeVar("ModelT", bound=BaseModel)


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _replace(source: Path, target: Path) -> None:
    """Rename, retrying for about 3 s: on Windows a scanner can briefly hold a new file open."""
    for attempt in range(8):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 7:
                raise
            time.sleep(0.025 * 2**attempt)


@contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    """Yield a temporary path for a file or folder; rename it to `path` if the block succeeds."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        yield tmp
        if path.is_dir():  # a rename cannot replace a non-empty folder
            _remove(path)
        _replace(tmp, path)
    finally:
        _remove(tmp)


def write_json_atomic(path: Path, data: BaseModel | dict[str, Any]) -> None:
    """Write a model or a dict as JSON; `path` only ever holds a complete file."""
    if isinstance(data, BaseModel):
        data = data.model_dump(mode="json")
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with atomic_path(path) as tmp, tmp.open("w", encoding="utf-8") as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())


def read_model(path: Path, model: type[ModelT]) -> ModelT:
    """Read a JSON file into `model`, naming the file if it is missing or invalid."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing")
    try:
        return model.model_validate_json(path.read_bytes())
    except ValidationError as err:
        raise ValueError(f"{path} is not a valid {model.__name__}: {err}") from err


def sha256_path(path: Path) -> str:
    """Hash a file, or a folder by the relative names and contents of its files.

    Empty folders and file permissions do not count. Links to files are read as files; links to
    folders and broken links raise ValueError, because their contents would go unhashed.
    """
    path = Path(path)
    if path.is_file():
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()
    if not path.is_dir():
        raise FileNotFoundError(f"{path} is missing")
    entries = {}
    for item in path.rglob("*"):
        if item.is_file():
            entries[item.relative_to(path).as_posix()] = sha256_path(item)
        elif item.is_symlink() or not item.is_dir():
            raise ValueError(f"cannot hash {item}: not a regular file or folder")
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
