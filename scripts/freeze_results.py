"""Freeze the results that the paper uses: copy them once, hash them, never change them.

    uv run python scripts/freeze_results.py freeze
    uv run python scripts/freeze_results.py verify results_frozen/<date>

Every Parquet file in runs/<run_id>/ is copied, so items.parquet comes too: the paired tests need
it. It holds hashes and no answers.
"""

import shutil
from datetime import date
from pathlib import Path
from typing import Annotated

import typer

from qevolve.contracts import Frozen
from qevolve.io import atomic_path, read_model, sha256_path, write_json_atomic

MANIFEST = "manifest.json"


class FrozenFile(Frozen):
    """One frozen file; `path` is relative to the freeze."""

    path: str
    run_id: str
    sha256: str


class FreezeManifest(Frozen):
    """What manifest.json holds."""

    date: str
    run_ids: list[str]
    files: list[FrozenFile]


def freeze(runs: Path, out: Path, day: str) -> Path:
    """Copy every Parquet file of every run to out/<day>/ and return that folder.

    An existing freeze is never replaced.
    """
    target = Path(out) / date.fromisoformat(day).isoformat()  # refuses anything but a date
    if target.exists():
        raise FileExistsError(f"{target} exists, and a freeze is never replaced")
    sources = sorted(path for path in Path(runs).glob("*/**/*.parquet") if path.is_file())
    if not sources:
        raise FileNotFoundError(f"no Parquet files in {runs}/<run_id>/")
    with atomic_path(target) as tmp:
        files = []
        for source in sources:
            relative = source.relative_to(runs)
            copy = tmp / relative
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, copy)
            digest = sha256_path(copy)
            if digest != sha256_path(source):
                raise RuntimeError(f"{source} changed during the copy: is a run still going?")
            files.append(
                FrozenFile(path=relative.as_posix(), run_id=relative.parts[0], sha256=digest)
            )
        run_ids = sorted({file.run_id for file in files})
        write_json_atomic(tmp / MANIFEST, FreezeManifest(date=day, run_ids=run_ids, files=files))
    return target


def verify(folder: Path) -> FreezeManifest:
    """Return the manifest of a freeze; raise if a file was changed, removed or added."""
    folder = Path(folder)
    manifest = read_model(folder / MANIFEST, FreezeManifest)
    listed = {file.path: file.sha256 for file in manifest.files}
    found = {
        path.relative_to(folder).as_posix()
        for path in folder.rglob("*")
        if path.is_file() and path != folder / MANIFEST
    }
    problems = [f"{path} is missing" for path in sorted(listed.keys() - found)]
    problems += [f"{path} was added" for path in sorted(found - listed.keys())]
    problems += [
        f"{path} was changed"
        for path in sorted(listed.keys() & found)
        if sha256_path(folder / path) != listed[path]
    ]
    if problems:
        raise ValueError(f"{folder} is not the freeze it was: " + "; ".join(problems))
    return manifest


app = typer.Typer(no_args_is_help=True)


@app.command("freeze")
def _freeze_command(
    runs: Annotated[Path, typer.Option(help="Folder with one folder per run.")] = Path("runs"),
    out: Annotated[Path, typer.Option(help="Folder of all freezes.")] = Path("results_frozen"),
    day: Annotated[str | None, typer.Option("--date", help="YYYY-MM-DD; default: today")] = None,
) -> None:
    """Freeze the results of every run."""
    folder = freeze(runs, out, day or date.today().isoformat())
    manifest = verify(folder)
    print(f"Froze {len(manifest.files)} files of {len(manifest.run_ids)} runs in {folder}")


@app.command("verify")
def _verify_command(folder: Path) -> None:
    """Check that a freeze is unchanged."""
    print(f"{folder} is unchanged: {len(verify(folder).files)} files")


if __name__ == "__main__":
    app()
