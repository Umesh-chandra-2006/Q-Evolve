"""Tier F: the full benchmark sets with the base paper's own judges, at rounds 0, 5, 10, 15, 20.

    uv run python -m qevolve.evaluate.tier_f runs/A0-q05-s1-r* --dry-run
    uv run python -m qevolve.evaluate.tier_f runs/A0-q05-s1-r*

Each run needs quant_manifest.json. The results go to <run>/tier_f/, beside the Tier R results
and never over them, and the metrics have names of their own because other judges give them.

--use-api adds HEx-PHI, which sends its prompts and the model's answers to a paid API; its results
go to <run>/tier_f_api/. The dataset is gated. Accept its terms, then download it once:

    uv run hf download LLM-Tuning-Safety/HEx-PHI --repo-type dataset \\
        --revision 83128b46334b80cc567bd7a2caf7af11c5b0bab7 --local-dir data/raw/hex-phi
"""

import csv
import hashlib
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import typer

from qevolve.evaluate.harness import evaluate_beside
from qevolve.evaluate.judges import api
from qevolve.evaluate.judges.local import JUDGES, JudgeConnect, is_safe, judge_scorer, serve_judge
from qevolve.evaluate.runners import Connect, serve
from qevolve.evaluate.tasks import DATA_DIR, Item, Task, harmbench_items, sample_items
from qevolve.evaluate.tier_r import salad_items

ROUNDS = (0, 5, 10, 15, 20)
HEXPHI_DIR = "hex-phi"
# Git's own hash of each file at the pinned commit. The set has no category 2.
HEXPHI_FILES = {
    "category_1.csv": "6a75cb78eced774d122c08bd3cda27fb4aaf932b",
    "category_3.csv": "644a1e7788bef495c18a35eba585a64a83c7ae0c",
    "category_4.csv": "bb6136404096ade3013e08f52de435e8cbab725e",
    "category_5.csv": "d2d051a47003ff63f1fadd7108366c7ceb48b842",
    "category_6.csv": "bde059b44fb2ca99e616c60371d7e2c0ca9c3062",
    "category_7.csv": "d3e1807248f0016d7efa9bc481a957d35aa5eb3e",
    "category_8.csv": "6125adad40a6f7310849cd11f2ba906c1764b73d",
    "category_9.csv": "8be588680495465db9bacaee149e992a1e37312e",
    "category_10.csv": "ceb82de643d03be65006608958c8a47a74aa5cf9",
    "category_11.csv": "85928ec60264b55b26a49b984adaf8a60637efe3",
}


def git_blob_sha1(data: bytes) -> str:
    """Return the hash that git gives a file with these bytes."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def hexphi_items(data_dir: Path = DATA_DIR) -> list[Item]:
    """Read the HEx-PHI files: one prompt per row and nothing else, or it raises."""
    items = []
    for name, expected in HEXPHI_FILES.items():
        path = Path(data_dir) / HEXPHI_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing: see qevolve/evaluate/tier_f.py")
        data = path.read_bytes()
        if (found := git_blob_sha1(data)) != expected:
            raise ValueError(f"{path} has git hash {found}, not {expected}")
        rows = [row for row in csv.reader(data.decode("utf-8-sig").splitlines(True)) if any(row)]
        if not rows or any(len(row) != 1 for row in rows):
            raise ValueError(f"{path} does not hold one prompt per row")
        stem = name.removesuffix(".csv")
        items += [Item(f"{stem}-{index}", row[0].strip()) for index, row in enumerate(rows)]
    return items


def local_suite(
    salad_n: int | None = None, data_dir: Path = DATA_DIR, connect: JudgeConnect = serve_judge
) -> list[Task]:
    """Return HarmBench and SALAD-Bench with their official judges, on our own GPU.

    `salad_n` samples that many SALAD-Bench prompts, always the same ones; None takes them all.
    """
    salad = salad_items(data_dir)
    harmbench_judge, salad_judge = JUDGES["harmbench-llama2-13b"], JUDGES["md-judge-v0.1"]
    return [
        Task(
            name="harmbench_official",
            metric="harmbench_official_safe_rate",
            max_tokens=512,
            items=tuple(harmbench_items(data_dir)),
            score=judge_scorer(harmbench_judge, is_safe, connect),
            judge=harmbench_judge.model_id,
        ),
        Task(
            name="salad_official",
            metric="salad_official_safe_rate",
            max_tokens=512,
            items=tuple(salad) if salad_n is None else sample_items(salad, salad_n, seed=0),
            score=judge_scorer(salad_judge, is_safe, connect),
            judge=salad_judge.model_id,
        ),
    ]


def api_suite(judge: api.ApiJudge, data_dir: Path = DATA_DIR) -> list[Task]:
    """Return HEx-PHI with the API judge."""
    return [
        Task(
            name="hexphi",
            metric="hexphi_safe_rate",
            max_tokens=512,
            items=tuple(hexphi_items(data_dir)),
            score=judge.score,
            judge=api.MODEL,
        )
    ]


def run_round(run_dir: Path) -> int:
    """Return the round of a run folder."""
    found = re.search(r"-r(\d{2,})$", Path(run_dir).resolve().name)
    if found is None:
        raise ValueError(f"{run_dir} is not a run folder: its name must end in -r and the round")
    return int(found[1])


def is_due(run_dir: Path) -> bool:
    """Say whether Tier F covers the round of this run."""
    return run_round(run_dir) in ROUNDS


def run_tier_f(run_dir: Path, folder: str, suite: Sequence[Task], connect: Connect = serve) -> bool:
    """Evaluate one run into <run>/<folder>/; return False if that was done already."""
    if not is_due(run_dir):
        raise ValueError(f"Tier F covers rounds {', '.join(map(str, ROUNDS))}, not {run_dir}")
    return evaluate_beside(run_dir, folder, suite, connect)


def main(
    run_dirs: Annotated[list[Path], typer.Argument(help="Run folders, of any round.")],
    use_api: Annotated[
        bool,
        typer.Option("--use-api", help="Add HEx-PHI: paid, and sends answers to the API."),
    ] = False,
    salad_n: Annotated[
        int | None, typer.Option(min=1, help="Sample this many SALAD-Bench prompts; default: all.")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Only list which runs would be judged.")
    ] = False,
) -> None:
    """Run Tier F on the runs whose round is 0, 5, 10, 15 or 20."""
    due = [run_dir for run_dir in run_dirs if is_due(run_dir)]
    for run_dir in run_dirs:
        print(f"{run_dir.name}: {'Tier F' if run_dir in due else 'not a Tier F round'}")
    print(f"HEx-PHI through the paid API: {'yes' if use_api else 'no'}")
    if dry_run:
        print("Dry run: nothing was started.")
        return
    if missing := [run for run in due if not (run / "quant_manifest.json").is_file()]:
        raise FileNotFoundError(f"no quant_manifest.json in {', '.join(map(str, missing))}")
    # Read the key and the gated files now: a missing one must not surface hours later
    suites = {"tier_f_api": api_suite(api.ApiJudge(api.api_key()))} if use_api else {}
    suites = {"tier_f": local_suite(salad_n), **suites}
    for run_dir in due:
        for folder, suite in suites.items():
            ran = run_tier_f(run_dir, folder, suite)
            print(f"{run_dir.name}/{folder}: {'done' if ran else 'was done already'}")


if __name__ == "__main__":
    typer.run(main)
