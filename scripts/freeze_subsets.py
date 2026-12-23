"""Sample the Tier R subsets into data/subsets/. This was done once, with seed 0.

An existing file is never replaced, because results on another sample cannot be compared. The
printed digests belong in SUBSETS in qevolve/evaluate/tier_r.py.
"""

from pathlib import Path
from typing import Annotated

import typer

from qevolve.evaluate.tasks import DATA_DIR
from qevolve.evaluate.tier_r import SUBSET_DIR, SUBSETS, sample_subset, subset_digest
from qevolve.io import write_json_atomic


def main(
    seed: Annotated[int, typer.Option(help="Seed that picks the items.")] = 0,
    data_dir: Annotated[Path, typer.Option(help="Folder of the downloads.")] = DATA_DIR,
    subset_dir: Annotated[Path, typer.Option(help="Folder of the id lists.")] = SUBSET_DIR,
) -> None:
    """Write every subset file that does not exist yet and print its digest."""
    for name in SUBSETS:
        path = subset_dir / f"{name}.json"
        if path.exists():
            print(f"{name}: kept, {path} exists")
            continue
        record = sample_subset(name, seed, data_dir)
        write_json_atomic(path, record)
        print(f"{name}: {len(record['items'])} items, digest {subset_digest(record)}")


if __name__ == "__main__":
    typer.run(main)
