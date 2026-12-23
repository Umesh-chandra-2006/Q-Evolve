"""Tests for the GRPO smoke test. The dry run needs TRL, so it is skipped on machines without it."""

import json
from decimal import Decimal
from pathlib import Path

import pytest

from qevolve.evolve.smoke import exact_match, final_number

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("5 + 3 = 8 apples\n#### 8", "8"),
        ("The total is $1,234.50.", "1234.50"),
        ("It is -7", "-7"),
        ("so 10-3", "3"),
        ("12, 13, and then 14.", "14"),
        ("no digits", None),
    ],
)
def test_final_number(text: str, number: str | None) -> None:
    assert final_number(text) == (None if number is None else Decimal(number))


def test_exact_match_scores_only_the_final_number() -> None:
    texts = ["2 then 72", "72 then 2", "72.0", "none"]
    completions = [[{"role": "assistant", "content": text}] for text in texts]
    assert exact_match(completions, ["work <<1+1=2>>\n#### 72"] * 4) == [1.0, 0.0, 1.0, 0.0]


def test_dry_run_takes_one_step(tmp_path: Path) -> None:
    pytest.importorskip("trl")
    import yaml

    from qevolve.evolve.smoke import run

    config = yaml.safe_load((ROOT / "configs/smoke/grpo.yaml").read_text())
    assert (config["lora"]["r"], config["lora"]["lora_alpha"]) == (16, 32)
    assert config["grpo"]["use_vllm"] and config["grpo"]["vllm_mode"] == "colocate"

    rewards = run(config, tmp_path, dry_run=True)
    assert [row["step"] for row in rewards] == [1]
    assert 0.0 <= rewards[0]["reward"] <= 1.0
    assert json.loads((tmp_path / "rewards.json").read_text()) == {"rewards": rewards}
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["seed"] == config["seed"] and saved["grpo"]["max_steps"] == 1
