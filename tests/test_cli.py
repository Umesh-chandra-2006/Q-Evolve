"""Tests for the qevolve command line."""

import pytest
from typer.testing import CliRunner

from qevolve.cli import app

GROUPS = ["quantize", "gate", "cert", "lineage", "round"]


def test_cli_has_exactly_the_five_groups() -> None:
    assert [group.name for group in app.registered_groups] == GROUPS


def test_help_lists_every_group() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    for group in GROUPS:
        assert group in result.output


@pytest.mark.parametrize("group", GROUPS)
def test_group_help_works(group: str) -> None:
    result = CliRunner().invoke(app, [group, "--help"])
    assert result.exit_code == 0
    assert f"qevolve {group}" in result.output
