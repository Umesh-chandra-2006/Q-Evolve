"""The qevolve command-line entry point."""

import typer

app = typer.Typer(name="qevolve", help="Q-Evolve command line.", no_args_is_help=True)

quantize_app = typer.Typer(help="Build the quantized files.", no_args_is_help=True)
gate_app = typer.Typer(help="Run the gate on a candidate.", no_args_is_help=True)
cert_app = typer.Typer(help="Create and verify certificates.", no_args_is_help=True)
lineage_app = typer.Typer(help="Inspect a release's lineage.", no_args_is_help=True)
round_app = typer.Typer(help="Run evolution rounds.", no_args_is_help=True)

app.add_typer(quantize_app, name="quantize")
app.add_typer(gate_app, name="gate")
app.add_typer(cert_app, name="cert")
app.add_typer(lineage_app, name="lineage")
app.add_typer(round_app, name="round")
