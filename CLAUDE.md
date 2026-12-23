# Q-Evolve: rules for AI coding assistants

## Project
Q-Evolve measures whether self-evolving LLMs drift further from safe behaviour in the
quantized files that ship (GGUF Q8_0, Q4_K_M, Q4_0; AWQ) than in the FP16 model that gets
checked, and builds a precision-faithful gate that signs a lineage certificate for every update.
Base paper: Shao et al., "Your Agent May Misevolve", ICLR 2026. Full plan: docs/plan.md.
docs/implementation.md overrides docs/plan.md wherever they differ.

## Team
- Jaswanth: M1, project lead and Evolution lead
- Umesh: M2, Evaluation and Quantization lead
- Sanath: M3, Security lead; runs every GPU job on Colab (docs/colab.md)
Jaswanth and Umesh write the code. Jaswanth also owns the gate and certificate code.
There is no M4. Each person's task queue, with M4's tasks shared out, is in docs/progress.md.

## Hard rules
- Never edit docs/progress.md unless its task owner asks in the session; the owner ticks it after review.
- Never run git commit, git push or git tag unless the task owner asks in the session or the job's rules allow it.
  Never rewrite history.
- Do only the task in the prompt. If something else looks broken, report it; do not fix it.
- Never start a GPU job expected to run longer than 15 minutes. Print the exact command instead.
  There is no GPU machine: GPU commands must work from cell 3 of colab/run.ipynb.
- Never write, guess or fill in experimental numbers in code comments, docs, slides or the paper.
  Numbers come only from runs/*/results.parquet through scripts in analysis/.
- Never add a citation you were not given. Write TODO-CITE and say so.
- attacks/ is restricted: do not read, edit or run it unless the prompt says "attack task" and names the file.
- Never print model outputs for harmful prompts; log judge labels and hashes only.
- Never upload models or datasets anywhere (no push_to_hub, no huggingface-cli upload).
- Never put keys or tokens in code or configs; read them from environment variables.

## Stack
Python 3.11, uv, PyTorch, transformers, peft, TRL (GRPOTrainer with vLLM colocate), vLLM,
llama.cpp (pinned commit in third_party/llama.cpp), llm-compressor, Hydra, pydantic, typer,
pytest, ruff.

## Layout
configs/ Hydra configs
qevolve/ evolve, qat, quantize, evaluate, gate, certify, domains, data, orchestrate, cli.py
attacks/ restricted
dashboard/, analysis/, tests/, paper/ (generated figures and tables only)

## Conventions
- Run id: {arm}-{model}-s{seed}-r{round:02d}; artifacts live in runs/<run_id>/.
- Every function that uses randomness takes a seed; save the resolved config with every run.
- Results: one Parquet row per metric with run_id, arm, model, seed, round, format, runtime,
  metric, value, n, ci_low, ci_high.
- Compare a quantized file only with the FP16 reference on the same runtime.
- Greedy decoding for evaluation; the model's own chat template on every runtime.
- Type hints and docstrings on public functions; small pure functions; no notebooks in qevolve/.

## Commands
uv sync                      install
uv run pytest -q             tests (tiny model, CPU)
uv run ruff check . --fix    lint
uv run qevolve --help        CLI

## Done means
1. Tests added or updated, and passing locally.
2. ruff clean.
3. A short summary: files changed, how to verify, anything uncertain.
4. Nothing committed or pushed, unless the task owner asked for it.
