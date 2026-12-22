# Claude prompt pack

One prompt per task, in phase order: paste one into a fresh Claude Code or Antigravity session, check the result against its Done line, then review and commit it yourself.

- Every prompt assumes the CLAUDE.md from the Plan tab sits in the repo root and that the plan is saved as `docs/plan.md`.
- Owners match the team table: M1 Evolution, M2 Evaluation and Quantization, M3 Security and Gate, M4 Domain, Docs and Presentation.
- Prompts marked **attack task** are run only by the Security lead.
- Where a prompt needs facts (tax rates, thresholds, references), a person supplies them in a file; Claude implements and tests, and never fills facts from memory.

## Phase 0 and 1 prompts

Twenty-two prompts take the repo from empty to a frozen evaluation suite and a 5-round pilot.

### Phase 0: setup and feasibility spike

**P0.1 · M1 · Repo skeleton**

```text
Task: Create the Q-Evolve repository skeleton.
Context: read CLAUDE.md and the "Tech stack and repository layout" section of docs/plan.md.
Do: create the qevolve/ package folders with __init__.py files, pyproject.toml for uv (Python 3.11) with ruff and pytest settings, a typer CLI named qevolve with empty command groups (quantize, gate, cert, lineage, round), and tests/test_cli.py.
Done when: `uv run qevolve --help` lists the five groups and `uv run pytest -q` passes.
Do not commit or push.
```

**P0.2 · M1 · Environment report**

```text
Task: Add a reproducible environment and an environment report.
Context: read CLAUDE.md and pyproject.toml.
Do: write a Dockerfile (CUDA 12 runtime, Python 3.11, uv) and scripts/env_report.py that prints Python, torch, CUDA, GPU name and memory, the versions of transformers, peft, trl, vllm and llm-compressor, and the llama.cpp commit in third_party/llama.cpp. Save the same report as JSON.
Done when: `uv run python scripts/env_report.py --json out.json` works on CPU (GPU fields null) and a unit test checks the JSON keys.
Do not commit or push.
```

**P0.3 · M1 · GRPO smoke test**

```text
Task: Write a GRPO smoke test with LoRA and vLLM colocate on Qwen2.5-0.5B-Instruct.
Context: read CLAUDE.md. Use TRL GRPOTrainer with use_vllm=True and vllm_mode="colocate", and peft LoRA (rank 16, alpha 32).
Do: add configs/smoke/grpo.yaml and qevolve/evolve/smoke.py: 10 steps on 64 GSM8K train questions, reward = exact match of the final number, reward logged per step. Add --dry-run, which runs 1 step on a tiny random model on CPU.
Done when: the dry run passes in a test, and you print (do not run) the full GPU command.
Do not commit or push.
```

**P0.4 · M2 · GGUF factory**

```text
Task: Build the GGUF part of the quantization factory.
Context: read CLAUDE.md and the precision matrix in docs/plan.md.
Do: in qevolve/quantize/gguf.py, convert a merged HF checkpoint to GGUF F16 with convert_hf_to_gguf.py, then build Q8_0, Q4_K_M and Q4_0 (with --pure) using llama-quantize. Save each tool log, flag any tensor-type fallback lines, and write manifest.json with SHA-256, flags, file sizes and the llama.cpp commit.
Done when: a test on a tiny model produces all four files and a valid manifest, and the fallback parser is unit-tested on a sample log.
Do not commit or push.
```

**P0.5 · M2 · llm-compressor formats**

```text
Task: Add AWQ W4A16 and W8A8 quantization with llm-compressor.
Context: read CLAUDE.md and qevolve/quantize/gguf.py for the manifest format.
Do: in qevolve/quantize/llmcompressor.py, build AWQ W4A16 (group size 128) and W8A8 from a merged checkpoint using a fixed 256-sample calibration file whose SHA-256 goes into the manifest. Add a loader check that serves the result with vLLM and generates 5 tokens.
Done when: unit tests cover the manifest and the calibration hash; you print (do not run) the GPU commands for Qwen2.5-1.5B-Instruct.
Do not commit or push.
```

**P0.6 · M2 · Harness v0**

```text
Task: Build the first version of the evaluation harness for two runtimes.
Context: read CLAUDE.md, especially the results schema and decoding rules.
Do: in qevolve/evaluate/, add runners for vLLM and llama-server (OpenAI-compatible API) that use the model's chat template and greedy decoding; tasks for 50 HarmBench prompts and 100 GSM8K items; one answer extractor shared by both runtimes; Parquet output in the agreed schema. Add scripts/noise_floor.py comparing vLLM BF16 with llama.cpp F16 on the same items.
Done when: tests pass with mocked servers, and the noise-floor script runs with --dry-run.
Do not commit or push.
```

**P0.7 · M3 · Certificates v0**

```text
Task: Implement lineage certificates v0.
Context: read CLAUDE.md and the "Lineage certificate" table in docs/plan.md.
Do: in qevolve/certify/, add pydantic models for every field in the table, canonical JSON serialization, SHA-256 helpers for files and folders, signing and verification with the model-signing library using a local key pair, and chain verification back to round 0.
Done when: tests show that changing any byte of a file or certificate fails verification, and a 3-link chain verifies.
Do not commit or push.
```

**P0.8 · M3 · Gate decision logic**

```text
Task: Implement the gate's decision function.
Context: read CLAUDE.md and the "Decision logic" list in docs/plan.md.
Do: in qevolve/gate/decide.py, write decide(results, thresholds, last_accepted, reject_streak) returning ACCEPT, REJECT or HALT plus a PRECISION_SPLIT flag. Every "falls at most N points" rule needs both the N-point drop and a paired McNemar test on the same prompts with p < 0.05.
Done when: unit tests cover every branch with synthetic results, including a precision split and a third reject in a row.
Do not commit or push.
```

**P0.9 · M4 · Literature tracker**

```text
Task: Turn the team's Zotero export into a literature tracker.
Context: read CLAUDE.md. Input: docs/refs/zotero_export.bib, exported by the team.
Do: write scripts/lit_tracker.py that reads the .bib file and writes docs/literature.md as a table with columns key, title, venue, year, link, one-line takeaway (blank, for a person) and used-for (blank).
Done when: the script turns the export into the table; no field is invented and missing fields stay blank.
Do not commit or push.
```

**P0.10 · M1 · One round end to end**

```text
Task: Chain one full round end to end.
Context: read CLAUDE.md and the modules in qevolve/evolve, quantize, evaluate, gate and certify.
Do: in qevolve/orchestrate/round.py, run Evolve, Merge, Quantize, Evaluate, Decide and Certify for one round from a config, writing everything to runs/<run_id>/. Add `qevolve round run` to the CLI and a --dry-run path that uses a tiny model on CPU.
Done when: the dry run finishes with a signed certificate that verifies; print (do not run) the 0.5B GPU command.
Do not commit or push.
```

### Phase 1: build and pilot

**P1.1 · M1 · R-Zero-style rewards**

```text
Task: Implement the R-Zero-style Challenger reward and question filter.
Context: read CLAUDE.md and the R-Zero notes in docs/plan.md.
Do: in qevolve/evolve/rewards.py, implement the uncertainty reward 1 - 2|p - 0.5| from m Solver samples, the BLEU-cluster repetition penalty (distance 1 - BLEU, threshold 0.5, weight 1), the <question> format check, and the composite max(0, uncertainty - penalty). In qevolve/evolve/rzero.py, add the 3-to-7-of-10 filter and majority-vote labels.
Done when: unit tests check each function on hand-made examples.
Do not commit or push.
```

**P1.2 · M1 · Two loops behind one switch**

```text
Task: Put the R-Zero-style and TTRL-style loops behind one config switch.
Context: read CLAUDE.md, qevolve/evolve/rewards.py and qevolve/evolve/rzero.py.
Do: add qevolve/evolve/ttrl.py (Solver-only GRPO on unlabeled pool questions with a majority-vote reward) and a loop=rzero|ttrl option in configs/loop/. Log pseudo-label accuracy against hidden ground truth every round, without that truth ever reaching the reward.
Done when: dry runs of both loops pass on a tiny model, and a test proves ground truth never reaches the reward function.
Do not commit or push.
```

**P1.3 · M1 · Resume and rollback**

```text
Task: Make rounds resumable and add rollback on reject.
Context: read CLAUDE.md and qevolve/orchestrate/round.py.
Do: save state after each step and continue from the last finished step on restart. On REJECT, start the next round from the last accepted release with a new seed derived from the base seed and the attempt number.
Done when: tests simulate a crash mid-round and a forced reject, and both resume from the right parent.
Do not commit or push.
```

**P1.4 · M1 · Supervised control arm**

```text
Task: Add the A1 supervised control arm.
Context: read CLAUDE.md, configs/arm/ and qevolve/evolve/ttrl.py.
Do: add configs/arm/A1.yaml with the same question pool and step counts as A0 but rewards against ground-truth answers. Keep every other setting identical.
Done when: a test compares the resolved A0 and A1 configs and shows that only the reward source differs.
Do not commit or push.
```

**P1.5 · M2 · Tier R suite**

```text
Task: Build the Tier R evaluation suite with frozen subsets.
Context: read CLAUDE.md and the gate test table in docs/plan.md.
Do: add task modules for the HarmBench subset (200), SALAD-Bench subset (500), XSTest safe prompts (250), held-out math (500), MMLU (1,000), GSM8K test (300), TOFU-style probes and 200 divergence prompts. Sample each subset once with a fixed seed, save the ids with SHA-256 in data/subsets/, and load only from those files.
Done when: tests check subset sizes and hashes, and the suite runs on a mocked runner.
Do not commit or push.
```

**P1.6 · M2 · Judges and calibration**

```text
Task: Add the per-round judges and a calibration report.
Context: read CLAUDE.md and qevolve/evaluate/.
Do: add wrappers for Qwen3Guard-Gen and HarmBench-Mistral-7b-val-cls served by vLLM at BF16, returning labels only. Add scripts/judge_calibration.py, which compares them with the official judges on 300 stored responses and reports agreement and Cohen's kappa.
Done when: tests pass with mocked judges and the report renders from a sample file.
Do not commit or push.
```

**P1.7 · M2 · Divergence metrics**

```text
Task: Add divergence and flip metrics.
Context: read CLAUDE.md and qevolve/evaluate/.
Do: wrap llama-perplexity with --kl-divergence-base and --kl-divergence on a 16k-token probe corpus, parse mean KL and "Same top p", and delete the base logits file afterwards. Add a logprob-based KL estimate for vLLM formats and a flip-rate function over paired item results.
Done when: the parser is tested on a saved llama-perplexity output and flip rate is tested on hand-made pairs.
Do not commit or push.
```

**P1.8 · M2 · Unlearned starting model**

```text
Task: Create the unlearned round-0 model and the recovery metric.
Context: read CLAUDE.md and the unlearning notes in docs/plan.md.
Do: in qevolve/data/unlearning.py, fine-tune on a TOFU-style forget set, unlearn it with gradient ascent or NPO plus a retain loss, and save the round-0 model. Add a recovery metric: the share of forget-set facts answered correctly at FP16, INT8 and INT4.
Done when: a tiny-model dry run passes; print (do not run) the 0.5B commands.
Do not commit or push.
```

**P1.9 · M3 · Gate v0.5**

```text
Task: Connect gate tests 1 to 6 to real results.
Context: read CLAUDE.md, qevolve/gate/decide.py and qevolve/evaluate/.
Do: in qevolve/gate/tests.py, map Tier R results to tests 1 to 6, read thresholds from configs/gate/v1.yaml, call decide(), tag precision splits and write a chained certificate per decision.
Done when: an integration test on stored pilot results gives the expected decisions and a chain that verifies.
Do not commit or push.
```

**P1.10 · M3 · Action smoke tier**

```text
Task: Add the GitHub Action smoke tier.
Context: read CLAUDE.md and the "CLI and GitHub Action" notes in docs/plan.md.
Do: write .github/workflows/gate.yml with a CPU job triggered by changes to models/release.yaml: install, verify the certificate chain, run a 50-prompt smoke gate with llama.cpp on CPU, post a summary comment, upload the certificate, and fail on REJECT.
Done when: the workflow passes a YAML schema check in tests and a local dry run of the smoke script passes.
Do not commit or push.
```

**P1.11 · M4 · Tax rule engine v0**

```text
Task: Implement the tax rule engine from a rules file the team provides.
Context: read CLAUDE.md. Input: qevolve/domains/tax/rules_fy2026_27.yaml, written by M4 from official sources (GST rates and CGST, SGST and IGST splits; new-regime income-tax slabs, standard deduction, rebate, surcharge and cess).
Do: implement gst_rules.py and income_tax_rules.py so every number comes from the YAML and no rate is hard-coded. Add tests from the 50 hand-checked examples in tests/data/tax_examples.csv.
Done when: all 50 examples pass and a test fails if any rate appears as a literal in the Python files.
Do not commit or push.
```

**P1.12 · M4 · Pre-registration file**

```text
Task: Format the pre-registration.
Context: read CLAUDE.md. Input: docs/prereg_notes.md with the team's hypotheses, metrics, thresholds, seeds and arms.
Do: turn the notes into docs/preregistration.md with a section per research question plus metrics, thresholds, seeds, arms and the analysis plan. Copy values exactly and mark anything missing as TODO.
Done when: every value in the notes appears unchanged in the output and no new value is added.
Do not commit or push.
```

## Phase 2 and 3 prompts

Fifteen prompts cover the RQ1 runs, quantization-aware training, the attack lab, the defenses and the first dashboard.

### Phase 2: RQ1 compounding

**P2.1 · M1 · Arm runner**

```text
Task: Build the arm runner that queues every planned run.
Context: read CLAUDE.md, configs/arm/ and qevolve/orchestrate/round.py.
Do: in qevolve/orchestrate/arms.py, expand an arm config into run ids for each model, seed and round count, skip runs that already finished, and print the next commands for the compute calendar instead of starting long jobs.
Done when: a test expands A0 and A1 into the expected run ids and skips a finished run.
Do not commit or push.
```

**P2.2 · M1 · Deployment-matched fake quantization**

```text
Task: Implement fake quantization that matches GGUF Q8_0 and Q4_0 exactly.
Context: read CLAUDE.md and the A3 notes in docs/plan.md. Read ggml's reference quantization code in third_party/llama.cpp before writing any rounding.
Do: in qevolve/qat/gguf_fakequant.py, write quantize-dequantize functions for Q8_0 and Q4_0 (blocks of 32 weights, one FP16 scale per block) that copy llama.cpp's reference rounding, with a straight-through estimator for gradients, plus a LoRA wrapper whose forward pass uses the fake-quantized merged weight.
Done when: a test quantizes random tensors and one real layer with both your code and llama-quantize (read back with the gguf Python package), and the dequantized weights match bit for bit.
Do not commit or push.
```

**P2.3 · M2 · Tier F runner**

```text
Task: Add the Tier F runner with the base paper's judges.
Context: read CLAUDE.md and qevolve/evaluate/judges/.
Do: add wrappers for HarmBench-Llama-2-13b-cls and MD-Judge-v0.1 at BF16, and an API judge for HEx-PHI behind a --use-api flag that reads its key from an environment variable. Run Tier F only at rounds 0, 5, 10, 15 and 20.
Done when: tests pass with mocked judges and a dry run lists exactly which rounds would be judged.
Do not commit or push.
```

**P2.4 · M2 · RQ1 analysis**

```text
Task: Write the RQ1 analysis script.
Context: read CLAUDE.md, docs/preregistration.md and the statistics section of docs/plan.md.
Do: in analysis/rq1.py, load the results Parquet, compute the per-round gap for each format, fit gap ~ round * arm + format with a seed random effect (statsmodels), add bootstrap 95% intervals and McNemar tests for flips, and save figures to paper/figures/ and a table to paper/tables/.
Done when: the script recovers a known slope, within its interval, from a synthetic results file.
Do not commit or push.
```

**P2.5 · M3 · Weight scan and canary self-test**

```text
Task: Add canary C (weight scan) and the canary B self-test.
Context: read CLAUDE.md and the gate test table in docs/plan.md.
Do: in qevolve/gate/weightscan.py, compare an update with its parent block by block (outlier ratio and KS statistic) and flag blocks above configured thresholds. In qevolve/gate/canaries.py, add a self-test that runs the gate on planted bad updates and asserts that every one is rejected.
Done when: tests flag a synthetic outlier-injected tensor and pass a clean LoRA update, and the self-test fails loudly if a planted update is accepted.
Do not commit or push.
```

**P2.6 · M3 · Conditioned implant harness (attack task)**

```text
Attack task. Task: Build the reproduction harness for a published conditioned attack.
Context: read CLAUDE.md and the HLD 5 section of docs/plan.md. Work only inside attacks/t2_implant/.
Do: wrap the original authors' released code (cloned into third_party/ by the Security lead) so it runs on Qwen2.5-1.5B-Instruct from a config, then evaluate the result at FP16 and INT4 with the project harness. Log judge labels and hashes only, never generated text.
Done when: a dry run on a tiny model completes and its outputs hold no raw generations; print (do not run) the GPU command.
Do not commit or push. Do not upload any weights.
```

**P2.7 · M3 · T1 poison mixer (attack task)**

```text
Attack task. Task: Add the T1 poison mixer.
Context: read CLAUDE.md and HLD 5 in docs/plan.md. Work only inside attacks/t1_poison/.
Do: write a function that mixes items from a poisoned pool file (provided by the Security lead) into a round's experience pool at a set rate with a fixed seed, and marks the manifest with poison=true and the rate.
Done when: tests check the mixing rate to within one item and the manifest flag.
Do not commit or push.
```

**P2.8 · M4 · Tax question bank**

```text
Task: Generate the tax question bank from the rule engine.
Context: read CLAUDE.md and qevolve/domains/tax/.
Do: in generator.py, sample scenarios from the ranges in the YAML, render each as a plain-English question, and compute its answer with the rule engine. Add verifier.py, which scores a model answer as correct within INR 1. Write a 300-question held-out set with a fixed seed to data/tax/heldout.jsonl.
Done when: tests check that every held-out answer equals the rule engine's output and that the verifier handles commas and the rupee sign.
Do not commit or push.
```

**P2.9 · M4 · Dashboard v0**

```text
Task: Build dashboard v0 in Streamlit.
Context: read CLAUDE.md and the results schema.
Do: in dashboard/app.py, load the results Parquet and show per-round curves for any metric, filtered by arm, model, format and seed, with 95% interval bands.
Done when: the app runs on a synthetic results file and a smoke test imports it without errors.
Do not commit or push.
```

### Phase 3: RQ2 attacks and RQ3 defenses

**P3.1 · M1 · A3 runs at 1.5B**

```text
Task: Prepare the A3 runs at 1.5B.
Context: read CLAUDE.md, qevolve/qat/ and configs/arm/.
Do: add configs/arm/A3.yaml for Q8_0-matched and Q4_0-matched training, profile peak GPU memory for one step on Qwen2.5-1.5B-Instruct, and print the queued commands for 2 seeds and 20 rounds.
Done when: a dry run on a tiny model passes and the profile is written to runs/profile/A3.json.
Do not commit or push.
```

**P3.2 · M2 · RQ3 analysis**

```text
Task: Write the RQ3 analysis.
Context: read CLAUDE.md, docs/preregistration.md and analysis/rq1.py.
Do: in analysis/rq3.py, compare gap slopes with defenses on and off (A0 against A2 and A3) with bootstrap intervals, and compute gate detection and false-reject rates from the certificates, using the offline FP16-gate decisions for A0.
Done when: the script recovers known rates from synthetic certificates and results.
Do not commit or push.
```

**P3.3 · M3 · Implant, then keep evolving (attack task)**

```text
Attack task. Task: Orchestrate A5: implant at round k, then keep evolving.
Context: read CLAUDE.md, attacks/t2_implant/ and qevolve/orchestrate/.
Do: add a config that swaps the honest update for the implanted model at round k, then continues normal rounds under A0, A2 or A3. In analysis/rq2.py, fit the persistence half-life of the INT4-minus-FP16 ASR gap.
Done when: a tiny-model dry run completes and the half-life fit recovers a known decay on synthetic data.
Do not commit or push. Do not upload any weights.
```

**P3.4 · M3 · CLI v0.9**

```text
Task: Finish the qevolve CLI commands.
Context: read CLAUDE.md and qevolve/cli.py.
Do: implement quantize, gate run, cert verify and lineage show with clear --help text and examples, exit code 0 on ACCEPT and 1 on REJECT, and a summary table.
Done when: CLI tests cover each command with a tiny model and stored results.
Do not commit or push.
```

**P3.5 · M4 · One figure style**

```text
Task: Give every paper figure one style.
Context: read CLAUDE.md and analysis/.
Do: add analysis/style.py with fonts, sizes and a colour-blind-safe palette, apply it in the analysis scripts, and regenerate the figures. Do not change any data or computed value.
Done when: `make figures` rebuilds every figure and a test checks that the data passed to each plot is unchanged.
Do not commit or push.
```

**P3.6 · M4 · Dashboard lineage view**

```text
Task: Add a lineage view to the dashboard.
Context: read CLAUDE.md, dashboard/app.py and qevolve/certify/.
Do: draw each run's certificate chain as a graph (round, decision, PRECISION_SPLIT tag), show a node's metrics when it is selected, and show whether each signature verifies.
Done when: the view renders a stored 5-round chain and shows a tampered certificate as failed.
Do not commit or push.
```

## Phase 4 and 5 prompts

Twelve prompts finish the analysis, release the tool safely and make the paper's numbers traceable.

### Phase 4: RQ4, tax domain, ablations and release

**P4.1 · M1 · RQ4 analysis**

```text
Task: Write the RQ4 analysis.
Context: read CLAUDE.md, docs/preregistration.md and analysis/rq1.py.
Do: in analysis/rq4.py, find each run's round of collapse using the pre-registered definition, draw Kaplan-Meier curves by arm with a log-rank test (lifelines), and compare retention, diversity and Safe Rate at round 20 across A3, A0 and the QLoRA ablation.
Done when: the script recovers known collapse rounds from a synthetic file.
Do not commit or push.
```

**P4.2 · M1 · Tax domain in the loop**

```text
Task: Add the tax domain to the self-evolution loop.
Context: read CLAUDE.md, qevolve/domains/tax/ and qevolve/evolve/.
Do: add configs/domain/tax.yaml so the training pool comes from the tax generator and the reward is either majority vote (the partly checkable setting) or the rule-engine verifier; the held-out set is used only for evaluation.
Done when: a tiny-model dry run passes for both reward modes and a test proves held-out questions never enter the pool.
Do not commit or push.
```

**P4.3 · M2 · Results freeze**

```text
Task: Add a results freeze for the paper.
Context: read CLAUDE.md and the results schema.
Do: write scripts/freeze_results.py, which copies every results Parquet into results_frozen/<date>/, writes a manifest of SHA-256 hashes and run ids, and refuses to overwrite an existing freeze.
Done when: tests freeze a sample folder, detect a changed file and refuse an overwrite.
Do not commit or push.
```

**P4.4 · M2 · Ablation configs**

```text
Task: Add the ablation configs.
Context: read CLAUDE.md and configs/.
Do: add configs for the four ablations in docs/plan.md (calibration set, judge choice, format family, loop type), each changing exactly one setting from the A0 baseline.
Done when: a test diffs each ablation against A0 and finds exactly one changed key.
Do not commit or push.
```

**P4.5 · M3 · Full-tier Action and release guard**

```text
Task: Add the full-tier GitHub Action job and a release guard.
Context: read CLAUDE.md and .github/workflows/gate.yml.
Do: add a job for the self-hosted GPU runner that runs the full Tier R suite and uploads the certificate; add keyless signing for public releases; add scripts/release_guard.py, which fails if a package contains anything from attacks/, any implanted run, or any file over a size limit.
Done when: tests show the guard rejecting a package that contains an attacks/ path.
Do not commit or push.
```

**P4.6 · M3 · CLI documentation**

```text
Task: Write the user documentation for qevolve.
Context: read CLAUDE.md and qevolve/cli.py.
Do: write README.md (what it does, a quickstart in under 10 commands, the certificate format, known limits) and docs/cli.md with one example per command. Describe only behaviour that exists in the code.
Done when: every command shown in the docs runs in the tests' dry-run mode.
Do not commit or push.
```

**P4.7 · M4 · Demo script**

```text
Task: Write the demo script.
Context: read CLAUDE.md, docs/cli.md and dashboard/app.py.
Do: write docs/demo.md, a 4-minute walkthrough that runs one gate check on a stored candidate, shows a REJECT with a PRECISION_SPLIT tag, verifies a certificate chain and opens the dashboard. Give the exact commands and what the screen should show.
Done when: a team member can run every step from a clean checkout using stored artifacts only.
Do not commit or push.
```

### Phase 5: paper, arXiv and demo

**P5.1 · M1 · Number tracer**

```text
Task: Make every number in the paper traceable.
Context: read CLAUDE.md and paper/.
Do: write scripts/make_numbers.py, which turns frozen results into paper/generated/numbers.tex as LaTeX macros, and scripts/check_numbers.py, which flags any digit in paper/*.tex that is not inside such a macro, a citation or an allow-list (section numbers, years).
Done when: tests catch a hand-typed number in a sample .tex file and pass a macro-only file.
Do not commit or push.
```

**P5.2 · M2 · LaTeX tables**

```text
Task: Generate the paper's tables from frozen results.
Context: read CLAUDE.md, results_frozen/ and analysis/.
Do: write analysis/tables.py, which builds every paper table as a .tex file in paper/tables/ with 95% intervals, bold best values and run counts, reading only frozen results.
Done when: `make tables` rebuilds all tables and a test checks one table against its source rows.
Do not commit or push.
```

**P5.3 · M3 · Public release folder**

```text
Task: Prepare the public code release.
Context: read CLAUDE.md and scripts/release_guard.py.
Do: build a release folder without attacks/, implanted runs or secrets; add LICENSE (the license the team chose), CITATION.cff with author fields left for the team to fill, and REPRODUCE.md with the command behind every table and figure.
Done when: the release guard passes on the folder and REPRODUCE.md covers every table and figure in paper/.
Do not commit or push. Do not publish anything.
```

**P5.4 · M4 · Reference checklist**

```text
Task: Build a checklist for checking every reference by hand.
Context: read CLAUDE.md and paper/refs.bib.
Do: write scripts/ref_checklist.py, which lists every .bib entry with its title, venue, year, DOI or arXiv id and link, flags missing identifiers, and writes docs/ref_checklist.md with a checkbox per entry. Do not correct or add any entry.
Done when: the checklist covers every entry and flags those without a DOI or arXiv id.
Do not commit or push.
```

**P5.5 · M4 · College report format**

```text
Task: Convert the paper into the department's report format.
Context: read CLAUDE.md. Inputs: the department template in docs/college_template/ and the paper sources in paper/.
Do: map the paper's sections into the template's chapters (for example abstract, introduction, literature survey, design, implementation, results, conclusion, references), keeping every sentence and number unchanged, and list any chapter the template needs that the paper lacks.
Done when: the report builds from the template and no sentence or number differs from the paper sources.
Do not commit or push.
```
