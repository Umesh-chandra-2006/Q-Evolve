# Q-Evolve task queues

Tick a box only after you have reviewed the change, committed it and pushed it. Claude edits this file only when the task owner asks.

A task is ready when every task in its "needs" list is ticked, in anyone's queue. P codes are in docs/prompts.md, N codes are in docs/implementation.md, and "Lines to add to existing prompts" in docs/implementation.md changes some P prompts.

Items marked (human) are done by the person, not by Claude.

M4's tasks are shared out as the Plan tab's three-person fallback says: tax work moves to Jaswanth in March and is cut to 150 questions; dashboard, figures and the pre-registration go to Umesh; the literature tracker, demo, reference checklist and report go to Sanath.

GPU work runs on Colab (docs/colab.md). Sanath runs it; Jaswanth and Umesh write the code, so Sanath's gate and certificate code moved to Jaswanth. Attack tasks stay with Sanath.

## Status on 23 Dec 2026

53 code tasks. A task counts as done only when it is ticked below.

| State | Count | Tasks |
| --- | --- | --- |
| Done | 3 | P0.1, N1, P0.2 |
| Pushed, not ticked | 2 | P0.3 (waits for its Colab run), N3 (Umesh to review and tick) |
| Written, not reviewed or pushed | 2 | P0.7, P0.8 (Jaswanth) |
| Being written by autopilot | 7 | P2.5, P1.1, P0.10, P1.2, P1.3, P1.4, P2.1 (Jaswanth) |
| Not started | 39 | Jaswanth 13, Umesh 18, Sanath 8 |

Next for each person:

- Jaswanth: review and push the autopilot work; buy the Colab credits.
- Umesh: start autopilot/umesh.json (docs/autopilot.md). P0.4 and P0.6 come first, because most of the remaining work needs them.
- Sanath: run P0.3 on Colab (docs/colab.md) and send the output back. The rest is in docs/sanath_tasks.md.

## Jaswanth (M1, Evolution)

Week 1, 21 to 27 Dec
- [x] P0.1 Repo skeleton. needs: none
- [x] N1 Contracts. needs: P0.1
- [x] P0.2 Environment report. needs: P0.1
- [ ] P0.7 Certificates v0 (moved from Sanath). needs: P0.1, N1
- [ ] P0.8 Gate decision logic (moved from Sanath). needs: N1
- [ ] (human) Colab credits bought and first machine check (cell 2) passed. by 27 Dec

Week 2, 28 Dec to 3 Jan
- [ ] P0.3 GRPO smoke test. needs: P0.2
- [ ] P0.10 One round end to end (G0). needs: N1, P0.3, P0.4, P0.6, P0.7, P0.8

Weeks 3 and 4, 4 to 17 Jan
- [ ] P1.2 TTRL loop, TTRL path only. needs: P0.10
- [ ] P1.3 Resume and rollback. needs: P1.2
- [ ] P1.4 Supervised control arm. needs: P1.2
- [ ] P1.9 Gate v0.5 (moved from Sanath). needs: P0.8, P0.6
- [ ] N4 False-reject rate of the gate (moved from Sanath). needs: P1.9
- [ ] P1.10 Action smoke tier (moved from Sanath). needs: P0.7
- [ ] (human) Pilot: A0, 0.5B, 2 seeds, 5 rounds, from 11 Jan. needs: P1.3, P1.5, P1.9

18 Jan to 7 Feb
- [ ] P2.1 Arm runner. needs: P1.3
- [ ] P2.2 Fake quantization and LoRA wrapper. needs: P0.10
- [ ] P1.1 R-Zero rewards, for the loop ablation. needs: P1.2
- [ ] P2.5 Weight scan and canary self-test (moved from Sanath). needs: P0.8

8 Feb to 7 Mar
- [ ] P3.1 A3 runs at 1.5B. needs: P2.2, P2.1
- [ ] P3.4 CLI v0.9 (moved from Sanath). needs: P1.9

8 Mar to 4 Apr
- [ ] P1.11 Tax rule engine (moved from M4). needs: P0.1, tax rules YAML written by a person
- [ ] P2.8 Tax question bank, 150 questions (moved from M4). needs: P1.11
- [ ] P4.2 Tax domain in the loop. needs: P2.8
- [ ] P4.1 RQ4 analysis. needs: P2.4
- [ ] P4.5 Full-tier Action and release guard (moved from Sanath). needs: P1.10
- [ ] P4.6 CLI documentation (moved from Sanath). needs: P3.4

5 to 30 Apr
- [ ] P5.1 Number tracer. needs: P4.3

## Umesh (M2, Evaluation and Quantization)

Week 1, 21 to 27 Dec
- [x] P0.4 GGUF factory. needs: P0.1, N1

Week 2, 28 Dec to 3 Jan
- [x] P0.6 Harness v0. needs: N1
- [x] P0.5 llm-compressor formats. needs: P0.4

Weeks 3 and 4, 4 to 17 Jan
- [x] P1.5 Tier R suite. needs: P0.6
- [x] P1.6 Judges and calibration. needs: P1.5
- [x] P1.7 Divergence metrics. needs: P0.6
- [x] N3 Slopes and seed planner. needs: P0.1
- [ ] P1.12 Pre-registration file (moved from M4). needs: N3, team's notes in docs/prereg_notes.md

18 Jan to 7 Feb
- [ ] P2.3 Tier F runner. needs: P1.6
- [ ] P2.4 RQ1 analysis, using N3's slopes. needs: N3
- [ ] N2 Matched-noise control. needs: P0.4
- [ ] P1.8 Unlearned starting model, separate run. needs: P0.6
- [ ] P2.9 Dashboard v0 (moved from M4). needs: P0.6

8 Feb to 7 Mar
- [ ] P3.2 RQ3 analysis. needs: P2.4
- [ ] P3.5 One figure style (moved from M4). needs: P2.4
- [ ] P3.6 Dashboard lineage view (moved from M4). needs: P2.9, P0.7

8 Mar to 4 Apr
- [ ] P4.3 Results freeze. needs: P2.4
- [ ] P4.4 Ablation configs. needs: P2.1

5 to 30 Apr
- [ ] P5.2 LaTeX tables. needs: P4.3

## Sanath (M3, Security, Colab runs)

Every week
- [ ] (human) Colab runs listed in docs/colab.md: run, send the output back, save results to Drive

Week 1, 21 to 27 Dec
- [ ] P0.9 Literature tracker (moved from M4). needs: P0.1, Zotero export in docs/refs/

Week 2, 28 Dec to 3 Jan
- [ ] (human) Threat model v0, branch protection

18 Jan to 7 Feb
- [ ] P2.6 Conditioned implant harness (attack task). needs: P0.6
- [ ] P2.7 T1 poison mixer (attack task). needs: P0.1

8 Feb to 7 Mar
- [ ] P3.3 Implant, then keep evolving (attack task). needs: P2.6, P2.1

8 Mar to 4 Apr
- [ ] P4.7 Demo script (moved from M4). needs: P4.6, P3.6

5 to 30 Apr
- [ ] P5.3 Public release folder. needs: P4.5
- [ ] P5.4 Reference checklist (moved from M4). needs: paper/refs.bib
- [ ] P5.5 College report format (moved from M4). needs: department template in docs/college_template/
