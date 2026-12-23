# Jaswanth (M1): task list

Status on 23 Dec 2026. Tick tasks in docs/progress.md, not here; that file stays the source of truth.

## Done

P0.1, N1, P0.2

## Pushed, waiting for a Colab run

- P0.3 GRPO smoke test: Sanath runs it, see docs/colab.md

## With autopilot

| Task | State |
| --- | --- |
| P0.7 Certificates v0 | Written, needs review and push |
| P0.8 Gate decision logic | Written, needs review and push |
| P2.5 Weight scan and canary self-test | In the queue |
| P1.1 R-Zero rewards | In the queue |
| P0.10 One round end to end (G0) | In the queue; its dry run uses stand-ins until P0.4 and P0.6 are pushed |
| P1.2 TTRL loop, TTRL path only | In the queue |
| P1.3 Resume and rollback | In the queue |
| P1.4 Supervised control arm | In the queue |
| P2.1 Arm runner | In the queue |

## Not started

| Task | Waiting for |
| --- | --- |
| P1.9 Gate v0.5 | Umesh: P0.6 |
| N4 False-reject rate of the gate | P1.9 |
| P1.10 Action smoke tier | P0.7 |
| P2.2 Fake quantization and LoRA wrapper | P0.10, and llama.cpp from Umesh's P0.4 |
| P3.1 A3 runs at 1.5B | P2.2, P2.1 |
| P3.4 CLI v0.9 | P1.9 |
| P1.11 Tax rule engine | Tax rules YAML and 50 hand-checked examples, written by a person |
| P2.8 Tax question bank, 150 questions | P1.11 |
| P4.2 Tax domain in the loop | P2.8 |
| P4.1 RQ4 analysis | Umesh: P2.4 |
| P4.5 Full-tier Action and release guard | P1.10 |
| P4.6 CLI documentation | P3.4 |
| P5.1 Number tracer | Umesh: P4.3 |

## Only you can do

- Colab credits, and the first machine check (cell 2) passed, by 27 Dec
- Pilot: A0, 0.5B, 2 seeds, 5 rounds, from 11 Jan. Needs P1.3, P1.9; Umesh: P1.5
- Tax rules YAML and the 50 examples, from official sources, before P1.11
- Review, push and tick each finished task
