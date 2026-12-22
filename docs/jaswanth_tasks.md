# Jaswanth (M1): task list

Taken from docs/progress.md on 23 Dec 2026. Tick tasks in docs/progress.md, not here; that file stays the source of truth.

## Autopilot can do now, on the Mac

| Task | Needs | Note |
| --- | --- | --- |
| N1 Contracts | P0.1 | Unblocks Umesh (P0.4, P0.6) and Sanath (P0.7, P0.8) |
| P0.2 Environment report | P0.1 | GPU fields are null on the Mac; the Docker image needs a check on the GPU machine |

P0.1 Repo skeleton is built and its checks pass. It still needs your commit and tick.

## Needs a Linux machine

| Task | Needs | Note |
| --- | --- | --- |
| P0.3 GRPO smoke test | P0.2 | torch 2.14.0 and vLLM have no Intel Mac build. The dry run needs Linux; the full run needs the GPU |

## Waiting for other tasks

| Task | Waiting for |
| --- | --- |
| P0.10 One round end to end (G0) | N1, P0.3; Umesh: P0.4, P0.6; Sanath: P0.7, P0.8 |
| P1.2 TTRL loop, TTRL path only | P0.10 |
| P1.3 Resume and rollback | P1.2 |
| P1.4 Supervised control arm | P1.2 |
| P2.1 Arm runner | P1.3 |
| P2.2 Fake quantization and LoRA wrapper | P0.10 |
| P1.1 R-Zero rewards | P1.2 |
| P3.1 A3 runs at 1.5B | P2.2, P2.1 |
| P1.11 Tax rule engine | Tax rules YAML and 50 hand-checked examples, written by a person |
| P2.8 Tax question bank, 150 questions | P1.11 |
| P4.2 Tax domain in the loop | P2.8 |
| P4.1 RQ4 analysis | Umesh: P2.4 |
| P5.1 Number tracer | Umesh: P4.3 |

## Only you can do

- GPU source settled, NVIDIA driver 580 or newer, by 27 Dec
- Pilot: A0, 0.5B, 2 seeds, 5 rounds, from 11 Jan. Needs P1.3; Umesh: P1.5; Sanath: P1.9
- Tax rules YAML and the 50 examples, from official sources, before P1.11
- Review, commit, push and tick each finished task
