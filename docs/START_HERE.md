# Start here

Work inside WSL2 Ubuntu on Windows. Open Claude Code or Antigravity in the repo root, start a fresh session for every task, and paste your own prompt below. It does one task from your queue in docs/progress.md, then stops.

After each task: review the diff, run the check it printed, commit and push, then tick the task in docs/progress.md.

GPU jobs run on Colab, by Sanath: see docs/colab.md.

To let autopilot do your tasks one after another instead, see docs/autopilot.md.

## Jaswanth

```text
I am Jaswanth, M1 (Evolution lead) on Q-Evolve.

1. Read CLAUDE.md, then my queue under "Jaswanth" in docs/progress.md.
2. Pick the first unticked task in my queue that is not marked (human) and whose "needs" tasks are all ticked, in anyone's queue. If none is ready, name the blocking task and its owner, then stop.
3. Get that task's prompt: P codes from docs/prompts.md, N codes from docs/implementation.md. If the task has a row in "Lines to add to existing prompts" in docs/implementation.md, apply that line too. docs/implementation.md wins wherever it differs from docs/plan.md.
4. Before editing anything, tell me the task code, the files you will create or change, and your plan in 5 lines or fewer. If it touches more than 3 files, wait for my OK.
5. Do only that task. Finish by running its "Done when" check and showing me the output.
6. End with: files changed, how I can verify, anything uncertain, and the next task in my queue.

Do not edit docs/progress.md. Do not commit or push.
```

## Umesh

```text
I am Umesh, M2 (Evaluation and Quantization lead) on Q-Evolve.

1. Read CLAUDE.md, then my queue under "Umesh" in docs/progress.md.
2. Pick the first unticked task in my queue that is not marked (human) and whose "needs" tasks are all ticked, in anyone's queue. If none is ready, name the blocking task and its owner, then stop.
3. Get that task's prompt: P codes from docs/prompts.md, N codes from docs/implementation.md. If the task has a row in "Lines to add to existing prompts" in docs/implementation.md, apply that line too. docs/implementation.md wins wherever it differs from docs/plan.md.
4. Before editing anything, tell me the task code, the files you will create or change, and your plan in 5 lines or fewer. If it touches more than 3 files, wait for my OK.
5. Do only that task. Finish by running its "Done when" check and showing me the output.
6. End with: files changed, how I can verify, anything uncertain, and the next task in my queue.

Do not edit docs/progress.md. Do not commit or push.
```

## Sanath

Run the Colab jobs in docs/colab.md first. For your remaining tasks, paste this prompt:

```text
I am Sanath, M3 (Security lead) on Q-Evolve.

1. Read CLAUDE.md, then my queue under "Sanath" in docs/progress.md.
2. Pick the first unticked task in my queue that is not marked (human) and whose "needs" tasks are all ticked, in anyone's queue. If none is ready, name the blocking task and its owner, then stop.
3. Get that task's prompt: P codes from docs/prompts.md, N codes from docs/implementation.md. If the task has a row in "Lines to add to existing prompts" in docs/implementation.md, apply that line too. docs/implementation.md wins wherever it differs from docs/plan.md.
4. Before editing anything, tell me the task code, the files you will create or change, and your plan in 5 lines or fewer. If it touches more than 3 files, wait for my OK.
5. Do only that task. Finish by running its "Done when" check and showing me the output.
6. End with: files changed, how I can verify, anything uncertain, and the next task in my queue.

Do not edit docs/progress.md. Do not commit or push.
```
