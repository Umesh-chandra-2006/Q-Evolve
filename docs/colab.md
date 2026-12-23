# Running on Colab

We have no GPU machine. Jaswanth and Umesh write the code, Sanath runs it on Colab, and the output goes back to Claude for the next fix.

## The loop

1. Jaswanth or Umesh pushes code to `main` and sends Sanath one command.
2. Sanath opens the [notebook](https://colab.research.google.com/github/Umesh-chandra-2006/Q-Evolve/blob/main/colab/run.ipynb), chooses an L4 or A100, and runs the cells in order with that command in cell 3.
3. Sanath sends back the output of cell 2 and the last 60 lines from cell 3, errors included.
4. The code owner gives that output to Claude, reviews the fix and pushes it. Then step 2 again: cell 1 pulls the new code.

Do not fix code inside Colab: it is lost when the session ends, and the result would not match any commit.

## Rules

- Run cell 2 before anything long. It fails when the NVIDIA driver is older than 580, which our CUDA 13 packages need. If it fails, stop and send the output: we do not know yet which driver Colab has.
- A T4 has no BF16. Use an L4 for 0.5B, and an A100 if a 1.5B run does not fit.
- Colab deletes its disk when a session ends. Run cell 4 after every run. It saves logs, results and certificates, not model weights, so long runs need P1.3 (resume) and a decision on where adapters are kept.
- Never paste answers to harmful prompts, tokens or keys into a chat or an issue.
- Attack tasks and implanted weights do not go on Colab or Drive unless the team and the guide agree first. The plan limits them to a lab machine.
- Disconnect and delete the runtime when done. An idle GPU still uses credits.

## Runs waiting for Sanath

| Task | Command for cell 3 | Send back |
| --- | --- | --- |
| P0.3 | `python -m qevolve.evolve.smoke` | 10 reward lines, the time, or the error |
