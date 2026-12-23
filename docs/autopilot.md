# Running your tasks on autopilot

[autopilot](https://github.com/kasaiarashi/autopilot-ai) runs Claude sessions one after another on your own computer until your job is finished.

| Person | Task list | Job file |
| --- | --- | --- |
| Umesh | docs/umesh_tasks.md | autopilot/umesh.json |
| Sanath | docs/sanath_tasks.md | autopilot/sanath.json |
| Jaswanth | docs/jaswanth_tasks.md | Runs on Jaswanth's computer |

**Read this first.** Agents run unattended with every tool permission approved. They can run any command on your computer with your rights, and they use your Claude subscription or API credit. Start a job only if you accept that.

## Start

On Windows, do this inside WSL2 Ubuntu.

1. Install autopilot as its README says, then run `autopilot doctor`.
2. In the repo: `git pull`, `uv sync --group gpu` (a large download; on a Mac use plain `uv sync`), then `uv run pytest -q`.
3. Optional, for messages on your phone: `autopilot config set ntfy-url -` and paste the URL of your own ntfy topic. Do not use the `Q-Evolve` topic: it is for Jaswanth's job. This setting is for all your autopilot jobs.
4. Start your job, with your own file name:

```sh
autopilot job create --from autopilot/umesh.json --start
```

Follow it with `autopilot status`. Stop it with `autopilot pause` or `autopilot stop`. Do not edit, pull or push in that folder while it runs.

## When it finishes

Agents commit on your computer and never push. Read `autopilot status` for blocked tasks and doubts, and review the commits. Then `git pull --rebase`, `uv run pytest -q`, `git push`, and tick your finished tasks in docs/progress.md.
