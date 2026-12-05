# Spike handoff, 2026-12-05 tranche

Branch `spike/needle-house-ai-v3`: pushed, **not merged**. Dogfood run is unfinished
(`spike/results/dogfood_partial_2026-12-04.score.txt`: one scenario run, marked FAIL, the
rest of the shown rows MISSING). Nothing measured on a phone.

## Gates
`spike/`: `.venv-mlx/bin/python -m pytest -q tests` 81/81 passed on this tree (placed under
`sandbox/workspaces/`, with the local venv linked in). Outside that location 17 tests fail:
they read `docs/creators-house/...` from the sandbox root and need `.venv-mlx/`.

## Not in git (the repo is public)
Only on the owner's Mac, in the local worktree `on-device-agent-spike`:

- Rows taken from owner Claude Code transcripts: `spike/data/house/real_*.jsonl`,
  `seats/real_examples_for_train_seats.txt`, and `train.jsonl` / `val.jsonl`, which contain them.
- Over 1 MB or derived: `spike/data/mlx/`, `spike/data/house/mlx/`, `spike/data/house/train.jsonl`.
- `models/`, venvs, logs, `data_backup_pre_h4/` (5.2 MB backup).

So `house_build.py` and `house_train.sh` cannot reproduce v3 from a fresh clone.

The local branch `spike/needle-vs-qwen-rosechart` (commit 6ebe5b5) still holds the excluded
files. **Do not push it.**

## Next
1. Finish the dogfood scenarios and score them (`spike/README.md`).
2. Decide whether this spike merges into the default branch.
