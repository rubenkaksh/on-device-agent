# On-device agent spike

## House AI dogfood mode (experimental, dev builds only)

Sonnet plans; the local Qwen3-1.7B model with the v3 House adapter picks every House action through
`bin/house-local`. Design and pass bar: `docs/creators-house/design/house-ai-orchestrator-dogfood.md`.

Needs, all local and untracked: `models/qwen3-1.7b-4bit/`, `models/qwen-adapter-house/best/`, `.venv-mlx/`.

| What | Command (from this folder) |
|---|---|
| Start / stop / check the model | `./house_sidecar.sh start` / `stop` / `status` |
| Switch House dogfood mode | `./house_dogfood.py on` / `off` / `show`, then relaunch House |
| Queue snapshot (before the first and after the last turn) | `bin/house-local snapshot` |
| Scorecard | `.venv-mlx/bin/python dogfood_score.py --scenarios ../../../docs/creators-house/design/house-ai-dogfood-scenarios.jsonl --house-log "<supportDir>/house_ai/dogfood.jsonl" --local-log logs/house_local.jsonl` |
| Headless baseline (48 Sonnet calls per run) | `./dogfood_baseline.sh` (`--dry-run` prints the count) |
| Tests | `.venv-mlx/bin/python -m pytest -q tests` |

The scenarios file is a held-out test set: never add it to training data.
Stop the model after a session; it holds about 1.8 GB of RAM.
