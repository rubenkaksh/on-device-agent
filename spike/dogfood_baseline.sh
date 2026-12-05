#!/bin/sh
# T6: headless replay, today's House AI vs dogfood mode. See dogfood_baseline.py --help.
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "$HERE/.venv-mlx/bin/python" "$HERE/dogfood_baseline.py" "$@"
