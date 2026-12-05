#!/usr/bin/env python3
"""Turn House dogfood mode on or off in House's settings.json. Usage: house_dogfood.py on|off|show"""
import json
import os
import sys
from pathlib import Path

SPIKE = Path(__file__).resolve().parent
# Used only when settings.json is missing: House does not merge defaults into an existing file.
DEFAULTS = {"sandboxRoot": "~/projects/sandbox", "agentsDir": "~/.config/opencode/agents",
            "flagScript": "~/.claude/flags/flag", "queueBin": "~/bin/queue", "queueProject": "creators_house"}


def main(argv):
    path = Path(os.environ.get("HOUSE_SETTINGS", "~/Applications/Creators House/settings.json")).expanduser()
    if argv[1:] not in (["on"], ["off"], ["show"]):
        print(__doc__, file=sys.stderr)
        return 1
    try:
        data = json.loads(path.read_text()) if path.exists() else dict(DEFAULTS)
        if not isinstance(data, dict):
            raise ValueError("not an object")
    except (OSError, ValueError) as e:
        print(f"{path}: cannot read ({e}); not changed", file=sys.stderr)
        return 1
    if argv[1] != "show":
        data["dogfood"] = argv[1] == "on"
        data["houseLocalBin"] = str(SPIKE / "bin/house-local")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"dogfood: {'on' if data.get('dogfood') is True else 'off'}  ({path})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
