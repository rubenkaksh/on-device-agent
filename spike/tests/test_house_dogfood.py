"""house_dogfood.py (settings toggle) and dogfood_baseline.py with a fake claude."""
import json
import sys
from pathlib import Path

SPIKE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SPIKE))
import dogfood_baseline  # noqa: E402
import house_dogfood  # noqa: E402


def test_toggle_writes_all_keys_then_keeps_them(tmp_path, monkeypatch):
    p = tmp_path / "House" / "settings.json"
    monkeypatch.setenv("HOUSE_SETTINGS", str(p))
    assert house_dogfood.main(["x", "on"]) == 0
    d = json.loads(p.read_text())
    assert d["dogfood"] is True and d["queueBin"] == "~/bin/queue" and d["houseLocalBin"].endswith("bin/house-local")
    p.write_text(json.dumps({**d, "ownerInitials": "AB"}))
    assert house_dogfood.main(["x", "off"]) == 0
    d = json.loads(p.read_text())
    assert d["dogfood"] is False and d["ownerInitials"] == "AB"


def test_toggle_leaves_a_broken_file_alone(tmp_path, monkeypatch):
    p = tmp_path / "settings.json"
    p.write_text("{nope")
    monkeypatch.setenv("HOUSE_SETTINGS", str(p))
    assert house_dogfood.main(["x", "on"]) == 1 and p.read_text() == "{nope"


def test_dart_string_joins_adjacent_literals():
    src = """x = // why\n    "a owner's " 'run\\n' '''\nb $bin''';"""
    assert dogfood_baseline.dart_string(src, 3) == "a owner's run\nb $bin"


def test_baseline_rows_per_arm(tmp_path, monkeypatch):
    fake = tmp_path / "claude"
    fake.write_text('#!/bin/sh\necho \'{"result":"ok","usage":{"input_tokens":3,"output_tokens":2},"session_id":"s"}\'\n')
    fake.chmod(0o755)
    monkeypatch.setattr(dogfood_baseline, "roles", lambda: ("base", "dog"))
    out = tmp_path / "out.jsonl"
    code = dogfood_baseline.main(["--only", "S01,C01", "--claude", str(fake), "--out", str(out)])
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert code == 0 and [r["arm"] for r in rows] == ["baseline"] * 2 + ["dogfood"] * 2
    assert rows[0]["usage"]["input_tokens"] == 3


def test_baseline_arm_cannot_change_the_queue():
    flags = dogfood_baseline.arm_flags("baseline", "r")
    denied = flags[flags.index("--disallowedTools") + 1:]
    assert "Bash(queue add:*)" in denied and "Bash(rtk queue approve:*)" in denied
