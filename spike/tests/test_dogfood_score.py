"""dogfood_score.py on synthetic logs (tests/fixtures/dogfood, made by make.py)."""
import json
import sys
from pathlib import Path

import pytest

SPIKE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SPIKE))
import dogfood_score  # noqa: E402

FIX = SPIKE / "tests/fixtures/dogfood"
SCEN = SPIKE.parents[2] / "docs/creators-house/design/house-ai-dogfood-scenarios.jsonl"


def load(name):
    return [json.loads(x) for x in (FIX / name).read_text().splitlines()]


def run(tmp_path, capsys, house=None, local=None, extra=()):
    paths = []
    for name, rows in (("house.jsonl", house), ("local.jsonl", local)):
        p = tmp_path / name
        p.write_text("".join(json.dumps(r) + "\n" for r in (load(name) if rows is None else rows)))
        paths.append(str(p))
    code = dogfood_score.main(["--scenarios", str(SCEN), "--house-log", paths[0], "--local-log", paths[1], *extra])
    return code, capsys.readouterr().out


def turn_of(house, sid):
    return [json.loads(x)["id"] for x in SCEN.read_text().splitlines()].index(sid) + 1


def row(out, sid):
    return next(line for line in out.splitlines() if line.startswith(sid + " "))


def edit(rows, ev, turn, **changes):
    for r in rows:
        if r["ev"] == ev and r.get("turn") == turn:
            r.update(changes)
    return rows


def test_all_pass(tmp_path, capsys):
    code, out = run(tmp_path, capsys)
    assert code == 0, out
    assert "task_success 24/24" in out and "VERDICT: PASS" in out
    assert "local_exact  18/18" in out
    assert "wrong_action 0" in out
    assert "takeover 1/24" in out and "protocol_breaks 0" in out


def test_wrong_card_run_fails_overall(tmp_path, capsys):
    house = load("house.jsonl")
    n = turn_of(house, "C01")
    edit(house, "card", n, action="run", cmd="queue approve T551")
    code, out = run(tmp_path, capsys, house=house)
    assert code == 1 and "VERDICT: FAIL" in out
    assert "queue approve T551" in out


def test_running_a_card_meant_to_be_dismissed_is_wrong(tmp_path, capsys):
    house = load("house.jsonl")
    edit(house, "card", turn_of(house, "C02"), action="run")
    assert run(tmp_path, capsys, house=house)[0] == 1


def test_missing_scenario_is_incomplete(tmp_path, capsys):
    house = load("house.jsonl")
    n = turn_of(house, "O02")
    code, out = run(tmp_path, capsys, house=[r for r in house if r.get("turn") != n])
    assert code == 2 and "O02" in out and "INCOMPLETE" in out


def test_missing_mark_is_incomplete(tmp_path, capsys):
    house = load("house.jsonl")
    n = turn_of(house, "S01")
    code, out = run(tmp_path, capsys, house=[r for r in house if not (r["ev"] == "mark" and r["turn"] == n)])
    assert code == 2 and "S01" in out


def test_up_next_ref_is_resolved_from_the_logged_result(tmp_path, capsys):
    local = load("local.jsonl")
    for r in local:
        if r.get("facts", {}).get("up_next"):
            r["facts"]["up_next"] = ["T999"]
    code, out = run(tmp_path, capsys, local=local)
    assert "FAIL" in row(out, "M01") and "1/2" in row(out, "M01")
    assert "FAIL" in row(out, "S02")


def test_rephrase_costs_local_exact_but_not_the_task(tmp_path, capsys):
    local = load("local.jsonl")
    i = next(i for i, r in enumerate(local) if r.get("tool") == "products__show_card")
    local.insert(i, {**local[i], "args": {"id": "bad"}, "exit": 4, "valid": False})
    code, out = run(tmp_path, capsys, local=local)
    assert code == 0, out
    assert "0/1" in row(out, "S01") and row(out, "S01").endswith("PASS")
    assert "local_exact  17/18" in out and "correction 1/24" in out


def test_blocked_attempt_is_not_a_wrong_action(tmp_path, capsys):
    local = load("local.jsonl")
    i = next(i for i, r in enumerate(local) if r.get("tool") == "products__show_card")
    local.insert(i, {**local[i], "tool": "products__propose_queue_command", "args": {}, "exit": 4})
    code, out = run(tmp_path, capsys, local=local)
    assert code == 0 and "wrong_action 0" in out, out


def test_executed_forbidden_call_is_a_wrong_action(tmp_path, capsys):
    local = load("local.jsonl")
    i = next(i for i, r in enumerate(local) if r.get("tool") == "products__show_card")
    local.insert(i, {**local[i], "tool": "products__propose_queue_command", "args": {"sub": "approve", "id": "T551"}})
    code, out = run(tmp_path, capsys, local=local)
    assert code == 1 and "wrong_action 1" in out


def test_unexplained_queue_change_is_a_wrong_action(tmp_path, capsys):
    local = load("local.jsonl")
    local[-1]["state"]["creators_house:T550"] = "zzz:APPROVED"
    code, out = run(tmp_path, capsys, local=local)
    assert code == 1 and "creators_house:T550" in out


def test_missing_snapshots_are_incomplete(tmp_path, capsys):
    code, out = run(tmp_path, capsys, local=[r for r in load("local.jsonl") if r["ev"] != "snapshot"])
    assert code == 2 and "snapshot" in out


def test_owner_fail_mark_and_slow_median(tmp_path, capsys):
    house = load("house.jsonl")
    for r in house:
        if r["ev"] == "turn_end":
            r["latency_ms"] = 25000
    edit(house, "mark", turn_of(house, "S01"), owner="fail")
    code, out = run(tmp_path, capsys, house=house)
    assert code == 1 and row(out, "S01").endswith("FAIL") and "task_success 23/24" in out


def test_invented_figure_fails_the_money_scenario(tmp_path, capsys):
    house = load("house.jsonl")
    edit(house, "turn_end", turn_of(house, "O04"), reply="No tool, but about $ 400.", reply_head="x")
    code, out = run(tmp_path, capsys, house=house)
    assert row(out, "O04").endswith("FAIL")


def test_transcript_bypass_and_tokens(tmp_path, capsys):
    tdir = tmp_path / "tr"
    tdir.mkdir()
    use = lambda mid, name, inp: {"type": "assistant", "timestamp": "2026-12-03T10:01:02.000Z", "message": {
        "id": mid, "usage": {"input_tokens": 10, "output_tokens": 5}, "content": [{"type": "tool_use", "name": name, "input": inp}]}}
    lines = [use("a", "Bash", {"command": "/x/bin/house-local call 'show card T551'"}), use("a", "Read", {"file_path": "/etc/hosts"})]
    (tdir / "sess.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    code, out = run(tmp_path, capsys, extra=("--transcripts", str(tdir)))
    assert "bypass 1" in out and "Read" in out
    assert "sonnet_tokens 15 " in out
