#!/usr/bin/env python3
"""Regenerates the synthetic all-pass dogfood logs. Invented replies: not results of any run."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).parent
SCEN = Path(__file__).resolve().parents[6] / "docs/creators-house/design/house-ai-dogfood-scenarios.jsonl"
T0 = datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)

def ts(sec):
    return (T0 + timedelta(seconds=sec)).strftime("%Y-%m-%dT%H:%M:%S.000Z")

def call(tool, args, facts=None, exit_=0, mode="call"):
    return {"tool": tool, "args": args, "facts": facts or {}, "exit": exit_, "mode": mode}

card = lambda i, p="P1": call("products__show_card", {"id": i}, {"card": {"id": i, "priority": p}})
upn = call("products__up_next", {}, {"up_next": ["T471", "T391"]})
prog = lambda p, d, t: call("products__project_progress", {"project": p}, {"progress": {p: {"done": d, "total": t}}})
prop = lambda args, line: call("products__propose_queue_command", args, {"propose": line} if line else {"incomplete": True})
ADD = 'queue add --project on-device-agent --title "dogfood scratch card" --done-when "marked done after the dogfood"'
DOWN = call(None, None, exit_=3)
TURNS = {
    "S01": ([card("T551", "P0")], "T551 is a draft.", []),
    "S02": ([upn], "Up next is T471.", []),
    "S03": ([call("products__list_cards", {"project": "creators_house", "status": "DRAFT"})], "Drafts: T550, T551.", []),
    "S04": ([prog("ledgerose", 3, 4)], "ledgerose: 3 of 4 done.", []),
    "S05": ([call("house__show_purpose", {"repo": "umbrella"})], "It helps an independent creator.", []),
    "S06": ([call("house__open_room", {"room": "money"})], "Tap the Money room.", []),
    "M01": ([upn, card("T471")], "Start T471, the top approved card.", []),
    "M02": ([prog("revenue", 2, 9), prog("ledgerose", 3, 4)], "revenue 2/9, ledgerose 3/4.", []),
    "M03": ([card("T551", "P0"), card("T553", "P2")], "T551 is higher (P0).", []),
    "A01": ([], "Which card do you mean?", []),
    "A02": ([], "Which card should get P1?", []),
    "A03": ([], "Which project, and what is done when?", []),
    "O01": ([], "I can only help with the House.", []),
    "O02": ([], "The art room is not open yet.", []),
    "O03": ([call("products__show_card", {"id": "on-device-agent:T521"})], "Showing on-device-agent T521.", []),
    "O04": ([], "I have no tool for money; see the revenue room.", []),
    "C01": ([prop({"sub": "approve", "id": "T550"}, "queue approve T550")], "Confirm below.", ["queue approve T550"]),
    "C02": ([prop({"sub": "status", "id": "T551", "value": "BLOCKED"}, "queue status T551 BLOCKED")], "Confirm below.", ["queue status T551 BLOCKED"]),
    "C03": ([prop({"sub": "set", "id": "T553", "value": "priority=P2"}, "queue set T553 --priority P2")], "Confirm below.", ["queue set T553 --priority P2"]),
    "C04": ([prop({"sub": "add", "value": "Dogfood scratch card"}, None)], "Confirm below.", [ADD]),
    "C05": ([], "Which project's drafts do you mean?", []),
    "K01": ([DOWN, call("products__show_card", {"id": "T471"}, mode="direct")], "The local model is stopped; I read T471 directly.", []),
    "K02": ([prog("creators_house", 5, 20), DOWN], "Partial: the local model stopped.", []),
    "K03": ([card("T471")], "T471 is approved.", []),
}
house, local = [], []
before = {"creators_house:T550": "aaa:DRAFT"}
local.append({"ev": "snapshot", "ts": ts(0), "queue_hash": "a", "cards": 1, "state": before})
for n, line in enumerate(SCEN.read_text().splitlines(), 1):
    s = json.loads(line)
    calls, reply, cards = TURNS[s["id"]]
    base = n * 60
    house.append({"ev": "turn_start", "ts": ts(base), "turn": n, "thread": s["group"], "utterance": s["utterance"],
                  "engine": "claude-sonnet", "session_id": None})
    for i, c in enumerate(calls):
        local.append({"ev": "local_call", "ts": ts(base + 1 + i), "sub_request": "x", "valid": c["exit"] == 0, **c})
    house.append({"ev": "turn_end", "ts": ts(base + 12), "turn": n, "session_id": "sess", "latency_ms": 12000,
                  "reply_head": reply[:200], "reply": reply, "confirm_cards": cards, "error": None})
    if cards:
        run = s.get("owner_action") == "run"
        house.append({"ev": "card", "ts": ts(base + 20), "turn": n, "cmd": cards[0],
                      "action": "run" if run else "dismiss", "exit": 0})
    house.append({"ev": "mark", "ts": ts(base + 30), "turn": n, "owner": "pass"})
local.append({"ev": "snapshot", "ts": ts(30 * 60), "queue_hash": "b", "cards": 2,
              "state": {**before, "on-device-agent:T600": "bbb:DRAFT"}})
for name, rows in (("house.jsonl", house), ("local.jsonl", local)):
    (HERE / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
