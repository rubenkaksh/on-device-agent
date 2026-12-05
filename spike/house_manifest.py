#!/usr/bin/env python3
"""INTERIM House tool manifest (same shape as plan 10.4 M1; the real one is emitted from Dart ModuleTool by tool/export_tools.dart).

Builds data/house/tools.manifest.json from data/house/tools.json (the hand-kept legacy source of the 8 training tools):
  {contractVersion, hash, vocab{card_status, card_id_pattern, rooms, repos}, tools[{name, module, description, inputSchema, mutating}]}
Names use the wire form <module>__<tool> (house__ for built-ins). `hash` = sha256 of the canonical JSON of the other three keys.

Run from spike/:  python3 house_manifest.py [--check | --selftest]
  (no flag)  regenerate the file     --check  exit 1 if the committed file differs from a fresh build (drift check)
"""
import copy, hashlib, json, sys, unittest
from pathlib import Path

H = Path(__file__).resolve().parent / "data" / "house"
SRC, OUT = H / "tools.json", H / "tools.manifest.json"
CONTRACT = 1
HOUSE_BUILTINS = {"open_room", "refresh_house", "show_purpose"}
MUTATING = {"propose_queue_command"}
CARD_STATUS = ["DRAFT", "APPROVED", "RUNNING", "DONE", "BLOCKED"]
CARD_ID_PATTERN = r"([a-z0-9_-]+:)?T\d{1,4}"
ID_PROPS = {("show_card", "id"), ("propose_queue_command", "id")}


def _canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"))


def build():
    src = json.loads(SRC.read_text())
    by = {t["name"]: t for t in src}
    tools = []
    for t in src:
        module = "house" if t["name"] in HOUSE_BUILTINS else "products"
        schema = copy.deepcopy(t["parameters"])
        for (tn, prop) in ID_PROPS:
            if t["name"] == tn:
                schema["properties"][prop]["pattern"] = "^" + CARD_ID_PATTERN + "$"
        tools.append({"name": f"{module}__{t['name']}", "module": module, "description": t["description"],
                      "inputSchema": schema, "mutating": t["name"] in MUTATING})
    vocab = {"card_status": CARD_STATUS, "card_id_pattern": CARD_ID_PATTERN,
             "rooms": by["open_room"]["parameters"]["properties"]["room"]["enum"],
             "room_labels": {"product": "Products", "money": "Money"},
             "repos": by["show_purpose"]["parameters"]["properties"]["repo"]["enum"]}
    body = {"contractVersion": CONTRACT, "vocab": vocab, "tools": tools}
    return {"contractVersion": CONTRACT, "hash": hashlib.sha256(_canon(body).encode()).hexdigest(), "vocab": vocab, "tools": tools}


def render(m):
    return json.dumps(m, indent=1) + "\n"


def check():
    """True when the committed manifest equals a fresh build (byte for byte)."""
    return OUT.exists() and OUT.read_text() == render(build())


def load():
    """Committed manifest; refuses to return one that drifted from tools.json or whose hash is wrong."""
    if not check():
        raise SystemExit("tools.manifest.json is missing or stale: run `python3 house_manifest.py`")
    return json.loads(OUT.read_text())


def bare(name):
    return name.split("__", 1)[1]


def wire_tools(m, wire="bare"):
    """Tool list as the model sees it. bare = the v3 training form ({name, description, parameters}, no `pattern`); prefixed = wire names + pattern."""
    out = []
    for t in m["tools"]:
        params = copy.deepcopy(t["inputSchema"])
        if wire == "bare":
            for p in params.get("properties", {}).values():
                p.pop("pattern", None)
        out.append({"name": bare(t["name"]) if wire == "bare" else t["name"], "description": t["description"], "parameters": params})
    return out


class T(unittest.TestCase):
    def test_committed_manifest_is_fresh(self):
        self.assertTrue(check())

    def test_bare_wire_equals_legacy_tools_json(self):
        self.assertEqual(wire_tools(load(), "bare"), json.loads(SRC.read_text()))

    def test_names_valid_for_api(self):
        import re
        for t in load()["tools"]:
            self.assertRegex(t["name"], r"^[a-z][a-z0-9]*__[a-z][a-z0-9_]*$")
            self.assertLessEqual(len(t["name"]), 64)

    def test_hash_changes_with_schema(self):
        m = build(); body = {k: m[k] for k in ("contractVersion", "vocab", "tools")}
        self.assertEqual(m["hash"], hashlib.sha256(_canon(body).encode()).hexdigest())
        body["tools"][0]["description"] += "x"
        self.assertNotEqual(m["hash"], hashlib.sha256(_canon(body).encode()).hexdigest())

    def test_mutating_only_propose(self):
        self.assertEqual({t["name"] for t in load()["tools"] if t["mutating"]}, {"products__propose_queue_command"})


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.argv = sys.argv[:1]; unittest.main()
    elif "--check" in sys.argv:
        ok = check(); print("manifest fresh" if ok else "manifest DRIFT or missing"); sys.exit(0 if ok else 1)
    else:
        OUT.write_text(render(build())); print("wrote", OUT, build()["hash"][:12])
