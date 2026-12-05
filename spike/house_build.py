#!/usr/bin/env python3
"""Validate House AI seat files, dedupe, split, and write model-ready files.

Run from spike/:  python3 house_build.py [--selftest]
Reads data/house/seats/{t1..t5,golden,heldout}.jsonl, data/house/real_{train,heldout}.jsonl, data/house/tools.manifest.json (via house_manifest.py).
Writes data/house/{train,val,golden,heldout,real_heldout}.jsonl, data/house/mlx/{train,valid}.jsonl, data/house/build_report.json.
"""
import json, random, re, sys, unittest
from collections import Counter
from pathlib import Path

H = Path(__file__).resolve().parent / "data" / "house"
import house_manifest
MANIFEST = house_manifest.load()  # refuses a stale manifest; run `python3 house_manifest.py` after editing tools.json
VOCAB = MANIFEST["vocab"]
ID_RE = VOCAB["card_id_pattern"]
TOOLS = house_manifest.wire_tools(MANIFEST, "bare")  # bare names = the v3 training form
TOOL_BY = {t["name"]: t for t in TOOLS}
QWEN_TOOLS = [{"type": "function", "function": t} for t in TOOLS]
KINDS = {"positive", "offtopic", "nearmiss", "missing_arg"}
NEAR = 0.8

def _or(xs):
    return ", ".join(xs[:-1]) + " or " + xs[-1]


ASK = {
    "open_room": f"Which room would you like to open: {_or([VOCAB['room_labels'][r] for r in VOCAB['rooms']])}?",
    "show_card": "Which card do you mean? Give me its id, like T471.",
    "show_purpose": f"Which repo's purpose: {_or(VOCAB['repos'])}?",
    "project_progress": "Which project do you mean?",
    "propose_queue_command": "Which card id and what change: approve, status, set or add?",
    "list_cards": "Which project or status do you want to list?",
    None: "What would you like to do: open a room, list or show cards, see what is next, or change a card?",
}
REFUSE = {"offtopic": "Sorry, I can only help with your Creator's House.",
          "nearmiss": "Sorry, I can't do that from the House."}


def toks(s):
    return set(re.findall(r"[a-z0-9']+", s.lower()))


def validate_call(c):
    t = TOOL_BY.get(c.get("name"))
    if not t:
        return f"unknown tool {c.get('name')}"
    props = t["parameters"]["properties"]
    args = c.get("arguments", {})
    if not isinstance(args, dict):
        return "args not dict"
    for k, v in args.items():
        if k not in props:
            return f"extra key {k}"
        if "enum" in props[k] and v not in props[k]["enum"]:
            return f"bad enum {k}={v}"
        if not isinstance(v, str) or not v:
            return f"non-string {k}"
    for k in t["parameters"]["required"]:
        if k not in args:
            return f"missing required {k}"
    if c["name"] == "propose_queue_command":
        s = args.get("sub")
        if s != "add" and "id" not in args:
            return "id required unless add"
        if s in ("status", "set", "add") and "value" not in args:
            return "value required"
        if s == "status" and args.get("value") not in VOCAB["card_status"]:
            return "bad status value"
        if "id" in args and not re.fullmatch(ID_RE, args["id"]):
            return f"bad id {args['id']}"
    if c["name"] == "show_card" and not re.fullmatch(ID_RE, args.get("id", "")):
        return f"bad id {args.get('id')}"
    return None


def validate_row(r):
    if not isinstance(r.get("query"), str) or not r["query"].strip():
        return "no query"
    k = r.get("kind")
    if k not in KINDS:
        return f"bad kind {k}"
    a = r.get("answers")
    if k == "positive":
        if not (isinstance(a, list) and len(a) == 1):
            return "positive needs 1 answer"
        return validate_call(a[0])
    if a != []:
        return "non-positive must have []"
    if k == "missing_arg" and r.get("target_tool") not in TOOL_BY and r.get("target_tool") is not None:
        return "bad target_tool"
    return None


def load(path, tag):
    rows, bad = [], []
    for i, l in enumerate(Path(path).read_text().splitlines()):
        if not l.strip():
            continue
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            bad.append((tag, i, "json")); continue
        e = validate_row(r)
        if e:
            bad.append((tag, i, e, r.get("query"))); continue
        r["seat"] = tag
        rows.append(r)
    return rows, bad


def dedupe(rows, against, drop_log):
    ref = [(toks(q), q.lower().strip()) for q in against]
    out, seen = [], set()
    for r in rows:
        q = r["query"].lower().strip()
        t = toks(r["query"])
        if q in seen or any(q == rq or (t and len(t & rt) / len(t | rt) >= NEAR) for rt, rq in ref):
            drop_log.append(r["query"]); continue
        seen.add(q); out.append(r)
    return out


def target_msg(r):
    if r["kind"] == "positive":
        c = r["answers"][0]
        return {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}]}
    if r["kind"] == "missing_arg":
        return {"role": "assistant", "content": ASK.get(r.get("target_tool"), ASK[None])}
    return {"role": "assistant", "content": REFUSE[r["kind"]]}


def main():
    seats = H / "seats"
    report, bad_all = {}, []
    def L(name, tag=None):
        rows, bad = load(seats / f"{name}.jsonl", tag or name); bad_all.extend(bad); return rows
    gold = L("golden"); held = L("heldout")
    real_tr = [dict(r, seat="real") for r in map(json.loads, (H / "real_train.jsonl").read_text().splitlines())]
    real_ho = [dict(r, seat="real") for r in map(json.loads, (H / "real_heldout.jsonl").read_text().splitlines())]
    train = []
    for t in ("t1", "t2", "t3", "t4", "t5", "t6"):
        p = seats / f"{t}.jsonl"
        if p.exists(): train += L(t)
    train += real_tr
    drops = {"golden": [], "heldout": [], "train": []}
    gold = dedupe(gold, [], drops["golden"])
    held = dedupe(held, [r["query"] for r in gold], drops["heldout"])
    real_ho = dedupe(real_ho, [r["query"] for r in gold + held], [])
    train = dedupe(train, [r["query"] for r in gold + held + real_ho], drops["train"])
    # split train by group
    groups = sorted({r.get("group", r["query"]) for r in train})
    random.Random(42).shuffle(groups)
    val_g = set(groups[: max(1, len(groups) // 10)])
    tr = [r for r in train if r.get("group", r["query"]) not in val_g]
    va = [r for r in train if r.get("group", r["query"]) in val_g]
    def tag(rows, pre):
        for i, r in enumerate(rows):
            r["id"] = f"{pre}-{i:04d}"; r["tools"] = TOOLS
        return rows
    sets = {"train": tag(tr, "htr"), "val": tag(va, "hva"), "golden": tag(gold, "hg"), "heldout": tag(held, "hh"), "real_heldout": tag(real_ho, "hrh")}
    for n, rows in sets.items():
        (H / f"{n}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        report[n] = {"rows": len(rows), "kinds": dict(Counter(r["kind"] for r in rows)),
                     "tools": dict(Counter(r["answers"][0]["name"] for r in rows if r["kind"] == "positive"))}
    (H / "mlx").mkdir(exist_ok=True)
    for n, f in (("train", "train"), ("val", "valid")):
        (H / "mlx" / f"{f}.jsonl").write_text("".join(json.dumps({"messages": [{"role": "user", "content": r["query"]}, target_msg(r)], "tools": QWEN_TOOLS}) + "\n" for r in sets[n]))
    report["manifest_hash"] = MANIFEST["hash"]
    report["invalid_rows"] = len(bad_all); report["invalid_sample"] = bad_all[:15]
    report["dropped_near_dup"] = {k: len(v) for k, v in drops.items()}
    (H / "build_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: (v if k not in ("invalid_sample",) else len(v)) for k, v in report.items()}, indent=1))


class T(unittest.TestCase):
    def test_validate(self):
        ok = {"query": "approve T1", "kind": "positive", "answers": [{"name": "propose_queue_command", "arguments": {"sub": "approve", "id": "T1"}}]}
        self.assertIsNone(validate_row(ok))
        bad = json.loads(json.dumps(ok)); bad["answers"][0]["arguments"]["id"] = "card 1"
        self.assertIsNotNone(validate_row(bad))
        bad2 = {"query": "x", "kind": "nearmiss", "answers": [{"name": "up_next", "arguments": {}}]}
        self.assertIsNotNone(validate_row(bad2))
        self.assertIsNotNone(validate_row({"query": "x", "kind": "positive", "answers": [{"name": "open_room", "arguments": {"room": "art"}}]}))
    def test_dedupe(self):
        d = []
        out = dedupe([{"query": "open the revenue room"}, {"query": "something else"}], ["open the revenue room please"], d)
        self.assertEqual([r["query"] for r in out], ["something else"])


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.argv = sys.argv[:1]; unittest.main()
    else:
        main()
