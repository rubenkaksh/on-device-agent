"""Needle 3 runner for the rose-chart spike.

  build-data -> data/needle/train.jsonl ({"query","tools","answers"} per the Phase 6 format)
  predict    -> predictions JSONL for score.py

Same query + tools.json as Qwen, no system prompt (auto_date off), stateless.
`calls` = function_calls (what the app would execute). Calls Needle suppressed by its
confidence gate are logged in `suppressed` and scored separately as a variant.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("NEEDLE_TELEMETRY", "0")

HERE = Path(__file__).parent
DATA = HERE / "data"
TOOLS = json.loads((DATA / "tools.json").read_text())


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def build_data(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        rows = [{"query": r["query"], "tools": TOOLS, "answers": r["answers"]} for r in read_jsonl(DATA / f"{split}_actions.jsonl")]
        (out / f"{split}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
        print(split, len(rows))


def norm_calls(calls):
    return [{"name": c.get("name"), "arguments": c.get("arguments") or {}} for c in (calls or [])]


def predict(weights, gold, out, limit):
    import needle

    m = needle.Needle(tools=json.dumps(TOOLS), weights=weights, auto_date=False, stateless=True)
    rows = read_jsonl(gold)[: limit or None]
    for r in rows[:3]:  # warm-up
        m.complete(r["query"])
    with open(out, "w") as f:
        for r in rows:
            t = time.perf_counter()
            try:
                res = m.complete(r["query"])
                ms = (time.perf_counter() - t) * 1000
                ok = res.get("success", False) and res.get("type") == "call"
                calls = norm_calls(res.get("function_calls")) if ok else None
                rec = {"id": r["id"], "calls": calls, "text": None, "latency_ms": round(ms, 1),
                       "suppressed": norm_calls(res.get("suppressed_calls")),
                       "confidence": res.get("confidence")}
            except Exception as e:  # engine error = unparseable
                rec = {"id": r["id"], "calls": None, "text": None, "latency_ms": None, "error": str(e)}
            f.write(json.dumps(rec) + "\n")
    m.close()
    # variant: suppressed calls counted as emitted (what an ungated runtime would do)
    variant = Path(out).with_name(Path(out).stem + "_ungated.jsonl")
    with open(variant, "w") as f:
        for rec in read_jsonl(out):
            if rec.get("calls") == [] and rec.get("suppressed"):
                rec = dict(rec, calls=rec["suppressed"])
            f.write(json.dumps(rec) + "\n")
    print("wrote", out, "and", variant, len(rows))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-data")
    b.add_argument("--out", default=str(DATA / "needle"))
    p = sub.add_parser("predict")
    p.add_argument("--weights", required=True)
    p.add_argument("--gold", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "build-data":
        build_data(a.out)
    else:
        predict(a.weights, a.gold, a.out, a.limit)


if __name__ == "__main__":
    main()
