"""Qwen3-1.7B (MLX 4-bit) runner for the rose-chart spike.

  build-data  -> data/mlx/{train,valid}.jsonl (chat format with tools, for mlx_lm.lora --mask-prompt)
  predict     -> predictions JSONL for score.py

Prompt symmetry (Opus review fix 4): action rows get only the query + tools.json, no system prompt,
no chart. Q&A rows get tools + the chart rendered as text + the question. Greedy decoding,
enable_thinking=False in both training and inference.
"""
import argparse
import json
import re
import time
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data"
TOOLS = json.loads((DATA / "tools.json").read_text())
QWEN_TOOLS = [{"type": "function", "function": t} for t in TOOLS]

REFUSE = {
    "offtopic": "Sorry, I can only help with your revenue dashboard.",
    "nearmiss": "Sorry, I can't do that from the dashboard.",
}
ASK = {
    "open_stream": "Which revenue stream would you like to open?",
    "highlight_category": "Which category would you like to highlight: Stream, Network, Products or Others?",
}


def money(minor):
    return f"${minor / 100:,.2f}"


def chart_text(chart):
    cats = {c["id"]: c["label"] for c in chart["categories"]}
    lines = [f"Revenue dashboard ({chart.get('currency', 'USD')}):"]
    for s in chart["streams"]:
        lines.append(f"- {s['label']} [id: {s['id']}, category: {cats.get(s['category_id'], 'Others')}]: {money(s['gross_minor'])}")
    return "\n".join(lines)


def user_msg(row, qa):
    if qa:
        return {"role": "user", "content": f"{chart_text(row['chart'])}\n\nQuestion: {row['query']}"}
    return {"role": "user", "content": row["query"]}


def target_msg(row, qa):
    if qa:
        return {"role": "assistant", "content": row["expected"]["text"]}
    if row["kind"] == "positive":
        c = row["answers"][0]
        return {"role": "assistant", "content": "",
                "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}]}
    if row["kind"] == "missing_arg":
        q = row["query"].lower()
        key = "highlight_category" if ("categor" in q or "highlight" in q or "group" in q) else "open_stream"
        return {"role": "assistant", "content": ASK[key]}
    return {"role": "assistant", "content": REFUSE.get(row["kind"], REFUSE["offtopic"])}


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def build_data(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split, name in (("train", "train"), ("val", "valid")):
        rows = []
        for r in read_jsonl(DATA / f"{split}_actions.jsonl"):
            rows.append({"messages": [user_msg(r, False), target_msg(r, False)], "tools": QWEN_TOOLS})
        for r in read_jsonl(DATA / f"{split}_qa.jsonl"):
            rows.append({"messages": [user_msg(r, True), target_msg(r, True)], "tools": QWEN_TOOLS})
        (out / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
        print(name, len(rows))


TOOL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def parse(text):
    """Return list of calls, [] when the model answered in text, None when a tool_call is unparseable."""
    blocks = TOOL_RE.findall(text)
    if not blocks:
        return None if "<tool_call>" in text else []
    calls = []
    for b in blocks:
        try:
            o = json.loads(b)
            calls.append({"name": o["name"], "arguments": o.get("arguments", {}) or {}})
        except (json.JSONDecodeError, KeyError, TypeError):
            return None
    return calls


def predict(model_path, adapter, gold, out, qa, max_tokens, limit):
    from mlx_lm import generate, load

    model, tok = load(model_path, adapter_path=adapter)
    rows = read_jsonl(gold)[: limit or None]

    def run(r):
        prompt = tok.apply_chat_template([user_msg(r, qa)], tools=QWEN_TOOLS, add_generation_prompt=True,
                                         enable_thinking=False, tokenize=False)
        t = time.perf_counter()
        text = generate(model, tok, prompt=prompt, max_tokens=max_tokens, verbose=False)
        return text, (time.perf_counter() - t) * 1000

    for r in rows[:3]:  # warm-up, not recorded
        run(r)
    with open(out, "w") as f:
        for r in rows:
            text, ms = run(r)
            text = text.replace("<think>", "").replace("</think>", "").strip()
            rec = {"id": r["id"], "calls": parse(text), "text": text, "latency_ms": round(ms, 1)}
            f.write(json.dumps(rec) + "\n")
    print("wrote", out, len(rows))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-data")
    b.add_argument("--out", default=str(DATA / "mlx"))
    p = sub.add_parser("predict")
    p.add_argument("--model", default=str(HERE / "models/qwen3-1.7b-4bit"))
    p.add_argument("--adapter", default=None)
    p.add_argument("--gold", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--qa", action="store_true")
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "build-data":
        build_data(a.out)
    else:
        predict(a.model, a.adapter, a.gold, a.out, a.qa, a.max_tokens, a.limit)


if __name__ == "__main__":
    main()
