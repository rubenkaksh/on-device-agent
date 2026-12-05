"""House AI predict runner (Qwen3-1.7B MLX + adapter). Same prompt symmetry as run_qwen: query + tools, no system prompt, greedy, enable_thinking=False."""
import argparse, json, sys, time
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from run_qwen import parse, read_jsonl  # noqa: E402

import house_manifest  # noqa: E402
TOOLS = house_manifest.wire_tools(house_manifest.load(), "bare")  # v3 adapter was trained on bare names
QWEN_TOOLS = [{"type": "function", "function": t} for t in TOOLS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "models/qwen3-1.7b-4bit"))
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=96)
    a = ap.parse_args()
    from mlx_lm import generate, load
    model, tok = load(a.model, adapter_path=a.adapter)
    rows = read_jsonl(a.gold)

    def run(r):
        prompt = tok.apply_chat_template([{"role": "user", "content": r["query"]}], tools=QWEN_TOOLS, add_generation_prompt=True, enable_thinking=False, tokenize=False)
        t = time.perf_counter()
        text = generate(model, tok, prompt=prompt, max_tokens=a.max_tokens, verbose=False)
        return text, (time.perf_counter() - t) * 1000

    for r in rows[:3]:
        run(r)
    with open(a.out, "w") as f:
        for r in rows:
            text, ms = run(r)
            text = text.replace("<think>", "").replace("</think>", "").strip()
            f.write(json.dumps({"id": r["id"], "calls": parse(text), "text": text, "latency_ms": round(ms, 1)}) + "\n")
    print("wrote", a.out, len(rows))


if __name__ == "__main__":
    main()
