"""Try the House AI v3 (Qwen3-1.7B + adapter) on typed queries. One query per line on stdin; blank line or Ctrl-D quits."""
import json, sys, time
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from run_qwen import parse  # noqa: E402
from mlx_lm import generate, load  # noqa: E402

import house_manifest  # noqa: E402
TOOLS = [{"type": "function", "function": t} for t in house_manifest.wire_tools(house_manifest.load(), "bare")]
model, tok = load(str(HERE / "models/qwen3-1.7b-4bit"), adapter_path=str(HERE / "models/qwen-adapter-house/best"))
tty = sys.stdin.isatty()
while True:
    if tty: print("> ", end="", flush=True)
    q = sys.stdin.readline().strip()
    if not q: break
    p = tok.apply_chat_template([{"role": "user", "content": q}], tools=TOOLS, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    t = time.perf_counter()
    text = generate(model, tok, prompt=p, max_tokens=96, verbose=False).replace("<think>", "").replace("</think>", "").strip()
    calls = parse(text)
    print(f"{q!r}\n   -> {json.dumps(calls) if calls else 'NO CALL: ' + text}   [{(time.perf_counter()-t)*1000:.0f} ms]", flush=True)
