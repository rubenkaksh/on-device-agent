"""Replay the 24 scenario utterances headlessly: today's House AI vs dogfood mode.

Writes one row per `claude -p` call to results/dogfood_baseline.jsonl. Nothing is ever run from a
reply: confirm cards are only text here. 24 scenarios x 2 arms = 48 calls per run.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

SPIKE = Path(__file__).resolve().parent
SANDBOX = SPIKE.parents[2]
ROLE_DART = SANDBOX / "workspaces/creators_house/house/lib/ai/house_role.dart"
SCENARIOS = SANDBOX / "docs/creators-house/design/house-ai-dogfood-scenarios.jsonl"
BIN = str(SPIKE / "bin/house-local")
MUTATING = [f"Bash({p}queue {s}:*)" for p in ("", "rtk ") for s in ("add", "approve", "status", "set")]
DENIED = ["rtk", "codegraph", "queue", "cat", "head", "tail", "ls", "grep", "find", "sed", "awk", "wc", "git"]

LITERAL = re.compile(r"\s*(?://[^\n]*\n\s*)*(r?)('''|\"\"\"|'|\")((?:\\.|(?!\2).)*)\2", re.S)


def dart_string(source, start):
    """Adjacent Dart string literals beginning at source[start:], joined."""
    parts, pos = [], start
    while m := LITERAL.match(source, pos):
        raw, quote, body = m.groups()
        if len(quote) == 3 and body.startswith("\n"):
            body = body[1:]
        if not raw:
            body = re.sub(r"\\(.)", lambda e: {"n": "\n", "t": "\t"}.get(e[1], e[1]), body, flags=re.S)
        parts.append(body)
        pos = m.end()
    if not parts:
        raise SystemExit(f"no string literal found in {ROLE_DART}")
    return "".join(parts)


def roles():
    src = ROLE_DART.read_text()
    base = re.search(r"const\s+houseRoleText\s*=", src)
    dog = re.search(r"houseDogfoodRoleText\(String\s+bin\)\s*(?:=>|\{\s*return)", src)
    if not base or not dog:
        raise SystemExit(f"houseRoleText / houseDogfoodRoleText not found in {ROLE_DART}")
    text = dart_string(src, dog.end())
    text = text.replace("${bin}", BIN).replace("$bin", BIN)
    return dart_string(src, base.end()), text


def arm_flags(arm, role):
    flags = ["--append-system-prompt", role, "--permission-mode", "default", "--allowedTools"]
    if arm == "baseline":
        return flags + ["Read", "Grep", "Glob", "Bash(queue list:*)", "Bash(queue show:*)",
                        "--disallowedTools", *MUTATING]
    return flags + [f"Bash({BIN}:*)", "--tools", "Bash", "--strict-mcp-config",
                    "--disallowedTools", *[f"Bash({c}:*)" for c in DENIED]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--arms", default="baseline,dogfood")
    ap.add_argument("--only", help="comma separated scenario ids")
    ap.add_argument("--scenarios", default=str(SCENARIOS))
    ap.add_argument("--out", default=str(SPIKE / "results/dogfood_baseline.jsonl"))
    ap.add_argument("--claude", default=os.environ.get("CLAUDE_BIN", "claude"))
    ap.add_argument("--dry-run", action="store_true", help="print the call count and exit")
    a = ap.parse_args(argv)
    rows = [json.loads(x) for x in Path(a.scenarios).read_text().splitlines() if x.strip()]
    if a.only:
        rows = [r for r in rows if r["id"] in a.only.split(",")]
    arms = a.arms.split(",")
    base_role, dog_role = roles()
    total = len(rows) * len(arms) * a.runs
    print(f"{total} claude -p calls ({len(rows)} scenarios, arms {a.arms}, runs {a.runs}), model sonnet")
    if a.dry_run:
        return 0
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Headless calls must not land in the log that scores the owner's session.
    env = {**os.environ, "HOUSE_LOCAL_LOG": str(SPIKE / "logs/house_local_baseline.jsonl")}
    failed = 0
    with out.open("w") as f:
        for run in range(1, a.runs + 1):
            for arm in arms:
                role = base_role if arm == "baseline" else dog_role
                for r in rows:
                    t0 = time.monotonic()
                    cmd = [a.claude, "-p", r["utterance"], "--output-format", "json", "--model", "sonnet",
                           *arm_flags(arm, role)]
                    try:
                        p = subprocess.run(cmd, cwd=SANDBOX, env=env, capture_output=True, text=True,
                                           timeout=180, stdin=subprocess.DEVNULL)
                        res = json.loads(p.stdout)
                        error = res.get("result") if res.get("is_error") or p.returncode else None
                    except (subprocess.TimeoutExpired, json.JSONDecodeError) as e:
                        res, error = {}, type(e).__name__
                    failed += error is not None
                    f.write(json.dumps({"arm": arm, "run": run, "id": r["id"], "utterance": r["utterance"],
                                        "usage": res.get("usage") or {}, "reply": res.get("result"),
                                        "session_id": res.get("session_id"), "error": error,
                                        "latency_ms": int((time.monotonic() - t0) * 1000)}) + "\n")
                    f.flush()
                    print(f"{arm} {r['id']} {'ERROR ' + str(error)[:80] if error else 'ok'}", flush=True)
    print(f"wrote {out} ({failed} failed)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
