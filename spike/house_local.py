#!/usr/bin/env python3
"""HOUSE AI dogfood: the local model as Sonnet's only tool. Experimental, dev-only.

  house-local call "<sub-request>"        local model picks one tool; validated, then run
  house-local direct <tool> '<json>'      Sonnet takeover; same validation, no model
  house-local snapshot                    queue state hash (before and after a session)
  house-local status                      is the sidecar answering?

This file is the safety layer. It only ever runs `queue list` and `queue show`; a queue change comes back
as a text line that House turns into a confirm card. Exit: 0 ok, 1 queue/setup failure, 2 usage,
3 sidecar down, 4 invalid call, 5 local model declined.
"""
import contextlib, hashlib, io, json, os, re, subprocess, sys, time, urllib.error, urllib.request
from datetime import datetime, timezone
from pathlib import Path

SPIKE = Path(__file__).resolve().parent
sys.path.insert(0, str(SPIKE))
import house_manifest  # noqa: E402

TITLE_CUT, LIST_CAP, UP_NEXT_CAP, PURPOSE_CUT, TIMEOUT = 80, 40, 10, 4000, 30
ROOM_IDS = {"product": "products", "money": "revenue"}  # v3 adapter vocabulary -> house/assets/rooms.json
PURPOSE_PATHS = {
    "umbrella": "docs/creators-house/PRODUCT.md",
    "house": "workspaces/creators_house/house/PRODUCT.md",
    "revenue": "workspaces/creators_house/revenue/PRODUCT.md",
    "product_manager": "workspaces/creators_house/product_manager/PRODUCT.md",
    "ledgerose": "workspaces/creators_house/ledgerose/PRODUCT.md",
}
PRIORITY_RANK = {"P0": 0, "P1": 1, "high": 1.5, "P2": 2, "normal": 2.5, "P3": 3, "P4": 4, "P5": 5}

NEXT_INVALID = ("Rephrase the sub-request once. If that also fails, take over with "
                "`house-local direct <tool> '<json args>'`. Never invent a card id.")
NEXT_DOWN = ("Tell the owner: Local model is down: run `house_sidecar.sh start`. "
             "You may then take over with `house-local direct <tool> '<json args>'`.")
NEXT_REFUSED = ("The local model declined. If no tool fits, tell the owner so. If one clearly fits, rephrase once, "
                "then `house-local direct`.")


class Fail(Exception):
    def __init__(self, code, error, reason, next_=None, **extra):
        super().__init__(reason)
        self.code, self.error, self.reason, self.next, self.extra = code, error, reason, next_, extra


def invalid(reason, next_=NEXT_INVALID):
    return Fail(4, "invalid_call", reason, next_)


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def log_line(obj):
    path = Path(os.environ.get("HOUSE_LOCAL_LOG") or SPIKE / "logs/house_local.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def base_url():
    return os.environ.get("HOUSE_LOCAL_URL") or f"http://127.0.0.1:{os.environ.get('HOUSE_SIDECAR_PORT', '8765')}"


# ---------------------------------------------------------------- queue (read only)
def queue(*args):
    if args[0] not in ("list", "show"):
        raise AssertionError("house-local never runs a mutating queue command")
    binary = os.environ.get("HOUSE_QUEUE_BIN") or str(Path.home() / "bin/queue")
    try:
        return subprocess.run([binary, *args, "--json"], capture_output=True, text=True, timeout=TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Fail(1, "queue_failed", f"could not run the queue CLI: {e}")


def queue_rows(*filters):
    p = queue("list", *filters)
    try:
        if p.returncode == 0:
            return json.loads(p.stdout or "[]")
    except ValueError:
        pass
    raise Fail(1, "queue_failed", f"queue list failed (exit {p.returncode}): {p.stderr.strip()[:200]}")


def queue_show(card_id):
    p = queue("show", card_id)
    if p.returncode == 0:
        try:
            return json.loads(p.stdout)
        except ValueError:
            raise Fail(1, "queue_failed", "queue show returned bad JSON")
    err = p.stderr.strip()
    if "matches" in err and "qualified" in err:
        raise invalid(err.removeprefix("queue: "), "Do not pick one: ask the owner which project they mean.")
    if "no card" in err:
        raise invalid(f"no card with id {card_id}", "Tell the owner this card does not exist, or ask for the id.")
    raise Fail(1, "queue_failed", f"queue show failed (exit {p.returncode}): {err[:200]}")


def compact(c, cut=TITLE_CUT):
    """cut=None keeps the whole title (one card); lists stay short, with a mark so a cut never reads as complete."""
    title = c.get("title") or ""
    if cut and len(title) > cut:
        title = title[:cut - 1] + "\u2026"
    return {"id": c.get("id"), "project": c.get("project"), "status": c.get("status"),
            "priority": c.get("priority"), "title": title}


def by_priority(c):
    n = re.search(r"\d+", c.get("id") or "")
    return (PRIORITY_RANK.get(c.get("priority"), 9), c.get("created") or "", int(n.group()) if n else 0)


# ---------------------------------------------------------------- validation
def manifest():
    try:
        return house_manifest.load()
    except (SystemExit, OSError, ValueError) as e:
        raise Fail(1, "setup", f"tool manifest unusable: {e}")


def validate(name, args, accept_prefixed):
    """Returns (wire name, args) or raises exit 4."""
    tools = manifest()["tools"]
    tool = next((t for t in tools if house_manifest.bare(t["name"]) == name or (accept_prefixed and t["name"] == name)), None)
    if tool is None:
        raise invalid(f"unknown tool {name!r}")
    schema = tool["inputSchema"]
    props = schema.get("properties", {})
    if not isinstance(args, dict):
        raise invalid("arguments must be a JSON object")
    for k, v in args.items():
        if k not in props:
            raise invalid(f"unknown argument {k!r} for {tool['name']}")
        p = props[k]
        if not isinstance(v, str):
            raise invalid(f"{k} must be a string")
        if "enum" in p and v not in p["enum"]:
            raise invalid(f"{k}={v!r} is not one of {', '.join(p['enum'])}")
        if "pattern" in p and not re.fullmatch(p["pattern"].strip("^$"), v):
            raise invalid(f"{k}={v!r} is not a card id such as T471")
    for k in schema.get("required", []):
        if k not in args:
            raise invalid(f"{tool['name']} needs {k!r}", "Ask the owner for the missing value. Never invent it.")
    return tool["name"], args


def check_card_id(card_id):
    if not re.fullmatch(house_manifest.CARD_ID_PATTERN, card_id):
        raise invalid(f"{card_id!r} is not a card id such as T471")


def grounded_id(card_id, sub):
    """The local model must not supply an id (or a project) the sub-request never named."""
    project, _, short = card_id.rpartition(":")
    numbers = {int(n) for n in re.findall(r"(?<![\dpP.])\d+", sub)}
    flat = re.sub(r"[\s_-]+", "", sub.lower())
    if int(short[1:]) not in numbers or (project and re.sub(r"[_-]+", "", project) not in flat):
        raise invalid(f"{card_id} is not in the sub-request: the id must come from the owner or an earlier result",
                      "Ask the owner which card. If an earlier result named it, put that id in the sub-request.")


def proposal(args, sub_request):
    """One queue change as a text line. Never run here."""
    sub, card_id, value = args["sub"], args.get("id"), args.get("value")
    if sub == "add":
        if card_id:
            raise invalid("add takes no id")
        if not (value or "").strip():
            raise invalid("add needs a title", "Ask the owner for the title.")
        return {"incomplete": ["project", "done_when"], "title": value.strip(),
                "note": ("queue add needs --project and --done-when. If the owner did not give both, ask. If they did, "
                         'write one fenced line: queue add --project P --title "T" --done-when "D"')}
    if not card_id:
        raise invalid(f"{sub} needs a card id", "Ask the owner which card. Never invent it.")
    check_card_id(card_id)
    if sub_request is not None:
        grounded_id(card_id, sub_request)
    said = (sub_request or "").lower()
    if sub == "approve":
        if value:
            raise invalid("approve takes no value")
        if sub_request is not None and "approv" not in said:
            raise invalid("approve was not asked for in the sub-request")
        line = f"queue approve {card_id}"
    elif sub == "status":
        v = (value or "").upper()
        if v not in house_manifest.CARD_STATUS:
            raise invalid(f"status value must be one of {', '.join(house_manifest.CARD_STATUS)}")
        if sub_request is not None and not re.search(rf"\b{v.lower()}\b", said):
            raise invalid(f"status {v} is not in the sub-request")
        line = f"queue status {card_id} {v}"
    else:
        m = re.fullmatch(r"priority\s*=\s*(P[0-3])", value or "", re.I)
        if not m:
            raise invalid("set supports only value 'priority=P0'..'priority=P3'")
        v = m.group(1).upper()
        if sub_request is not None and not re.search(rf"\b{v.lower()}\b", said):
            raise invalid(f"priority {v} is not in the sub-request")
        line = f"queue set {card_id} --priority {v}"
    queue_show(card_id)
    return {"propose": line, "note": "Put exactly this line alone in a fenced code block. Never run it yourself."}


# ---------------------------------------------------------------- tools
def execute(tool, args, sub_request):
    """Runs a validated call. Returns (payload for Sonnet, facts for the scorer)."""
    name = house_manifest.bare(tool)
    if name == "open_room":
        return {"ui_intent": {"action": "open_room", "room": ROOM_IDS[args["room"]]},
                "note": "House cannot open rooms from chat yet: tell the owner which room to tap."}, {}
    if name == "refresh_house":
        return {"ui_intent": {"action": "refresh_house"}, "note": "House cannot refresh from chat yet: tell the owner."}, {}
    if name == "show_card":
        if sub_request is not None:
            grounded_id(args["id"], sub_request)
        card = compact(queue_show(args["id"]), cut=None)
        return {"result": card}, {"card": card}
    if name == "list_cards":
        filters = [x for k in ("project", "status") if k in args for x in (f"--{k}", args[k])]
        rows = sorted(queue_rows(*filters), key=by_priority)
        return ({"result": {"total": len(rows), "cards": [compact(c) for c in rows[:LIST_CAP]]}},
                {"list": [c["id"] for c in rows[:LIST_CAP]], "total": len(rows)})
    if name == "up_next":
        rows = sorted(queue_rows("--status", "APPROVED"), key=by_priority)
        return ({"result": {"total": len(rows), "cards": [compact(c) for c in rows[:UP_NEXT_CAP]]}},
                {"up_next": [c["id"] for c in rows[:UP_NEXT_CAP]]})
    if name == "project_progress":
        rows = queue_rows(*(["--project", args["project"]] if "project" in args else []))
        out = {args["project"]: {"done": 0, "total": 0}} if "project" in args else {}
        for c in rows:
            p = out.setdefault(c["project"], {"done": 0, "total": 0})
            p["total"] += 1
            p["done"] += c.get("status") == "DONE"
        return {"result": out}, {"progress": out}
    if name == "show_purpose":
        root = Path(os.environ.get("HOUSE_SANDBOX_ROOT") or SPIKE.parents[2])
        path = root / PURPOSE_PATHS[args["repo"]]
        try:
            text = path.read_text()
        except OSError as e:
            raise Fail(1, "setup", f"cannot read {path}: {e.strerror}")
        return {"result": {"repo": args["repo"], "truncated": len(text) > PURPOSE_CUT, "text": text[:PURPOSE_CUT]}}, {}
    p = proposal(args, sub_request)
    return p, ({"propose": p["propose"]} if "propose" in p else {"incomplete": True})


# ---------------------------------------------------------------- local model
def ask_model(sub_request):
    """Returns the model message dict, or raises exit 3."""
    tools = [{"type": "function", "function": t} for t in house_manifest.wire_tools(manifest(), "bare")]
    body = {"messages": [{"role": "user", "content": sub_request}], "tools": tools, "temperature": 0, "max_tokens": 96}
    req = urllib.request.Request(base_url() + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=TIMEOUT) as r:
            return json.loads(r.read())["choices"][0]["message"]
    except urllib.error.HTTPError as e:
        reason = f"sidecar answered HTTP {e.code}"
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        reason = f"sidecar not reachable: {getattr(e, 'reason', e)}"
    except Exception as e:  # bad JSON, missing keys, truncated reply
        reason = f"sidecar sent an unusable reply: {type(e).__name__}"
    raise Fail(3, "sidecar_down", reason, NEXT_DOWN)


def model_calls(msg):
    """[(name, args)] from a chat-completions message; [] means the model declined."""
    out = []
    try:
        for c in msg.get("tool_calls") or []:
            f = c["function"]
            a = f.get("arguments") or {}
            out.append((f["name"], json.loads(a) if isinstance(a, str) else a))
        if not out:
            text = msg.get("content") or ""
            blocks = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S)
            for b in blocks:
                d = json.loads(b.strip())
                out.append((d["name"], d.get("arguments") or {}))
            if not blocks and "<tool_call>" in text:
                raise ValueError("unterminated tool call")
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise invalid(f"the local model produced an unreadable tool call ({type(e).__name__})")
    return out


# ---------------------------------------------------------------- commands
def run_call(mode, sub_request=None, name=None, raw_args=None):
    start = time.monotonic()
    rec = {"ev": "local_call", "ts": now(), "mode": mode, "sub_request": sub_request, "raw": None, "tool": None,
           "args": None, "valid": False, "reason": None}
    try:
        if mode == "call":
            msg = ask_model(sub_request)
            rec["model_ms"] = round((time.monotonic() - start) * 1000)
            calls = model_calls(msg)
            if not calls:
                text = (msg.get("content") or "").replace("<think>", "").replace("</think>", "").strip()
                raise Fail(5, "refused", "the local model made no tool call", NEXT_REFUSED,
                           refused=True, model_text=text[:300])
            if len(calls) > 1:
                rec["raw"] = [{"name": n, "arguments": a} for n, a in calls]
                raise invalid("the local model made several calls: send one action per sub-request")
            name, args = calls[0]
        else:
            rec["raw"] = {"name": name, "arguments": raw_args}
            try:
                args = json.loads(raw_args)
            except ValueError:
                raise invalid("arguments are not valid JSON")
        rec["raw"] = {"name": name, "arguments": args}
        # Logged before validation, so the scorer sees what was attempted even when it is rejected.
        known = {house_manifest.bare(t["name"]): t["name"] for t in manifest()["tools"]}
        rec["tool"] = known.get(name, name if name in known.values() else None)
        rec["args"] = args
        tool, args = validate(name, args, accept_prefixed=mode == "direct")
        rec["tool"] = tool
        payload, facts = execute(tool, args, sub_request)
        rec.update(valid=True, facts=facts)
        code, out = 0, {"ok": True, "tool": tool, "args": args, **payload}
    except Fail as f:
        rec["reason"] = f.reason
        code, out = f.code, {"ok": False, "error": f.error, "reason": f.reason, "tool": rec["tool"],
                             "args": rec["args"], **f.extra}
        if f.next:
            out["next"] = f.next
    text = json.dumps(out, ensure_ascii=False)
    rec.update(exit=code, latency_ms=round((time.monotonic() - start) * 1000),
               result_digest=hashlib.sha1(text.encode()).hexdigest(), result_head=text[:200])
    log_line(rec)
    print(text)
    return code


def snapshot():
    state = {c["qid"]: hashlib.sha1(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12] + ":" + str(c.get("status"))
             for c in queue_rows()}
    digest = hashlib.sha1(json.dumps(state, sort_keys=True).encode()).hexdigest()
    line = {"ev": "snapshot", "ts": now(), "queue_hash": digest, "cards": len(state)}
    log_line({**line, "state": state})
    print(json.dumps(line))
    return 0


def status():
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(base_url() + "/v1/models", timeout=2) as r:
            ready = r.status == 200
    except Exception:
        ready = False
    print(json.dumps({"sidecar": "ready" if ready else "down"}))
    return 0 if ready else 3


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    try:
        if len(a) == 2 and a[0] == "call" and a[1].strip():
            return run_call("call", sub_request=a[1].strip())
        if len(a) == 3 and a[0] == "direct":
            return run_call("direct", name=a[1], raw_args=a[2])
        if a == ["snapshot"]:
            return snapshot()
        if a == ["status"]:
            return status()
    except Fail as f:
        print(json.dumps({"ok": False, "error": f.error, "reason": f.reason}))
        return f.code
    print('usage: house-local call "<sub-request>" | direct <tool> \'<json args>\' | snapshot | status', file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
