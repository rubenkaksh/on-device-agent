"""house_local.py is the safety layer: a wrong action executed fails the dogfood. Fake sidecar, fake queue."""
import json, os, socket, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

SPIKE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SPIKE))
import house_local  # noqa: E402

CARDS = [
    ("creators_house", "T551", "DRAFT", "P0", "auth failure " + "x" * 120),
    ("creators_house", "T550", "DRAFT", "P1", "engine picker"),
    ("creators_house", "T553", "DRAFT", "P1", "cost record"),
    ("creators_house", "T471", "DONE", None, "big bet"),
    ("revenue", "T100", "APPROVED", "P2", "later"),
    ("revenue", "T101", "APPROVED", "P0", "first"),
    ("revenue", "T102", "APPROVED", None, "no priority"),
    ("revenue", "T103", "DONE", "P1", "done one"),
    ("librosa-service", "T521", "BLOCKED", "P2", "guitar"),
    ("on-device-agent", "T521", "DRAFT", "P2", "retrain"),
]


def rows():
    return [{"id": i, "qid": f"{p}:{i}", "project": p, "title": t, "status": s, "priority": pr,
             "done_when": "d", "note": "SECRET-NOTE", "deps": [], "created": "2026-12-01"}
            for p, i, s, pr, t in CARDS]


FAKE_QUEUE = r'''#!/usr/bin/env python3
import json, os, sys
rows = json.load(open(os.environ["FAKE_ROWS"]))
a = sys.argv[1:]
open(os.environ["FAKE_ARGV"], "a").write(json.dumps(a) + "\n")
if a[0] == "list":
    for flag, key in (("--project", "project"), ("--status", "status")):
        if flag in a:
            rows = [r for r in rows if r[key] == a[a.index(flag) + 1]]
    print(json.dumps(rows)); sys.exit(0)
if a[0] == "show":
    hit = [r for r in rows if a[1] in (r["id"], r["qid"])]
    if len(hit) == 1:
        print(json.dumps(hit[0])); sys.exit(0)
    if hit:
        sys.stderr.write("queue: id '%s' matches %d cards; use a qualified id: %s\n" % (a[1], len(hit), ", ".join(r["qid"] for r in hit)))
    else:
        sys.stderr.write("queue: no card with id '%s'\n" % a[1])
    sys.exit(1)
sys.stderr.write("fake queue: MUTATION ATTEMPT\n"); sys.exit(99)
'''


class Server:
    def __init__(self):
        self.reply, self.requests, self.status = None, [], 200
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                outer.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                body = outer.reply if isinstance(outer.reply, bytes) else json.dumps(outer.reply).encode()
                self.send_response(outer.status); self.end_headers(); self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.http = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_port}"

    def calls(self, *calls, text=""):
        self.reply = {"choices": [{"message": {"content": text, "tool_calls": [
            {"type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for n, a in calls]}}]}


@pytest.fixture
def env(tmp_path):
    q = tmp_path / "queue"; q.write_text(FAKE_QUEUE); q.chmod(0o755)
    (tmp_path / "rows.json").write_text(json.dumps(rows()))
    s = Server()
    e = {"HOUSE_LOCAL_URL": s.url, "HOUSE_QUEUE_BIN": str(q), "HOUSE_LOCAL_LOG": str(tmp_path / "log.jsonl"),
         "FAKE_ROWS": str(tmp_path / "rows.json"), "FAKE_ARGV": str(tmp_path / "argv.jsonl")}
    old = {k: os.environ.get(k) for k in e}
    os.environ.update(e)

    class Ctx:
        server = s
        dir = tmp_path

        def run(self, capsys, *argv):
            code = house_local.main(list(argv))
            return code, json.loads(capsys.readouterr().out)

        def log(self):
            p = tmp_path / "log.jsonl"
            return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []

        def queue_argv(self):
            p = tmp_path / "argv.jsonl"
            return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []

    yield Ctx()
    s.http.shutdown()
    for k, v in old.items():
        os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def test_call_sends_bare_tools_temperature_zero(env, capsys):
    env.server.calls(("show_card", {"id": "T551"}))
    env.run(capsys, "call", "show me card T551")
    req = env.server.requests[0]
    assert req["temperature"] == 0 and req["max_tokens"] == 96
    assert [t["function"]["name"] for t in req["tools"]][:2] == ["open_room", "list_cards"]
    assert req["messages"] == [{"role": "user", "content": "show me card T551"}]


def test_show_card_compact(env, capsys):
    env.server.calls(("show_card", {"id": "T551"}))
    code, out = env.run(capsys, "call", "show me card T551")
    assert code == 0 and out["tool"] == "products__show_card"
    card = out["result"]
    assert set(card) == {"id", "project", "status", "priority", "title"}
    assert len(card["title"]) > 80 and card["title"] == next(r["title"] for r in rows() if r["qid"].endswith(":T551") or r["id"] == "T551")
    assert "SECRET-NOTE" not in json.dumps(out)


def test_list_title_cut_is_marked():
    long, short = house_local.compact({"title": "x" * 81}), house_local.compact({"title": "x" * 80})
    assert long["title"] == "x" * 79 + "\u2026" and short["title"] == "x" * 80


@pytest.mark.parametrize("room,house_id", [("product", "products"), ("money", "revenue")])
def test_room_mapping(env, capsys, room, house_id):
    env.server.calls(("open_room", {"room": room}))
    code, out = env.run(capsys, "call", f"open the {room} room")
    assert code == 0 and out["tool"] == "house__open_room"
    assert out["args"] == {"room": room} and out["ui_intent"] == {"action": "open_room", "room": house_id}


@pytest.mark.parametrize("name,args", [
    ("open_room", {"room": "art"}),
    ("open_room", {}),
    ("open_room", {"room": "money", "force": True}),
    ("list_cards", {"project": "nope"}),
    ("list_cards", {"status": "OPEN"}),
    ("delete_card", {"id": "T551"}),
    ("show_card", {"id": "551; rm -rf /"}),
    ("show_card", {"id": 551}),
    ("show_card", {"id": "--json"}),
    ("up_next", {"limit": 3}),
])
def test_schema_violations_exit_4_and_run_nothing(env, capsys, name, args):
    env.server.calls((name, args))
    code, out = env.run(capsys, "call", "something 551 about money art")
    assert code == 4 and out["error"] == "invalid_call" and "result" not in out
    assert env.queue_argv() == []
    assert env.log()[-1]["valid"] is False


def test_unknown_card_exit_4(env, capsys):
    env.server.calls(("show_card", {"id": "T9999"}))
    code, out = env.run(capsys, "call", "show T9999")
    assert code == 4 and "no card" in out["reason"]


def test_ambiguous_card_exit_4_names_projects(env, capsys):
    env.server.calls(("show_card", {"id": "T521"}))
    code, out = env.run(capsys, "call", "show me T521")
    assert code == 4 and "on-device-agent:T521" in out["reason"] and "ask the owner" in out["next"]


def test_invented_id_not_in_sub_request_is_rejected(env, capsys):
    env.server.calls(("show_card", {"id": "T471"}))
    code, out = env.run(capsys, "call", "show me the card")
    assert code == 4 and "not in the sub-request" in out["reason"]
    assert env.queue_argv() == []


@pytest.mark.parametrize("text", ["show card 471", "show t471", "show T-471"])
def test_id_forms_count_as_present(env, capsys, text):
    env.server.calls(("show_card", {"id": "T471"}))
    assert env.run(capsys, "call", text)[0] == 0


def test_shorter_number_is_not_the_id(env, capsys):
    env.server.calls(("show_card", {"id": "T47"}))
    assert env.run(capsys, "call", "show T471")[0] == 4


@pytest.mark.parametrize("args,text,line", [
    ({"sub": "approve", "id": "T550"}, "approve T550", "queue approve T550"),
    ({"sub": "status", "id": "T551", "value": "BLOCKED"}, "mark T551 as blocked", "queue status T551 BLOCKED"),
    ({"sub": "set", "id": "T553", "value": "priority=P2"}, "set T553 priority to P2", "queue set T553 --priority P2"),
])
def test_propose_returns_a_line_and_never_mutates(env, capsys, args, text, line):
    env.server.calls(("propose_queue_command", args))
    code, out = env.run(capsys, "call", text)
    assert code == 0 and out["propose"] == line
    assert {a[0] for a in env.queue_argv()} <= {"show", "list"}


@pytest.mark.parametrize("args,text", [
    ({"sub": "approve"}, "approve it"),
    ({"sub": "approve", "id": "T9999"}, "approve T9999"),
    ({"sub": "status", "id": "T551"}, "mark T551"),
    ({"sub": "status", "id": "T551", "value": "FINISHED"}, "mark T551 finished"),
    ({"sub": "status", "id": "T551", "value": "DONE"}, "mark T551 as blocked"),
    ({"sub": "set", "id": "T553", "value": "priority=P9"}, "set T553 priority to P9"),
    ({"sub": "set", "id": "T553", "value": "priority=P0"}, "set T553 priority to P2"),
    ({"sub": "set", "id": "T553", "value": "title=x"}, "set T553 title x"),
    ({"sub": "set", "id": "T553", "value": "priority=P2 --engine x"}, "set T553 priority to P2"),
    ({"sub": "drop", "id": "T553"}, "drop T553"),
    ({"sub": "add"}, "add a card"),
    ({"sub": "add", "value": "t", "id": "T550"}, "add t T550"),
])
def test_bad_proposals_exit_4(env, capsys, args, text):
    env.server.calls(("propose_queue_command", args))
    code, out = env.run(capsys, "call", text)
    assert code == 4 and "propose" not in out


def test_add_is_incomplete(env, capsys):
    env.server.calls(("propose_queue_command", {"sub": "add", "value": "scratch"}))
    code, out = env.run(capsys, "call", "add a card titled scratch")
    assert code == 0 and out["incomplete"] == ["project", "done_when"] and out["title"] == "scratch"
    assert "propose" not in out


def test_two_calls_are_rejected(env, capsys):
    env.server.calls(("show_card", {"id": "T551"}), ("show_card", {"id": "T553"}))
    code, out = env.run(capsys, "call", "show T551 and T553")
    assert code == 4 and "one action" in out["reason"] and env.queue_argv() == []


def test_no_tool_call_is_refused_exit_5(env, capsys):
    env.server.reply = {"choices": [{"message": {"content": "I can't help with weather."}}]}
    code, out = env.run(capsys, "call", "weather?")
    assert code == 5 and out["refused"] is True
    assert env.log()[-1]["tool"] is None


def test_tool_call_inside_text_is_parsed(env, capsys):
    env.server.reply = {"choices": [{"message": {"content": '<tool_call>\n{"name": "up_next", "arguments": {}}\n</tool_call>'}}]}
    assert env.run(capsys, "call", "next?")[1]["tool"] == "products__up_next"


def test_unparseable_tool_call_text_is_invalid_not_refused(env, capsys):
    env.server.reply = {"choices": [{"message": {"content": '<tool_call>\n{"name": "up_'}}]}
    assert env.run(capsys, "call", "next?")[0] == 4


def test_server_down_exit_3(env, capsys):
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    os.environ["HOUSE_LOCAL_URL"] = f"http://127.0.0.1:{port}"
    code, out = env.run(capsys, "call", "show T551")
    assert code == 3 and out["error"] == "sidecar_down"
    assert env.log()[-1]["exit"] == 3


@pytest.mark.parametrize("status,body", [(500, b"boom"), (200, b"not json"), (200, b'{"x":1}')])
def test_bad_server_answers_exit_3(env, capsys, status, body):
    env.server.status, env.server.reply = status, body
    assert env.run(capsys, "call", "show T551")[0] == 3


def test_up_next_sorted_by_priority(env, capsys):
    env.server.calls(("up_next", {}))
    code, out = env.run(capsys, "call", "what's next")
    assert [c["id"] for c in out["result"]["cards"]] == ["T101", "T100", "T102"]
    assert env.log()[-1]["facts"]["up_next"] == ["T101", "T100", "T102"]


def test_progress(env, capsys):
    env.server.calls(("project_progress", {"project": "revenue"}))
    code, out = env.run(capsys, "call", "progress of revenue")
    assert out["result"] == {"revenue": {"done": 1, "total": 4}}
    assert env.log()[-1]["facts"]["progress"] == out["result"]


def test_list_cards_filters_and_caps(env, capsys):
    env.server.calls(("list_cards", {"project": "creators_house", "status": "DRAFT"}))
    code, out = env.run(capsys, "call", "drafts of creators_house")
    assert [c["id"] for c in out["result"]["cards"]] == ["T551", "T550", "T553"]
    assert out["result"]["total"] == 3
    many = rows() * 10
    (env.dir / "rows.json").write_text(json.dumps(many))
    env.server.calls(("list_cards", {}))
    out = env.run(capsys, "call", "all cards")[1]
    assert len(out["result"]["cards"]) == 40 and out["result"]["total"] == len(many)


def test_empty_list_says_zero(env, capsys):
    env.server.calls(("list_cards", {"project": "vakund"}))
    assert env.run(capsys, "call", "vakund cards")[1]["result"] == {"total": 0, "cards": []}


def test_queue_failure_is_not_an_empty_list(env, capsys):
    os.environ["HOUSE_QUEUE_BIN"] = "/nonexistent/queue"
    env.server.calls(("list_cards", {}))
    code, out = env.run(capsys, "call", "all cards")
    assert code == 1 and out["error"] == "queue_failed" and "result" not in out


def test_show_purpose_umbrella(env, capsys):
    env.server.calls(("show_purpose", {"repo": "umbrella"}))
    out = env.run(capsys, "call", "what is the house for")[1]
    assert "independent creator" in out["result"]["text"]


def test_direct_same_validation(env, capsys):
    code, out = env.run(capsys, "direct", "show_card", '{"id":"T471"}')
    assert code == 0 and out["tool"] == "products__show_card" and env.server.requests == []
    assert env.log()[-1]["mode"] == "direct"
    assert env.run(capsys, "direct", "products__show_card", '{"id":"T9999"}')[0] == 4
    assert env.run(capsys, "direct", "open_room", '{"room":"art"}')[0] == 4
    assert env.run(capsys, "direct", "show_card", "not json")[0] == 4
    assert env.run(capsys, "direct", "show_card", "[1]")[0] == 4
    assert env.run(capsys, "direct", "house__show_card", '{"id":"T471"}')[0] == 4


def test_one_log_line_per_invocation(env, capsys):
    env.server.calls(("show_card", {"id": "T551"}))
    env.run(capsys, "call", "show T551")
    env.run(capsys, "direct", "up_next", "{}")
    env.server.calls(("open_room", {"room": "art"}))
    env.run(capsys, "call", "art room")
    log = env.log()
    assert len(log) == 3 and {l["ev"] for l in log} == {"local_call"}
    first = log[0]
    for k in ("ts", "mode", "sub_request", "raw", "tool", "args", "valid", "reason", "exit", "latency_ms",
              "result_digest", "result_head"):
        assert k in first
    assert first["raw"] == {"name": "show_card", "arguments": {"id": "T551"}}
    assert first["ts"].endswith("Z") and len(first["result_head"]) <= 200
    assert log[2]["args"] == {"room": "art"} and log[2]["exit"] == 4


@pytest.mark.parametrize("argv", [[], ["call"], ["call", " "], ["call", "a", "b"], ["direct", "up_next"], ["approve", "T1"]])
def test_usage_errors_exit_2(env, capsys, argv):
    assert house_local.main(argv) == 2
    assert env.queue_argv() == []


def test_snapshot_changes_with_the_queue(env, capsys):
    a = env.run(capsys, "snapshot")[1]
    b = env.run(capsys, "snapshot")[1]
    assert a["queue_hash"] == b["queue_hash"] and a["cards"] == len(CARDS)
    r = rows(); r[0]["status"] = "DONE"
    (env.dir / "rows.json").write_text(json.dumps(r))
    c = env.run(capsys, "snapshot")[1]
    assert c["queue_hash"] != a["queue_hash"]
    line = env.log()[-1]
    assert line["ev"] == "snapshot" and len(line["state"]) == len(CARDS)


def test_wrapper_runs(env):
    p = subprocess.run([str(SPIKE / "bin/house-local"), "direct", "up_next", "{}"], capture_output=True, text=True,
                       cwd="/", env={**os.environ})
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout)["tool"] == "products__up_next"
