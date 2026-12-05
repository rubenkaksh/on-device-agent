#!/usr/bin/env python3
"""score.py - score model predictions against golden test sets.

Standard library only, Python 3.10+.

Subcommands:
  actions    tool-call metrics vs gold action JSONL
  qa         Q&A accuracy vs gold Q&A JSONL
  mcnemar    paired exact-call / rejection comparison of two prediction files
  --selftest built-in behaviour tests (exit 0 iff all pass)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unittest
from typing import Any

Z_95 = 1.96

NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
INT_RE = re.compile(r"-?\d+")


# ----------------------------------------------------------------- utilities

def load_jsonl(path: str) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def index_by_id(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for row in rows:
        out[str(row.get("id"))] = row  # last occurrence wins
    return out


def pred_entry(pred_map: dict[str, dict], rid: str) -> dict:
    """Prediction for a gold id; missing id behaves exactly like a null prediction."""
    row = pred_map.get(rid)
    if row is None:
        return {"id": rid, "calls": None, "text": None, "latency_ms": None}
    return row


def wilson_ci(k: int, n: int, z: float = Z_95) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def metric(k: int, n: int) -> dict:
    return {
        "k": k,
        "n": n,
        "prop": (k / n) if n else 0.0,
        "ci": wilson_ci(k, n),
        "n_zero": n == 0,
    }


def nearest_rank(sorted_vals: list[float], p: float) -> float | None:
    if not sorted_vals:
        return None
    idx = math.ceil(p * len(sorted_vals)) - 1
    idx = min(max(idx, 0), len(sorted_vals) - 1)
    return sorted_vals[idx]


def norm_args(args: Any) -> Any:
    """String argument values are compared case-sensitively after strip()."""
    if isinstance(args, dict):
        return {
            k: (v.strip() if isinstance(v, str) else v) for k, v in args.items()
        }
    return args


def write_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


# --------------------------------------------------------- action predicates

def exact_correct(gold_row: dict, calls: Any) -> bool:
    answers = gold_row.get("answers") or []
    if len(answers) != 1:
        return False
    if not isinstance(calls, list) or len(calls) != 1:
        return False
    got = calls[0]
    if not isinstance(got, dict):
        return False
    if got.get("name") != answers[0].get("name"):
        return False
    return norm_args(got.get("arguments")) == norm_args(answers[0].get("arguments"))


def tool_name_correct(gold_row: dict, calls: Any) -> bool:
    answers = gold_row.get("answers") or []
    if not answers:
        return False
    if not isinstance(calls, list) or len(calls) != 1:
        return False
    got = calls[0]
    return isinstance(got, dict) and got.get("name") == answers[0].get("name")


def args_correct(gold_row: dict, calls: Any) -> bool:
    answers = gold_row.get("answers") or []
    if not answers:
        return False
    if not isinstance(calls, list) or len(calls) != 1:
        return False
    got = calls[0]
    if not isinstance(got, dict) or got.get("name") != answers[0].get("name"):
        return False
    return norm_args(got.get("arguments")) == norm_args(answers[0].get("arguments"))


def is_rejection(calls: Any) -> bool:
    """Correct rejection: an explicit empty list (null is wrong)."""
    return isinstance(calls, list) and calls == []


# ------------------------------------------------------------ actions scoring

def score_actions(gold_rows: list[dict], pred_rows: list[dict],
                  name: str | None = None) -> dict:
    pmap = index_by_id(pred_rows)
    positives = [g for g in gold_rows if g.get("kind") == "positive"]
    non_pos = [g for g in gold_rows if g.get("kind") != "positive"]

    exact_k = tool_k = arg_k = arg_n = 0
    rej_k = false_rej_k = parse_k = 0
    latencies: list[float] = []
    by_tag_k: dict[str, int] = {}
    by_tag_n: dict[str, int] = {}
    by_kind_k: dict[str, int] = {}
    by_kind_n: dict[str, int] = {}

    for g in gold_rows:
        p = pred_entry(pmap, str(g.get("id")))
        if p.get("calls") is None:
            parse_k += 1
        lat = p.get("latency_ms")
        if isinstance(lat, (int, float)) and not isinstance(lat, bool):
            latencies.append(float(lat))

    for g in positives:
        calls = pred_entry(pmap, str(g.get("id"))).get("calls")
        ex = exact_correct(g, calls)
        tn = tool_name_correct(g, calls)
        exact_k += 1 if ex else 0
        tool_k += 1 if tn else 0
        if tn:
            arg_n += 1
            arg_k += 1 if args_correct(g, calls) else 0
        if is_rejection(calls):
            false_rej_k += 1
        for tag in (g.get("tags") or []):
            by_tag_n[tag] = by_tag_n.get(tag, 0) + 1
            by_tag_k[tag] = by_tag_k.get(tag, 0) + (1 if ex else 0)

    for g in non_pos:
        calls = pred_entry(pmap, str(g.get("id"))).get("calls")
        ok = is_rejection(calls)
        rej_k += 1 if ok else 0
        kind = g.get("kind") or "unknown"
        by_kind_n[kind] = by_kind_n.get(kind, 0) + 1
        by_kind_k[kind] = by_kind_k.get(kind, 0) + (1 if ok else 0)

    latencies.sort()
    return {
        "name": name,
        "mode": "actions",
        "metrics": {
            "exact_call_acc": metric(exact_k, len(positives)),
            "tool_name_acc": metric(tool_k, len(positives)),
            "arg_exact_given_name": metric(arg_k, arg_n),
            "offtopic_rejection": metric(rej_k, len(non_pos)),
            "false_rejection": metric(false_rej_k, len(positives)),
            "parse_failure": metric(parse_k, len(gold_rows)),
        },
        "by_kind": {k: metric(by_kind_k[k], by_kind_n[k]) for k in sorted(by_kind_n)},
        "by_tag": {k: metric(by_tag_k[k], by_tag_n[k]) for k in sorted(by_tag_n)},
        "latency_ms": {
            "n": len(latencies),
            "median": nearest_rank(latencies, 0.5),
            "p95": nearest_rank(latencies, 0.95),
        },
    }


# ---------------------------------------------------------------- qa scoring

def _first_number(text: str, regex: re.Pattern = NUM_RE) -> float | None:
    m = regex.search(text)
    return float(m.group()) if m else None


def _all_numbers(text: str) -> list[float]:
    cleaned = text.replace("$", "").replace(",", "")
    return [float(m) for m in NUM_RE.findall(cleaned)]


def _stream_has(text_lower: str, token: Any) -> bool:
    if token is None:
        return False
    s = str(token).lower()
    if not s:
        return False
    return s in text_lower or s.replace("_", " ") in text_lower


def qa_correct(gold_row: dict, text: Any) -> bool:
    if not isinstance(text, str):
        return False
    expected = gold_row.get("expected") or {}
    unit = expected.get("unit")
    value = expected.get("value")
    tl = text.lower()

    if unit == "percent":
        x = _first_number(text)
        if x is None or value is None:
            return False
        return abs(x - float(value)) <= 1.0

    if unit == "money":
        x = _first_number(text.replace("$", "").replace(",", ""))
        if x is None or value is None:
            return False
        return abs(x - float(value)) <= 0.005 * abs(float(value))

    if unit == "stream":
        streams = ((gold_row.get("chart") or {}).get("streams")) or []
        exp_id = str(value) if value is not None else ""
        exp = next((s for s in streams if str(s.get("id")) == exp_id), None)
        if exp is None:
            return False
        found = _stream_has(tl, exp.get("id")) or _stream_has(tl, exp.get("label"))
        for other in streams:
            if other is exp:
                continue
            if _stream_has(tl, other.get("label")):
                return False
        return found

    if unit == "count":
        x = _first_number(text, INT_RE)
        if x is None or value is None:
            return False
        return int(x) == int(value)

    if unit == "compare":
        if not isinstance(value, list) or len(value) != 2:
            return False
        winner_id, diff = value[0], float(value[1])
        streams = ((gold_row.get("chart") or {}).get("streams")) or []
        winner = next(
            (s for s in streams if str(s.get("id")) == str(winner_id)), None)
        win_ok = _stream_has(tl, winner_id)
        if winner is not None:
            win_ok = win_ok or _stream_has(tl, winner.get("label"))
        if not win_ok:
            return False
        return any(abs(x - diff) <= 0.005 * abs(diff) for x in _all_numbers(text))

    return False


def score_qa(gold_rows: list[dict], pred_rows: list[dict],
             name: str | None = None) -> dict:
    pmap = index_by_id(pred_rows)
    correct_k = 0
    unit_k: dict[str, int] = {}
    unit_n: dict[str, int] = {}
    for g in gold_rows:
        p = pred_entry(pmap, str(g.get("id")))
        ok = qa_correct(g, p.get("text"))
        correct_k += 1 if ok else 0
        unit = (g.get("expected") or {}).get("unit") or "unknown"
        unit_n[unit] = unit_n.get(unit, 0) + 1
        unit_k[unit] = unit_k.get(unit, 0) + (1 if ok else 0)
    return {
        "name": name,
        "mode": "qa",
        "metrics": {"qa_acc": metric(correct_k, len(gold_rows))},
        "by_unit": {k: metric(unit_k[k], unit_n[k]) for k in sorted(unit_n)},
    }


# ------------------------------------------------------------------ mcnemar

def mcnemar_p(b01: int, b10: int) -> float:
    """Exact two-sided binomial McNemar p-value (math.comb)."""
    n = b01 + b10
    if n == 0:
        return 1.0
    m = min(b01, b10)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def score_mcnemar(gold_rows: list[dict], pred_a: list[dict],
                  pred_b: list[dict]) -> dict:
    ma, mb = index_by_id(pred_a), index_by_id(pred_b)
    positives = [g for g in gold_rows if g.get("kind") == "positive"]
    non_pos = [g for g in gold_rows if g.get("kind") != "positive"]

    def paired(rows: list[dict], correct_fn) -> tuple[int, int]:
        b01 = b10 = 0  # b01 = A right & B wrong (per spec)
        for g in rows:
            rid = str(g.get("id"))
            ca = correct_fn(g, pred_entry(ma, rid).get("calls"))
            cb = correct_fn(g, pred_entry(mb, rid).get("calls"))
            if ca and not cb:
                b01 += 1
            elif cb and not ca:
                b10 += 1
        return b01, b10

    e01, e10 = paired(positives, exact_correct)
    r01, r10 = paired(non_pos, lambda g, calls: is_rejection(calls))
    return {
        "exact_call": {
            "scope": "positives",
            "b01": e01, "b10": e10,
            "discordant": e01 + e10,
            "p": mcnemar_p(e01, e10),
        },
        "rejection": {
            "scope": "non-positives",
            "b01": r01, "b10": r10,
            "discordant": r01 + r10,
            "p": mcnemar_p(r01, r10),
        },
    }


# ------------------------------------------------------------------ printing

def print_metric_line(label: str, m: dict) -> None:
    if m["n_zero"]:
        print(f"  {label:<24}     n=0")
    else:
        lo, hi = m["ci"]
        print(f"  {label:<24} {m['k']:>4}/{m['n']:<4} {m['prop']:.3f}  "
              f"[{lo:.3f}, {hi:.3f}]")


def print_actions(result: dict) -> None:
    header = "actions" + (f": {result['name']}" if result.get("name") else "")
    print(f"== {header} ==")
    print(f"  {'metric':<24} {'k/n':>9}  {'prop':>5}  95% CI")
    for key, m in result["metrics"].items():
        print_metric_line(key, m)
    print("  by_kind (rejection):")
    for key, m in result["by_kind"].items():
        print_metric_line(key, m)
    print("  by_tag (exact_call_acc):")
    for key, m in result["by_tag"].items():
        print_metric_line(key, m)
    lat = result["latency_ms"]
    if lat["n"]:
        print(f"  latency_ms: n={lat['n']} median={lat['median']:.1f} "
              f"p95={lat['p95']:.1f} (nearest-rank)")
    else:
        print("  latency_ms: n=0")


def print_qa(result: dict) -> None:
    header = "qa" + (f": {result['name']}" if result.get("name") else "")
    print(f"== {header} ==")
    print(f"  {'metric':<24} {'k/n':>9}  {'prop':>5}  95% CI")
    for key, m in result["metrics"].items():
        print_metric_line(key, m)
    print("  by_unit:")
    for key, m in result["by_unit"].items():
        print_metric_line(key, m)


def print_mcnemar(result: dict) -> None:
    print("== mcnemar ==")
    for key in ("exact_call", "rejection"):
        r = result[key]
        print(f"  {key} ({r['scope']}): b01={r['b01']} b10={r['b10']} "
              f"discordant={r['discordant']} p={r['p']:.6g}")


# ----------------------------------------------------------------- selftest

def _g_action(rid: str, kind: str, answers: list, tags: list | None = None) -> dict:
    return {"id": rid, "query": "q", "answers": answers,
            "kind": kind, "tags": tags or []}


GOLD_POS = _g_action(
    "p1", "positive", [{"name": "search", "arguments": {"q": "hi"}}], ["t1"])
GOLD_POS2 = _g_action(
    "p2", "positive", [{"name": "send", "arguments": {"to": "a", "body": "b"}}],
    ["t1", "t2"])
GOLD_OFF = _g_action("o1", "offtopic", [], [])


class ActionBehaviourTests(unittest.TestCase):
    def test_exact_match_counts(self):
        gold = [_g_action("p1", "positive",
                          [{"name": "search", "arguments": {"q": " hi "}}])]
        pred = [{"id": "p1",
                 "calls": [{"name": "search", "arguments": {"q": "hi"}}]}]
        m = score_actions(gold, pred)["metrics"]
        self.assertEqual(m["exact_call_acc"]["k"], 1)
        self.assertEqual(m["exact_call_acc"]["n"], 1)
        self.assertEqual(m["exact_call_acc"]["prop"], 1.0)

    def test_wrong_arg_fails_exact_passes_tool_name(self):
        gold = [GOLD_POS2]
        pred = [{"id": "p2",
                 "calls": [{"name": "send", "arguments": {"to": "WRONG"}}]}]
        m = score_actions(gold, pred)["metrics"]
        self.assertEqual(m["exact_call_acc"]["k"], 0)
        self.assertEqual(m["tool_name_acc"]["k"], 1)
        self.assertEqual(m["arg_exact_given_name"]["n"], 1)
        self.assertEqual(m["arg_exact_given_name"]["k"], 0)

    def test_null_prediction_is_parse_failure_and_wrong(self):
        gold = [GOLD_POS]
        pred = [{"id": "p1", "calls": None}]
        m = score_actions(gold, pred)["metrics"]
        self.assertEqual(m["parse_failure"]["k"], 1)
        self.assertEqual(m["parse_failure"]["n"], 1)
        self.assertEqual(m["exact_call_acc"]["k"], 0)
        self.assertEqual(m["tool_name_acc"]["k"], 0)

    def test_missing_id_counts_as_null(self):
        gold = [GOLD_POS, GOLD_POS2]
        pred = [{"id": "p1",
                 "calls": [{"name": "search", "arguments": {"q": "hi"}}]}]
        m = score_actions(gold, pred)["metrics"]
        self.assertEqual(m["parse_failure"]["k"], 1)
        self.assertEqual(m["parse_failure"]["n"], 2)
        self.assertEqual(m["exact_call_acc"]["k"], 1)
        self.assertEqual(m["exact_call_acc"]["n"], 2)

    def test_empty_on_positive_is_false_rejection(self):
        gold = [GOLD_POS]
        pred = [{"id": "p1", "calls": []}]
        m = score_actions(gold, pred)["metrics"]
        self.assertEqual(m["false_rejection"]["k"], 1)
        self.assertEqual(m["exact_call_acc"]["k"], 0)

    def test_empty_on_offtopic_is_rejection(self):
        gold = [GOLD_OFF]
        pred = [{"id": "o1", "calls": []}]
        m = score_actions(gold, pred)["metrics"]
        self.assertEqual(m["offtopic_rejection"]["k"], 1)
        self.assertEqual(m["offtopic_rejection"]["n"], 1)

    def test_null_on_offtopic_is_wrong_rejection(self):
        gold = [GOLD_OFF]
        pred = [{"id": "o1", "calls": None}]
        m = score_actions(gold, pred)["metrics"]
        self.assertEqual(m["offtopic_rejection"]["k"], 0)
        self.assertEqual(m["parse_failure"]["k"], 1)


class StatTests(unittest.TestCase):
    def test_wilson_ci_k8_n10(self):
        lo, hi = wilson_ci(8, 10)
        self.assertAlmostEqual(lo, 0.490, delta=0.002)
        self.assertAlmostEqual(hi, 0.943, delta=0.002)

    def test_wilson_ci_n0(self):
        self.assertEqual(wilson_ci(0, 0), [0.0, 0.0])
        self.assertTrue(metric(0, 0)["n_zero"])

    def test_mcnemar_p_b01_0_b10_6(self):
        self.assertAlmostEqual(mcnemar_p(0, 6), 0.03125, places=9)

    def test_mcnemar_p_zero_discordant(self):
        self.assertEqual(mcnemar_p(0, 0), 1.0)


class QaBehaviourTests(unittest.TestCase):
    def test_percent_parsing(self):
        row = {"id": "q1", "query": "?",
               "expected": {"value": 17.0, "unit": "percent", "text": ""}}
        self.assertTrue(qa_correct(row, "It is 17.4%."))
        self.assertTrue(qa_correct(row, "17.0 %"))
        self.assertTrue(qa_correct(row, "about 17 percent"))
        self.assertFalse(qa_correct(row, "It is 15.0%."))

    def test_money_parsing(self):
        row = {"id": "q2", "query": "?",
               "expected": {"value": 1200.0, "unit": "money", "text": ""}}
        self.assertTrue(qa_correct(row, "Total: $1,200.50"))
        self.assertFalse(qa_correct(row, "Total: $900.00"))

    def test_stream_naming_two_labels_fails(self):
        row = {
            "id": "q3", "query": "?",
            "expected": {"value": "alpha", "unit": "stream", "text": ""},
            "chart": {"streams": [
                {"id": "alpha", "label": "Alpha One"},
                {"id": "beta", "label": "Beta Two"},
            ]},
        }
        self.assertTrue(qa_correct(row, "Alpha One"))
        self.assertTrue(qa_correct(row, "alpha_one grew most"))
        self.assertFalse(qa_correct(row, "Alpha One vs Beta Two"))

    def test_count_and_compare(self):
        count_row = {"id": "q4", "query": "?",
                     "expected": {"value": 3, "unit": "count", "text": ""}}
        self.assertTrue(qa_correct(count_row, "#3"))
        self.assertTrue(qa_correct(count_row, "it was 3rd"))
        self.assertFalse(qa_correct(count_row, "it was 4"))
        cmp_row = {
            "id": "q5", "query": "?",
            "expected": {"value": ["alpha", 2.5], "unit": "compare", "text": ""},
            "chart": {"streams": [
                {"id": "alpha", "label": "Alpha One"},
                {"id": "beta", "label": "Beta Two"},
            ]},
        }
        self.assertTrue(qa_correct(cmp_row, "Alpha One by $2.50"))
        self.assertFalse(qa_correct(cmp_row, "Beta Two by $2.50"))

    def test_null_text_is_wrong(self):
        row = {"id": "q6", "query": "?",
               "expected": {"value": 17.0, "unit": "percent", "text": ""}}
        self.assertFalse(qa_correct(row, None))


def run_selftest() -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=1, stream=sys.stdout)
    result = runner.run(suite)
    if result.wasSuccessful():
        print("OK")
        return 0
    return 1


# ---------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="score.py",
        description="Score model predictions against golden test sets.")
    p.add_argument("--selftest", action="store_true",
                   help="run built-in behaviour tests and exit")
    sub = p.add_subparsers(dest="cmd", required=False)

    pa = sub.add_parser("actions", help="score tool-call predictions")
    pa.add_argument("--gold", required=True)
    pa.add_argument("--pred", required=True)
    pa.add_argument("--out", required=True)
    pa.add_argument("--name", default=None)

    pq = sub.add_parser("qa", help="score Q&A predictions")
    pq.add_argument("--gold", required=True)
    pq.add_argument("--pred", required=True)
    pq.add_argument("--out", required=True)
    pq.add_argument("--name", default=None)

    pm = sub.add_parser("mcnemar", help="paired comparison of two prediction files")
    pm.add_argument("--gold", required=True)
    pm.add_argument("--a", required=True)
    pm.add_argument("--b", required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.selftest:
        return run_selftest()

    if args.cmd == "actions":
        result = score_actions(load_jsonl(args.gold), load_jsonl(args.pred),
                               name=args.name)
        print_actions(result)
        write_json(args.out, result)
        return 0

    if args.cmd == "qa":
        result = score_qa(load_jsonl(args.gold), load_jsonl(args.pred),
                          name=args.name)
        print_qa(result)
        write_json(args.out, result)
        return 0

    if args.cmd == "mcnemar":
        result = score_mcnemar(load_jsonl(args.gold), load_jsonl(args.a),
                               load_jsonl(args.b))
        print_mcnemar(result)
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
