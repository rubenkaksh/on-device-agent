#!/usr/bin/env python3
"""Validate teacher-written JSONL rows, dedupe against the golden set, split by
paraphrase group, compute Q&A answers from chart data, write model-ready files.

Run from spike/:
    python3 gen_validate.py --selftest     # built-in behaviour tests, no files
    python3 gen_validate.py                # reads data/, writes data/*.jsonl + split_report.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import sys
import unittest
from collections import Counter
from pathlib import Path

SPIKE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = SPIKE_DIR / "data"
NEAR_DUP_THRESHOLD = 0.8
REJECT_LIMIT = 0.05
TRAIN_FRACTION = 0.9
SPLIT_SEED = 42
TEST_PERTURB_BASE = 10_000
GOLDEN_FILE = "golden_raw.jsonl"

ACTION_KINDS = {"positive", "offtopic", "nearmiss", "missing_arg"}
SPEC_REQUIRED = {
    "stream_share": {"stream_id"},
    "stream_amount": {"stream_id"},
    "category_total": {"category"},
    "category_share": {"category"},
    "total": set(),
    "top_stream": set(),
    "bottom_stream": set(),
    "rank_of_stream": {"stream_id"},
    "compare": {"a", "b"},
    "count_streams": set(),
}
SPEC_OPTIONAL = {"count_streams": {"category"}}
# Outputs this script writes; they match the train_*.jsonl glob, so they must never be read back in.
OUTPUT_FILES = {
    "train_actions.jsonl", "val_actions.jsonl", "test_actions.jsonl",
    "train_qa.jsonl", "val_qa.jsonl", "test_qa.jsonl",
}


# ---------- helpers ----------

def money(minor: int) -> str:
    return f"${minor / 100:,.2f}"


def normalize(text: str) -> str:
    lowered = text.lower()
    stripped = re.sub(r"[^\w\s]|_", "", lowered)
    return " ".join(stripped.split())


def token_set(text: str) -> set[str]:
    return set(normalize(text).split())


def jaccard(a: set[str], b: set[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def stream_index(chart: dict) -> dict:
    return {s["id"]: s for s in chart["streams"]}


def category_index(chart: dict) -> dict:
    return {c["id"]: c for c in chart["categories"]}


# ---------- validation ----------

def check_common(row: dict) -> str | None:
    query = row.get("query")
    if not isinstance(query, str) or not query.strip():
        return "query must be a non-empty string"
    group = row.get("group")
    if not isinstance(group, str) or not group:
        return "group must be a non-empty string"
    return None


def validate_action_row(row: dict, tools: list) -> str | None:
    """Return None if the action row is valid, else the reason it is not."""
    common = check_common(row)
    if common:
        return common
    kind = row.get("kind")
    if kind not in ACTION_KINDS:
        return f"kind {kind!r} not in {sorted(ACTION_KINDS)}"
    answers = row.get("answers")
    if not isinstance(answers, list):
        return "answers must be a list"
    if kind != "positive":
        return None if answers == [] else "non-positive row must have answers == []"
    if len(answers) != 1:
        return f"positive row must have exactly 1 answer, has {len(answers)}"
    answer = answers[0]
    if not isinstance(answer, dict) or set(answer) != {"name", "arguments"}:
        return "answer must have exactly the keys name and arguments"
    tools_by_name = {t["name"]: t for t in tools}
    tool = tools_by_name.get(answer["name"])
    if tool is None:
        return f"unknown tool {answer['name']!r}"
    arguments = answer["arguments"]
    if not isinstance(arguments, dict):
        return "arguments must be an object"
    props = tool["parameters"].get("properties", {})
    required = set(tool["parameters"].get("required", []))
    if set(arguments) != required:
        return f"arguments keys {sorted(arguments)} != required keys {sorted(required)}"
    for key, value in arguments.items():
        prop = props.get(key)
        if prop is None:
            return f"unknown argument {key!r}"
        if "enum" in prop and value not in prop["enum"]:
            return f"{key}={value!r} not in enum {prop['enum']}"
        if prop.get("type") == "string" and not isinstance(value, str):
            return f"{key} must be a string"
    return None


def validate_qa_row(row: dict, chart: dict) -> str | None:
    """Return None if the Q&A row is valid, else the reason it is not."""
    common = check_common(row)
    if common:
        return common
    spec = row.get("answer_spec")
    if not isinstance(spec, dict) or not isinstance(spec.get("type"), str):
        return "answer_spec must be an object with a string type"
    spec_type = spec["type"]
    if spec_type not in SPEC_REQUIRED:
        return f"unknown answer_spec type {spec_type!r}"
    keys = set(spec) - {"type"}
    required = SPEC_REQUIRED[spec_type]
    optional = SPEC_OPTIONAL.get(spec_type, set())
    if not required <= keys or not keys <= required | optional:
        return (f"{spec_type} takes keys {sorted(required)} "
                f"(optional {sorted(optional)}), got {sorted(keys)}")
    streams = stream_index(chart)
    categories = category_index(chart)
    for key in keys:
        value = spec[key]
        if not isinstance(value, str):
            return f"{key} must be a string"
        if key in ("stream_id", "a", "b") and value not in streams:
            return f"unknown stream id {value!r}"
        if key == "category" and value not in categories:
            return f"unknown category id {value!r}"
    if spec_type == "compare" and spec["a"] == spec["b"]:
        return "compare needs two different streams"
    return None


def check_row(row, tools: list, chart: dict) -> tuple[str | None, str | None]:
    """Return (row_type, reason). row_type is 'action' or 'qa'; reason None means valid."""
    if not isinstance(row, dict):
        return None, "row is not a JSON object"
    if row.get("kind") == "qa":
        return "qa", validate_qa_row(row, chart)
    return "action", validate_action_row(row, tools)


# ---------- answers and perturbation ----------

def compute_answer(spec: dict, chart: dict) -> dict:
    streams = stream_index(chart)
    categories = category_index(chart)
    total = sum(s["gross_minor"] for s in chart["streams"])

    def category_total(cid: str) -> int:
        return sum(s["gross_minor"] for s in chart["streams"] if s["category_id"] == cid)

    def percent(part: int) -> float:
        return round(100 * part / total, 1) if total else 0.0

    kind = spec["type"]
    if kind == "stream_share":
        s = streams[spec["stream_id"]]
        p = percent(s["gross_minor"])
        return {"value": p, "unit": "percent", "text": f"{s['label']} is {p:.1f}% of your total revenue."}
    if kind == "category_share":
        c = categories[spec["category"]]
        p = percent(category_total(c["id"]))
        return {"value": p, "unit": "percent",
                "text": f"Your {c['label']} streams are {p:.1f}% of your total revenue."}
    if kind == "stream_amount":
        s = streams[spec["stream_id"]]
        return {"value": round(s["gross_minor"] / 100, 2), "unit": "money",
                "text": f"{s['label']} earned {money(s['gross_minor'])}."}
    if kind == "category_total":
        c = categories[spec["category"]]
        part = category_total(c["id"])
        return {"value": round(part / 100, 2), "unit": "money",
                "text": f"Your {c['label']} streams earned {money(part)}."}
    if kind == "total":
        return {"value": round(total / 100, 2), "unit": "money",
                "text": f"Your total revenue is {money(total)}."}
    if kind == "top_stream":
        s = sorted(chart["streams"], key=lambda x: (-x["gross_minor"], x["id"]))[0]
        return {"value": s["id"], "unit": "stream",
                "text": f"Your top stream is {s['label']} ({money(s['gross_minor'])})."}
    if kind == "bottom_stream":
        s = sorted(chart["streams"], key=lambda x: (x["gross_minor"], x["id"]))[0]
        return {"value": s["id"], "unit": "stream",
                "text": f"Your bottom stream is {s['label']} ({money(s['gross_minor'])})."}
    if kind == "rank_of_stream":
        ordered = sorted(chart["streams"], key=lambda x: (-x["gross_minor"], x["id"]))
        rank = [s["id"] for s in ordered].index(spec["stream_id"]) + 1
        s = streams[spec["stream_id"]]
        return {"value": rank, "unit": "count",
                "text": f"{s['label']} is #{rank} of {len(ordered)} streams."}
    if kind == "compare":
        a, b = streams[spec["a"]], streams[spec["b"]]
        if a["gross_minor"] > b["gross_minor"] or (a["gross_minor"] == b["gross_minor"] and a["id"] < b["id"]):
            winner, loser = a, b
        else:
            winner, loser = b, a
        diff = abs(a["gross_minor"] - b["gross_minor"])
        return {"value": [winner["id"], round(diff / 100, 2)], "unit": "compare",
                "text": f"{winner['label']} earned {money(diff)} more than {loser['label']}."}
    if kind == "count_streams":
        category = spec.get("category")
        if category:
            n = sum(1 for s in chart["streams"] if s["category_id"] == category)
            return {"value": n, "unit": "count",
                    "text": f"You have {n} {categories[category]['label']} streams."}
        n = len(chart["streams"])
        return {"value": n, "unit": "count", "text": f"You have {n} revenue streams."}
    raise ValueError(f"unknown answer_spec type {kind!r}")


def perturb(chart: dict, seed: int) -> dict:
    rng = random.Random(seed)
    out = copy.deepcopy(chart)
    for stream in out["streams"]:
        stream["gross_minor"] = max(1000, round(stream["gross_minor"] * rng.uniform(0.4, 1.6)))
    return out


# ---------- loading, dedupe, split ----------

def read_rows(path: Path):
    """Yield (line_no, raw_line, row_or_None, parse_error_or_None) for each non-blank line."""
    with path.open(encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            try:
                yield line_no, raw.rstrip("\n"), json.loads(raw), None
            except json.JSONDecodeError as exc:
                yield line_no, raw.rstrip("\n"), None, f"invalid json: {exc.msg}"


def load_file(path: Path, tools: list, chart: dict):
    """Return (valid_items, reject_records, non_blank_line_count)."""
    items, rejects, count = [], [], 0
    for line_no, raw, row, parse_error in read_rows(path):
        count += 1
        if parse_error:
            row_type, reason = None, parse_error
        else:
            row_type, reason = check_row(row, tools, chart)
        if reason:
            rejects.append({"source": path.name, "line": line_no, "reason": reason, "raw": raw})
        else:
            items.append({"type": row_type, "source": path.name, "line": line_no, "row": row})
    return items, rejects, count


def drop_exact_dups(items: list):
    """Keep the first of each (row type, normalized query). Returns (kept, dropped)."""
    seen, kept, dropped = set(), [], []
    for item in items:
        key = (item["type"], normalize(item["row"]["query"]))
        if key in seen:
            dropped.append(item)
            continue
        seen.add(key)
        kept.append(item)
    return kept, dropped


def drop_near_dups(train_items: list, golden_items: list, threshold: float = NEAR_DUP_THRESHOLD):
    """Drop training rows whose token-set Jaccard with a golden row of the same type is >= threshold.
    Golden rows are never dropped. Returns (kept_train_items, dropped_records)."""
    golden_tokens = [(g, token_set(g["row"]["query"])) for g in golden_items]
    kept, dropped = [], []
    for item in train_items:
        tokens = token_set(item["row"]["query"])
        match = None
        for g, gt in golden_tokens:
            if g["type"] != item["type"]:
                continue
            score = jaccard(tokens, gt)
            if score >= threshold:
                match = (g, score)
                break
        if match is None:
            kept.append(item)
            continue
        g, score = match
        dropped.append({
            "type": item["type"], "source": item["source"], "line": item["line"],
            "query": item["row"]["query"], "group": item["row"]["group"],
            "golden_query": g["row"]["query"], "golden_group": g["row"]["group"],
            "jaccard": round(score, 3),
        })
    return kept, dropped


def split_by_group(items: list):
    """Deterministic 90/10 split by group id. A group never lands in both halves."""
    groups = sorted({item["row"]["group"] for item in items})
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(groups)
    n_train = int(round(TRAIN_FRACTION * len(groups)))
    train_groups = set(groups[:n_train])
    train = [i for i in items if i["row"]["group"] in train_groups]
    val = [i for i in items if i["row"]["group"] not in train_groups]
    return train, val


# ---------- output builders ----------

def action_out(split: str, index: int, item: dict, tools: list) -> dict:
    row = item["row"]
    return {
        "id": f"{split}-{index:04d}", "query": row["query"], "tools": tools,
        "answers": row["answers"], "group": row["group"], "kind": row["kind"],
        "tags": row.get("tags", []),
    }


def qa_out(split: str, index: int, item: dict, chart: dict) -> dict:
    row = item["row"]
    spec = row["answer_spec"]
    return {
        "id": f"{split}-{index:04d}", "query": row["query"], "chart": chart,
        "expected": compute_answer(spec, chart), "group": row["group"], "answer_spec": spec,
    }


def stable_seed(item: dict) -> int:
    row = item["row"]
    return int(hashlib.md5(f"{row['group']}|{row['query']}".encode("utf-8")).hexdigest()[:8], 16)


def train_qa_rows(split: str, items: list, chart: dict) -> list:
    pairs = []
    for item in items:
        pairs.append((item, chart))
        pairs.append((item, perturb(chart, stable_seed(item))))
    return [qa_out(split, n, item, c) for n, (item, c) in enumerate(pairs)]


def test_qa_rows(items: list, chart: dict) -> list:
    pairs = [(item, chart if n % 2 == 0 else perturb(chart, TEST_PERTURB_BASE + n))
             for n, item in enumerate(items)]
    return [qa_out("test", n, item, c) for n, (item, c) in enumerate(pairs)]


def write_jsonl(path: Path, rows: list) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


# ---------- pipeline ----------

def build(data_dir: Path) -> int:
    tools = json.loads((data_dir / "tools.json").read_text(encoding="utf-8"))
    chart = json.loads((data_dir / "chart_fixture.json").read_text(encoding="utf-8"))

    train_paths = sorted(p for p in data_dir.glob("train_*.jsonl") if p.name not in OUTPUT_FILES)
    rejects: list = []
    train_items: list = []
    total_input = 0

    print("Load and validate:")
    for path in train_paths:
        items, rej, count = load_file(path, tools, chart)
        print(f"  {path.name}: {count} rows, {len(items)} valid, {len(rej)} rejected")
        train_items += items
        rejects += rej
        total_input += count

    golden_path = data_dir / GOLDEN_FILE
    golden_items, golden_rej, golden_count = load_file(golden_path, tools, chart)
    print(f"  {GOLDEN_FILE}: {golden_count} rows, {len(golden_items)} valid, {len(golden_rej)} rejected")
    rejects += golden_rej
    total_input += golden_count

    train_items, exact_dropped = drop_exact_dups(train_items)
    train_items, near_dropped = drop_near_dups(train_items, golden_items)
    print(f"Exact duplicates dropped: {len(exact_dropped)}; near duplicates of golden dropped: {len(near_dropped)}")

    train_actions = [i for i in train_items if i["type"] == "action"]
    train_qa = [i for i in train_items if i["type"] == "qa"]
    golden_actions = [i for i in golden_items if i["type"] == "action"]
    golden_qa = [i for i in golden_items if i["type"] == "qa"]

    tr_a, va_a = split_by_group(train_actions)
    tr_q, va_q = split_by_group(train_qa)

    outputs: dict[str, list] = {
        "train_actions.jsonl": [action_out("train", n, i, tools) for n, i in enumerate(tr_a)],
        "val_actions.jsonl": [action_out("val", n, i, tools) for n, i in enumerate(va_a)],
        "test_actions.jsonl": [action_out("test", n, i, tools) for n, i in enumerate(golden_actions)],
        "train_qa.jsonl": train_qa_rows("train", tr_q, chart),
        "val_qa.jsonl": train_qa_rows("val", va_q, chart),
        "test_qa.jsonl": test_qa_rows(golden_qa, chart),
    }

    data_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in outputs.items():
        write_jsonl(data_dir / name, rows)
    write_jsonl(data_dir / "rejects.jsonl", rejects)
    write_jsonl(data_dir / "near_dups.jsonl", near_dropped)

    by_kind: Counter = Counter()
    by_tool: Counter = Counter()
    by_spec: Counter = Counter()
    for rows in outputs.values():
        for r in rows:
            if "answer_spec" in r:
                by_kind["qa"] += 1
                by_spec[r["answer_spec"]["type"]] += 1
            else:
                by_kind[r["kind"]] += 1
                if r["kind"] == "positive":
                    by_tool[r["answers"][0]["name"]] += 1

    report = {
        "counts": {name: len(rows) for name, rows in outputs.items()},
        "by_kind": dict(by_kind),
        "by_tool": dict(by_tool),
        "by_answer_spec_type": dict(by_spec),
        "rejects": len(rejects),
        "near_dup_dropped": len(near_dropped),
        "exact_dup_dropped": len(exact_dropped),
        "input_rows": total_input,
    }
    (data_dir / "split_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("Outputs:")
    for name, rows in outputs.items():
        print(f"  {name}: {len(rows)}")
    print(f"  rejects.jsonl: {len(rejects)}  near_dups.jsonl: {len(near_dropped)}  split_report.json written")

    problems = []
    if len(rejects) > REJECT_LIMIT * total_input:
        problems.append(f"rejects {len(rejects)} > 5% of {total_input} input rows")
    golden_bad = [r for r in rejects if r["source"] == GOLDEN_FILE]
    if golden_bad:
        first = golden_bad[0]
        problems.append(f"{len(golden_bad)} golden row(s) invalid; first: line {first['line']}: {first['reason']}")
    if problems:
        for p in problems:
            print(f"FAIL: {p}")
        return 1
    print("OK")
    return 0


# ---------- selftest ----------

TINY_TOOLS = [{
    "name": "open_stream",
    "parameters": {
        "type": "object",
        "properties": {"stream_id": {"type": "string", "enum": ["s1", "s2", "s3"]}},
        "required": ["stream_id"],
    },
}]


def tiny_chart() -> dict:
    return {
        "currency": "USD",
        "categories": [{"id": "c1", "label": "Alpha"}, {"id": "c2", "label": "Beta"}],
        "streams": [
            {"id": "s1", "label": "Stream One", "category_id": "c1", "gross_minor": 3000},
            {"id": "s2", "label": "Stream Two", "category_id": "c1", "gross_minor": 1000},
            {"id": "s3", "label": "Stream Three", "category_id": "c2", "gross_minor": 3000},
        ],
    }


def _action_item(query: str, group: str, row_type: str = "action") -> dict:
    return {"type": row_type, "source": "t", "line": 1,
            "row": {"query": query, "answers": [], "group": group, "kind": "offtopic"}}


class SelfTest(unittest.TestCase):
    def test_invalid_enum_value_rejected(self):
        row = {"query": "open two", "group": "g", "kind": "positive",
               "answers": [{"name": "open_stream", "arguments": {"stream_id": "zz"}}]}
        self.assertIsNotNone(validate_action_row(row, TINY_TOOLS))

    def test_valid_enum_value_accepted(self):
        row = {"query": "open two", "group": "g", "kind": "positive",
               "answers": [{"name": "open_stream", "arguments": {"stream_id": "s2"}}]}
        self.assertIsNone(validate_action_row(row, TINY_TOOLS))

    def test_positive_with_two_answers_rejected(self):
        one = {"name": "open_stream", "arguments": {"stream_id": "s1"}}
        row = {"query": "open two", "group": "g", "kind": "positive", "answers": [one, one]}
        self.assertIsNotNone(validate_action_row(row, TINY_TOOLS))

    def test_negative_with_answer_rejected(self):
        row = {"query": "write a chorus", "group": "g", "kind": "offtopic",
               "answers": [{"name": "open_stream", "arguments": {"stream_id": "s1"}}]}
        self.assertIsNotNone(validate_action_row(row, TINY_TOOLS))

    def test_stream_share_rounded_percent(self):
        out = compute_answer({"type": "stream_share", "stream_id": "s2"}, tiny_chart())
        self.assertEqual(out["value"], 14.3)
        self.assertEqual(out["text"], "Stream Two is 14.3% of your total revenue.")

    def test_compare_returns_winner_and_diff(self):
        for a, b in (("s1", "s2"), ("s2", "s1")):
            out = compute_answer({"type": "compare", "a": a, "b": b}, tiny_chart())
            self.assertEqual(out["value"], ["s1", 20.0])

    def test_rank_ties_broken_by_id(self):
        s1 = compute_answer({"type": "rank_of_stream", "stream_id": "s1"}, tiny_chart())
        s3 = compute_answer({"type": "rank_of_stream", "stream_id": "s3"}, tiny_chart())
        self.assertEqual(s1["value"], 1)
        self.assertEqual(s3["value"], 2)

    def test_perturb_deterministic_per_seed(self):
        chart = tiny_chart()
        self.assertEqual(perturb(chart, 7), perturb(chart, 7))
        self.assertNotEqual(perturb(chart, 7), perturb(chart, 8))

    def test_near_dup_drops_training_row_not_golden(self):
        golden = _action_item("open the stream one now please ok", "gold-1", "action")
        similar = _action_item("open the stream one now please", "h1-1")
        different = _action_item("write me a chorus", "h1-2")
        kept, dropped = drop_near_dups([similar, different], [golden])
        self.assertEqual([i["row"]["query"] for i in kept], ["write me a chorus"])
        self.assertEqual(len(dropped), 1)
        self.assertEqual(dropped[0]["golden_query"], golden["row"]["query"])

    def test_exact_dup_keeps_first(self):
        first = _action_item("Open  the stream!", "h1-1")
        second = _action_item("open the stream", "h1-2")
        kept, dropped = drop_exact_dups([first, second])
        self.assertEqual(kept, [first])
        self.assertEqual(dropped, [second])

    def test_group_split_never_shares_a_group(self):
        items = [_action_item(f"query {i}", f"g{i % 13}") for i in range(60)]
        train, val = split_by_group(items)
        train_groups = {i["row"]["group"] for i in train}
        val_groups = {i["row"]["group"] for i in val}
        self.assertFalse(train_groups & val_groups)
        self.assertEqual(len(train) + len(val), len(items))
        self.assertTrue(val)


def selftest() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SelfTest)
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=1).run(suite)
    if result.wasSuccessful():
        print("OK")
        return 0
    print("FAILED")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", help="run built-in behaviour tests and exit")
    parser.add_argument("--data-dir", default=None,
                        help="data directory (default: spike/data; relative paths resolve against spike/)")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    # SPIKE_DIR / absolute_path yields the absolute path, so this handles both forms.
    data_dir = DEFAULT_DATA_DIR if args.data_dir is None else SPIKE_DIR / args.data_dir
    return build(data_dir)


if __name__ == "__main__":
    sys.exit(main())
