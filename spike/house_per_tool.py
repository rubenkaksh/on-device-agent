"""Per-tool breakdown of a scored House run (read-only; reuses score.py predicates, no rescoring of the model)."""
import sys, collections
import score as S

def run(name):
    gold = S.load_jsonl(f"data/house/{name}.jsonl")
    pm = S.index_by_id(S.load_jsonl(f"results/raw/house_v3_{name}.jsonl"))
    pos = collections.defaultdict(lambda: [0, 0, 0, 0])  # n, exact, name, refused
    miss = collections.defaultdict(lambda: [0, 0])        # target_tool: n, rejected
    wrongcall = collections.Counter()                      # tool called on a non-positive
    conf = collections.Counter()
    for g in gold:
        calls = S.pred_entry(pm, str(g["id"]))["calls"]
        if g["kind"] == "positive":
            t = g["answers"][0]["name"]; r = pos[t]; r[0] += 1
            r[1] += S.exact_correct(g, calls); r[2] += S.tool_name_correct(g, calls)
            if S.is_rejection(calls): r[3] += 1
            elif isinstance(calls, list) and calls and calls[0].get("name") != t:
                conf[(t, calls[0].get("name"))] += 1
        else:
            if g["kind"] == "missing_arg":
                m = miss[str(g.get("target_tool") or "?")]; m[0] += 1; m[1] += S.is_rejection(calls)
            if not S.is_rejection(calls) and isinstance(calls, list) and calls:
                wrongcall[(g["kind"], calls[0].get("name"))] += 1
    print(f"=== {name}: positives by tool (n, exact, tool-name, refused)")
    for t, (n, e, nm, rf) in sorted(pos.items()):
        lo, hi = S.wilson_ci(e, n)
        print(f"  {t:20s} {n:3d}  exact {e}/{n} = {e/n:.1%} [{lo:.2f},{hi:.2f}]  name {nm}/{n}  refused {rf}")
    print("  missing_arg rejection by target tool:")
    for t, (n, k) in sorted(miss.items()):
        print(f"    {t:20s} {k}/{n} = {k/n:.1%}")
    print("  confusions (gold -> called):", dict(conf) or "none")
    print("  non-positive rows that got a call (kind, tool):", dict(wrongcall) or "none")

for n in sys.argv[1:]:
    run(n)
