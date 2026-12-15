"""Compares the per-case tables of a base and a head QA proxy, column by column, ignoring per-call values (answers,
ids, tokens, cost, timings, string lengths). usage: compare.py <raw dir> <base label> <head label> <driver>..."""
import re, sys

RAW, B, H, *DRIVERS = sys.argv[1:]
VOLATILE = {"tokens", "cost", "prom_spend", "response_id", "client", "secs", "answer_ok", "client_answer_ok"}


def table(path):
    rows, cols = {}, None
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith("case | "):
            cols = line.split(" | ")
            continue
        if cols and " | " in line and not line.startswith("["):
            vals = line.split(" | ")
            if len(vals) == len(cols):
                rows[vals[0]] = dict(zip(cols, vals))
    return cols or [], rows


def norm(v):
    return re.sub(r"\d+ chars", "N chars", v)


total = diffs = 0
for drv in DRIVERS:
    cols, b = table(f"{RAW}/{B}-{drv}.out")
    _, h = table(f"{RAW}/{H}-{drv}.out")
    print(f"## {drv}: {len(b)} base rows, {len(h)} head rows")
    for case in b:
        total += 1
        if case not in h:
            print(f"  {case}: missing on head")
            diffs += 1
            continue
        d = [(c, b[case][c], h[case][c]) for c in cols if c not in VOLATILE and norm(b[case][c]) != norm(h[case][c])]
        noisy = [(c, b[case][c], h[case][c]) for c in cols if c in ("answer_ok", "client_answer_ok") and b[case][c] != h[case][c]]
        if d:
            diffs += 1
            print(f"  {case}: " + "; ".join(f"{c}: base {bv} / head {hv}" for c, bv, hv in d))
        if noisy:
            print(f"  {case} (model answer check only): " + "; ".join(f"{c}: base {bv} / head {hv}" for c, bv, hv in noisy))
print(f"{total} rows compared, {diffs} differ outside per-call values")
