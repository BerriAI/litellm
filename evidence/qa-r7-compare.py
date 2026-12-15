"""Compares the per-case tables of a base and a head QA proxy, column by column, ignoring per-call values (answers,
ids, tokens, cost, timings, string lengths). usage: compare.py <raw dir> <base label> <head label> <driver>..."""
import re, sys

RAW, B, H, *DRIVERS = sys.argv[1:]
VOLATILE = {"tokens", "cost", "prom_spend", "response_id", "client", "secs", "answer_ok", "client_answer_ok", "spend"}


def table(path):
    """Rows of every case table in a driver's output, keyed by (table number, case), each with its own columns."""
    rows, cols, tno = {}, None, "?"
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith("## "):
            tno = line[3:]
            continue
        if line.startswith("case | "):
            cols = line.split(" | ")
            continue
        if cols and " | " in line and not line.startswith("["):
            vals = line.split(" | ")
            if len(vals) == len(cols):
                rows[(tno, vals[0])] = dict(zip(cols, vals))
    return rows


def norm(v):
    return re.sub(r"\d+ chars", "N chars", v)


total = diffs = 0
for drv in DRIVERS:
    b = table(f"{RAW}/{B}-{drv}.out")
    h = table(f"{RAW}/{H}-{drv}.out")
    print(f"## {drv}: {len(b)} base rows, {len(h)} head rows")
    new_tables = sorted({t for t, _ in h} - {t for t, _ in b})
    if new_tables:
        print(f"  head-only tables (new columns this round): {new_tables}")
    for case in b:
        total += 1
        if case not in h:
            print(f"  {case[1]} (table {case[0]}): missing on head")
            diffs += 1
            continue
        cols = [c for c in b[case] if c in h[case]]
        d = [(c, b[case][c], h[case][c]) for c in cols if c not in VOLATILE and norm(b[case][c]) != norm(h[case][c])]
        noisy = [(c, b[case][c], h[case][c]) for c in cols if c in ("answer_ok", "client_answer_ok") and b[case][c] != h[case][c]]
        if d:
            diffs += 1
            print(f"  {case[1]} (table {case[0]}): " + "; ".join(f"{c}: base {bv} / head {hv}" for c, bv, hv in d))
        if noisy:
            print(f"  {case[1]} (table {case[0]}, model answer check only): " + "; ".join(f"{c}: base {bv} / head {hv}" for c, bv, hv in noisy))
print(f"{total} rows compared, {diffs} differ outside per-call values")
