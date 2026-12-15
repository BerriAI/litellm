"""Compares, for every plain and header-redacted case of fg_cases.py, what the admin sees between base and head: which
callback and hook fields hold the prompt and system markers, the stored request body fields, the spend row columns that
hold them, and whether the sink and trace hold them. usage: fg_compare.py <base json> <head json>"""
import json, sys

COLS = ("events", "kinds", "cb_fields_with_prompt", "cb_fields_with_system", "cb_stored_body_fields", "hook_events", "hook_fields_with_prompt",
        "hook_fields_with_system", "hook_stored_body_fields", "spend_rows", "spend_status", "spend_prompt_columns", "spend_system_columns",
        "spend_stored_body", "sink_prompt", "sink_system", "trace_prompt", "trace_system")
base = {r["case"]: r for r in json.load(open(sys.argv[1]))["runs"]}
head = {r["case"]: r for r in json.load(open(sys.argv[2]))["runs"]}
same = diff = 0
for case, b in base.items():
    if "nolog" in case:
        continue
    h = head[case]
    out = [f"{c}: base {b.get(c)} head {h.get(c)}" for c in COLS if b.get(c) != h.get(c)]
    if out:
        diff += 1; print(f"{case}: " + " | ".join(out))
    else:
        same += 1
print(f"{same} plain or header-redacted cases match on every admin surface, {diff} differ")
