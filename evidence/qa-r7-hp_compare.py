"""Compares the response object's _hidden_params the admin callback got (key set, and the shape of the raw payload
fields) for every non-no-log case between base and head. usage: hp_compare.py <base json> <head json>"""
import json, sys

def recs(path):
    d = json.load(open(path))
    by = {}
    for r in d["runs"]:
        by[r["case"]] = [x for x in d["records"] if x["call_id"] == r["call_id"] and x["kind"] in ("success", "failure")]
    return by

b, h = recs(sys.argv[1]), recs(sys.argv[2])
same = diff = 0
for case in b:
    if "nolog" in case:
        continue
    bk = [(x.get("resp_hp"), x.get("resp_hp_keys"), {k: (v if v in (None, "redacted-by-litellm") else "<raw>") for k, v in (x.get("resp_hp_raw") or {}).items()}) for x in b[case]]
    hk = [(x.get("resp_hp"), x.get("resp_hp_keys"), {k: (v if v in (None, "redacted-by-litellm") else "<raw>") for k, v in (x.get("resp_hp_raw") or {}).items()}) for x in h.get(case, [])]
    if bk == hk:
        same += 1
    else:
        diff += 1
        print(f"{case}: base {bk} head {hk}")
print(f"{same} plain or header-redacted cases have the same response _hidden_params keys and raw payload presence on both legs, {diff} differ")
