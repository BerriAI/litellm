"""table7.py <cases dir>: per-cell before/after table of the trace context the upstream saw, from <leg>-observed.jsonl.
Checks: (1) flag on after (a-env, a-cfg) matches the requirement below exactly; (2) flag unset, after == before in
every field. Mac side."""

import json
import os
import sys

D = sys.argv[1]
LEGS = ["b-env", "a-env", "b-cfg", "a-cfg", "b-unset", "a-unset"]
FIELDS = ("status", "upstream_requests", "traceparent", "tracestate", "baggage", "xpass_literal", "meta_traceparent", "meta_baggage_has_caller", "mcp_ok")
N = ["none"]
ON_AFTER = {
    "relay_forward": (["proxy trace"], N, N),
    "relay_plain": (["proxy trace"], N, N),
    "anthropic": (["proxy trace"], N, N),
    "relay_preserve": (["caller verbatim"], ["caller"], ["CALLER"]),
    "xptp_own_fwd": (["caller verbatim(=x-pass)"], N, N),
    "xptp_other_fwd": (["x-pass verbatim"], N, N),
    "xptp_own_plain": (["caller verbatim(=x-pass)"], N, N),
    "xptp_other_plain": (["x-pass verbatim"], N, N),
    "anthropic_xptp_other": (["x-pass verbatim"], N, N),
    "eq_fwd": (["configured=caller verbatim"], ["configured=caller"], ["configured=caller"]),
    "eq_plain": (["configured=caller verbatim"], ["configured=caller"], ["configured=caller"]),
    "difftp_fwd": (["configured verbatim"], ["configured"], ["configured"]),
    "difftp_plain": (["configured verbatim"], ["configured"], ["configured"]),
    "difftp_nots_fwd": (["configured verbatim"], N, N),
    "xpbag_fwd": (["proxy trace"], N, ["x-pass"]),
}

rows: dict = {}
for leg in LEGS:
    p = f"{D}/{leg}-observed.jsonl"
    if os.path.exists(p):
        for line in open(p):
            o = json.loads(line)
            rows.setdefault(o["cell"], {})[leg] = o


def short(o: dict) -> str:
    if o is None:
        return "-"
    s = f"{o.get('status')} tp={o.get('traceparent')} ts={o.get('tracestate')} bag={o.get('baggage')}"
    if o.get("xpass_literal") and any(any(x) for x in o["xpass_literal"]):
        s += f" xpass-literal={o['xpass_literal']}"
    if "meta_traceparent" in o:
        s += f" meta_tp={o['meta_traceparent']} meta_bag_caller={o['meta_baggage_has_caller']} ok={o.get('mcp_ok')}"
    return s.replace("'", "")


fails = []
print("| cell | " + " | ".join(LEGS) + " |")
print("|---|" + "---|" * len(LEGS))
for cell, by in rows.items():
    out = []
    for leg in LEGS:
        o = by.get(leg)
        bad = False
        if o is not None and leg in ("a-env", "a-cfg") and cell in ON_AFTER:
            tp, ts, bag = ON_AFTER[cell]
            bad = not (o.get("upstream_requests") == 1 and o["traceparent"] == [tp] and o["tracestate"] == [ts] and o["baggage"] == [bag])
        if o is not None and leg == "a-unset":
            b = by.get("b-unset")
            bad = b is None or any(o.get(f) != b.get(f) for f in FIELDS)
        if o is not None and o.get("upstream_requests") != 1:
            bad = True
        if bad:
            fails.append((cell, leg, short(o)))
        out.append(("**UNEXPECTED** " if bad else "") + short(o))
    print(f"| {cell} | " + " | ".join(out) + " |")
print()
print("unexpected:", json.dumps(fails, indent=1) if fails else "none")
