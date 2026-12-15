"""table8.py <cases dir>: per-cell before/after table from <leg>-observed.jsonl. Checks: (1) flag on after (a-env, a-cfg)
matches the requirement exactly; (2) flag unset, after == before in every classified field. Mac side."""

import json
import os
import sys

D = sys.argv[1]
LEGS = ["b-env", "a-env", "b-cfg", "a-cfg", "b-unset", "a-unset"]
TP_C = "00-c0ffee00c0ffee00c0ffee00c0ffee00-00f067aa0ba902b7-01"
T_EQ = "00-5eb9c0de5eb9c0de5eb9c0de5eb9c0de-00f067aa0ba902b7-01"
TS = "vendor=caller"
BAG_C = "user.id=user-from-caller,session.id=qa-caller-session"
B_EQ = "route.eq=qa-equal-baggage"


def trace(tp):
    return tp.split("-")[1] if tp and tp.count("-") == 3 else None


def tp_kind(v: str, o: dict) -> str:
    if v in (TP_C, T_EQ):
        return "caller verbatim"
    if trace(v) in (trace(TP_C), trace(T_EQ)):
        return "caller trace, new span"
    if o.get("traceresponse") and trace(v) == trace(o["traceresponse"]):
        return "proxy trace"
    return f"other({v})"


def kinds(o: dict) -> dict:
    k: dict = {"status": o.get("status")}
    if "raw_traceparent" in o:
        k["n"] = o.get("upstream_requests")
        k["tp"] = [[tp_kind(v, o) for v in r] or ["none"] for r in o["raw_traceparent"]]
        k["ts"] = [[("caller" if v == TS else f"other({v})") for v in r] or ["none"] for r in o["raw_tracestate"]]
        k["bag"] = [[("caller" if v in (BAG_C, B_EQ) else f"other({v})") for v in r] or ["none"] for r in o["raw_baggage"]]
    if "upstream_meta" in o:
        k["meta_tp"] = [tp_kind(m.get("traceparent", ""), o) if m.get("traceparent") else "none" for m in o["upstream_meta"]]
    if "sdk_spans" in o:
        k["sdk_span_trace"] = sorted({s["trace_is"] for s in o["sdk_spans"]}) or ["no span found"]
    if "tool_ok" in o:
        k["tool_ok"] = o["tool_ok"]
    return k


ON = {
    "relay_forward": {"tp": [["proxy trace"]], "ts": [["none"]], "bag": [["none"]]},
    "relay_preserve": {"tp": [["caller verbatim"]], "ts": [["caller"]], "bag": [["none"]]},
    "relay_preserve_plain": {"tp": [["caller verbatim"]], "ts": [["caller"]], "bag": [["none"]]},
    "eq_fwd": {"tp": [["caller verbatim"]], "ts": [["caller"]], "bag": [["caller"]]},
    "eq_plain": {"tp": [["caller verbatim"]], "ts": [["caller"]], "bag": [["caller"]]},
    "anthropic": {"tp": [["proxy trace"]], "ts": [["none"]], "bag": [["none"]]},
    "plugin": {"tp": [["none"]], "ts": [["none"]], "bag": [["none"]]},
    "mcp_xh": {"tp": [["caller verbatim"]], "ts": [["none"]], "bag": [["caller"]], "sdk_span_trace": ["proxy trace"], "tool_ok": True},
    "admin_mcp": {"sdk_span_trace": ["proxy trace"], "tool_ok": True},
}

rows: dict = {}
for leg in LEGS:
    p = f"{D}/{leg}-observed.jsonl"
    if os.path.exists(p):
        for line in open(p):
            o = json.loads(line)
            rows.setdefault(o["cell"], {})[leg] = kinds(o)

fails = []
print("| cell | " + " | ".join(LEGS) + " |")
print("|---|" + "---|" * len(LEGS))
for cell, by in rows.items():
    cells = []
    for leg in LEGS:
        k = by.get(leg)
        bad = k is None or k.get("n", 1) != 1
        if k is not None and leg in ("a-env", "a-cfg"):
            bad = bad or any(k.get(f) != v for f, v in ON.get(cell, {}).items())
        if k is not None and leg == "a-unset":
            bad = bad or k != by.get("b-unset")
        if bad:
            fails.append((cell, leg, k))
        cells.append(("**UNEXPECTED** " if bad else "") + json.dumps(k).replace('"', ""))
    print(f"| {cell} | " + " | ".join(cells) + " |")
print()
print("unexpected:", json.dumps(fails, indent=1) if fails else "none")
