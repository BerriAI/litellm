"""table10.py <cases dir>: per-cell before/after table of the Bedrock cells from <phase>-<leg>-observed.jsonl. Mac side.

Checks:
 (1) after with the flag on (a-env, a-cfg): the server span is a new root, no span of the leg's service sits in the
     caller's trace, the Bedrock model span shares the server span's trace (cells that reach the model), the spend
     log's session_id is not the caller's baggage session.id, Mixpanel's user.id is never the caller's baggage user.id,
     and the caller's tracestate and baggage never reach Bedrock. The agent runtime relay must send the proxy's own
     trace. chat_ft (forward_traceparent_to_llm_provider) is reported, not asserted: the option forwards the caller's
     inbound traceparent by design and the PR does not touch it.
 (2) with the flag unset, after == before in every classified field.
 (3) before with the flag on (b-env, b-cfg), the agent runtime relay matches the expectation stated for the merge base:
     the caller's trace with a new span, vendor=caller and the caller's baggage."""

import json
import os
import sys

D = sys.argv[1]
LEGS = ["b-env", "a-env", "b-cfg", "a-cfg", "b-unset", "a-unset"]
CELLS = [("main", "chat"), ("main", "messages"), ("ft", "chat_ft"), ("main", "converse_pt"), ("main", "agent_rt")]


def kinds(o: dict) -> dict:
    if "exception" in o:
        return {"exception": o["exception"]}
    return {
        "status": o.get("status"),
        "server_trace": o.get("server_trace"),
        "server_parent": sorted({s["parent"] for s in o.get("server_span") or []}) or ["no server span"],
        "model_span_in_server_trace": o.get("model_span_in_server_trace"),
        "spans_in_caller_trace": o.get("service_spans_in_caller_trace"),
        "spend_session": o["spend_log"]["session_id"] if isinstance(o.get("spend_log"), dict) else o.get("spend_log"),
        "spend_end_user": o["spend_log"]["end_user"] if isinstance(o.get("spend_log"), dict) else None,
        "mixpanel_user_id": o.get("mixpanel_user_id"),
        "bedrock_status": sorted({str(u["status"]) for u in o.get("upstream") or []}) or ["no upstream request recorded"],
        "tp": o.get("upstream_tp"),
        "ts": o.get("upstream_ts"),
        "bag": o.get("upstream_bag"),
    }


def flag_on_after_problems(cell: str, k: dict) -> list:
    p = []
    if "exception" in k:
        return ["exception"]
    if k["server_trace"] != "new trace":
        p.append("server span not in a new trace")
    if k["server_parent"] != ["ROOT"]:
        p.append("server span not a root")
    if k["spans_in_caller_trace"] != 0:
        p.append("spans in the caller's trace")
    if cell in ("chat", "messages", "chat_ft", "converse_pt") and not k["model_span_in_server_trace"]:
        p.append("no Bedrock model span in the server span's trace")
    if k["spend_session"] == "caller baggage session.id":
        p.append("spend log session_id is the caller's baggage session.id")
    if "CALLER baggage user.id" in (k["mixpanel_user_id"] or []):
        p.append("Mixpanel user.id is the caller's baggage user.id")
    if any(v != "none" for r in k["ts"] or [] for v in r):
        p.append("caller tracestate reached Bedrock")
    if any(v != "none" for r in k["bag"] or [] for v in r):
        p.append("caller baggage reached Bedrock")
    if cell == "agent_rt":
        if k["tp"] not in ([["proxy trace (= traceresponse)"]], [["proxy trace, other span"]]):
            p.append(f"agent runtime traceparent {k['tp']}")
        if k["status"] != 404 or k["bedrock_status"] != ["404"]:
            p.append(f"agent runtime status {k['status']}/{k['bedrock_status']}")
    elif cell != "chat_ft" and any(v.startswith("caller") for r in k["tp"] or [] for v in r):
        p.append("caller traceparent reached Bedrock")
    return p


rows: dict = {}
for phase, cell in CELLS:
    for leg in LEGS:
        path = f"{D}/{phase}-{leg}-observed.jsonl"
        if os.path.exists(path):
            for line in open(path):
                o = json.loads(line)
                if o["cell"] == cell:
                    rows.setdefault(cell, {})[leg] = kinds(o)

fails, notes = [], []
print("| cell | " + " | ".join(LEGS) + " |")
print("|---|" + "---|" * len(LEGS))
for _, cell in CELLS:
    by = rows.get(cell, {})
    out = []
    for leg in LEGS:
        k = by.get(leg)
        bad: list = ["missing"] if k is None else []
        if k is not None and leg in ("a-env", "a-cfg"):
            bad += flag_on_after_problems(cell, k)
        if k is not None and leg == "a-unset" and k != by.get("b-unset"):
            bad.append("a-unset differs from b-unset")
        if k is not None and leg in ("b-env", "b-cfg") and cell == "agent_rt":
            if (k["tp"], k["ts"], k["bag"]) != ([["caller trace, new span"]], [["caller"]], [["caller"]]):
                notes.append((cell, leg, "before differs from the stated expectation", k["tp"], k["ts"], k["bag"]))
        if bad:
            fails.append((cell, leg, bad))
        out.append(("**UNEXPECTED** " if bad else "") + json.dumps(k).replace('"', ""))
    print(f"| {cell} | " + " | ".join(out) + " |")
print()
print("unexpected:", json.dumps(fails, indent=1) if fails else "none")
print("notes:", json.dumps(notes, indent=1) if notes else "none")
