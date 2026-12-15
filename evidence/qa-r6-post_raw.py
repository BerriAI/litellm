"""After cb_cases.py and stream_reps.py ran on a proxy with log_raw_request_response: true, checks what the other
admin surfaces hold for each request: the generic_api sink, the spend log row (/spend/logs?request_id=), and the
Jaeger trace. usage: post_raw.py <port> <label> <out.json>"""
import json, os, sys

import httpx

PORT, LABEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
BASE = f"http://127.0.0.1:{PORT}"
D = f"/tmp/lit11195-qa-{LABEL}"
admin = httpx.Client(base_url=BASE, headers={"Authorization": "Bearer sk-<rig master key>"}, timeout=120)
REDACTED = "redacted-by-litellm"
runs = json.load(open(f"{D}/cb_cases.json"))["runs"] + json.load(open(f"{D}/stream_reps.json"))
sink = [e for line in open(f"{D}/sink.jsonl") for b in [json.loads(line)["body"]] if b.startswith("[") for e in json.loads(b)] if os.path.exists(f"{D}/sink.jsonl") else []
traces = httpx.get("http://127.0.0.1:21196/api/traces", params={"service": f"lit11195-qa-{LABEL}", "limit": 2000, "lookback": "3h"}, timeout=120).json().get("data") or []
trace_text = [json.dumps(t) for t in traces]
rows_out = []
for r in runs:
    if not r.get("call_id"):
        continue
    mine = [e for e in sink if e.get("litellm_call_id") == r["call_id"]]
    rows = admin.get("/spend/logs", params={"request_id": r["call_id"]}).json()
    rows = rows if isinstance(rows, list) else [rows] if isinstance(rows, dict) and rows.get("request_id") else []
    tr = "".join(t for t in trace_text if r["call_id"] in t)
    sblob, rblob = json.dumps(mine), json.dumps(rows)
    rows_out.append({
        "case": r["case"], "call_id": r["call_id"], "status": r["status"],
        "sink_events": len(mine), "sink_prompt": r["p"] in sblob, "sink_answer": r["u"] in sblob,
        "spend_rows": len(rows), "spend_prompt": r["p"] in rblob, "spend_answer": r["u"] in rblob,
        "spend_raw_request": sorted({str((x.get("metadata") or {}).get("raw_request"))[:24] for x in rows if isinstance(x.get("metadata"), dict)}),
        "trace": bool(tr), "trace_prompt": r["p"] in tr, "trace_answer": r["u"] in tr,
    })
json.dump(rows_out, open(OUT, "w"), indent=1)
cases = list(dict.fromkeys(x["case"] for x in rows_out))
cols = ["requests", "sink_events", "sink_prompt", "sink_answer", "spend_rows", "spend_prompt", "spend_answer", "trace", "trace_prompt", "trace_answer"]
print("case | " + " | ".join(cols) + " | spend metadata.raw_request")
for case in cases:
    g = [x for x in rows_out if x["case"] == case]
    print(" | ".join([case, str(len(g))] + [str(sum(int(x[c]) for x in g)) for c in cols[1:]] + [str(sorted({v for x in g for v in x["spend_raw_request"]}))]))
