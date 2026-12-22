"""Per-case summary for the missing_session_id legs: response status, spend log session, Langfuse (langfuse SDK callback)
trace, and what a custom success callback receives. usage: gen_report.py <leg>..."""
import json, os, sys
from pathlib import Path
R = Path(os.path.expanduser("~/rig-qa87"))
probe = {}
p = R / "logs" / "trace_probe.jsonl"
if p.exists():
    for l in p.read_text().splitlines():
        d = json.loads(l); probe[d["call_id"]] = d
for leg in sys.argv[1:]:
    for l in (R / "out" / f"{leg}-observed.jsonl").read_text().splitlines():
        o = json.loads(l)
        if o["case"].startswith("burst"):
            continue
        sp = o.get("spend") or {}
        sess = sp.get("session_id")
        who = lambda v: (None if v is None else "caller traceparent trace" if v == o.get("caller_trace") else "proxy trace (=traceresponse)" if v == o.get("proxy_trace") and o.get("traceresponse_names_proxy_trace") else "proxy trace" if v == o.get("proxy_trace") else "baggage session" if str(v).startswith("sess-") else "header session" if str(v).startswith("hdr-") else ("metadata trace_id" if o.get("named_trace") and str(v).replace("-", "") == o.get("named_trace") else v))
        pr = probe.get(o.get("call_id")) or {}
        lf = {k: (o.get(k) or {}).get("status") for k in ("langfuse_proxy_trace", "langfuse_caller_trace", "langfuse_named_trace") if o.get(k) is not None}
        body = ""
        print(f"{leg:10s} {o['case']:22s} {o.get('status')} spend_session={who(sess)} LF={lf} "
              f"callback: headers.traceparent={'caller' if pr.get('metadata_headers_traceparent') and o.get('caller_trace') and o['caller_trace'] in pr['metadata_headers_traceparent'] else pr.get('metadata_headers_traceparent')} "
              f"slo.trace_id={who(pr.get('standard_logging_trace_id'))}")
