"""What the MCP server received per proxied tools/call: HTTP trace headers on the tools/call, and the _meta of the
upstream session's initialize that shares its trace. usage: mcp_table.py <leg>..."""
import json, os, sys
from pathlib import Path
R = Path(os.path.expanduser("~/rig-qa87"))
up = [json.loads(l) for l in (R / "logs" / "mcp_upstream.jsonl").read_text().splitlines() if l.strip()]
def tid(tp):
    return tp.split("-")[1] if tp else None
for leg in sys.argv[1:]:
    for l in (R / "out" / f"{leg}-sent.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r.get("case") not in ("mcp_call", "mcp_call_xh"):
            continue
        calls = [u for u in up if u.get("mark") == r["mark"] and u.get("method") == "tools/call"]
        if not calls:
            print(leg, r["case"], "no tools/call reached the MCP server"); continue
        c = calls[0]
        meta_tp = (c.get("meta") or {}).get("traceparent")
        init = [u for u in up if u.get("method") == "initialize" and tid((u.get("meta") or {}).get("traceparent")) == tid(meta_tp) and u["ts"] <= c["ts"]]
        ib = (init[-1]["meta"].get("baggage") if init else None) or ""
        keys = [kv.split("=")[0] for kv in ib.split(",") if kv]
        caller_keys = [k for k in keys if k in ("user.id", "session.id", "qa.tenant")]
        ct = r.get("caller_trace")
        who = lambda t: "none" if not t else ("caller" if t == ct else "proxy")
        print(f"{leg:14s} {r['case']:12s} tools/call http traceparent={who(tid((c.get('traceparent') or [None])[0]))} tracestate={c.get('tracestate') or 'none'} "
              f"http baggage={'caller' if c.get('baggage') else 'none'} | _meta traceparent={who(tid(meta_tp))} | initialize _meta baggage keys: "
              f"{'caller ' + str(caller_keys) + ' + ' if caller_keys else ''}litellm {[k for k in keys if k not in caller_keys]}")
