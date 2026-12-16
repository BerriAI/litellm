"""ycheck.py <results_dir>: per plugin cell and run, what the plugin backend received for traceparent, tracestate and
baggage, and whether an upstream traceparent is the caller's exact header or the proxy's span named in the response's
traceresponse (same trace ID and span ID)."""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
labels = [f"Y9-{side}-{mode}" for side in ("base", "fff0", "head") for mode in ("unset", "false", "env", "config")]
R = {l: json.loads((d / f"result-{l}-drive_sess.json").read_text())["cells"] for l in labels if (d / f"result-{l}-drive_sess.json").exists()}
cells = sorted({t for r in R.values() for t in r if t.startswith("p_plug")})


def rel(tp, cell):
    if tp is None:
        return "none"
    c = cell.get("caller") or {}
    tr = cell.get("traceresponse")
    if tp == c.get("traceparent"):
        return "caller-exact"
    parts, trp = tp.split("-"), (tr or "").split("-")
    if len(parts) == 4 and len(trp) == 4 and parts[1] == trp[1]:
        return "proxy(trace+span=traceresponse)" if parts[2] == trp[2] else "proxy-trace(other span)"
    return f"other:{tp}"


for t in cells:
    print(f"## {t}")
    for l, r in R.items():
        c = r.get(t)
        if not c:
            continue
        ups = [u for u in c["upstream"] if u["dest"] == "plugin"]
        if not ups:
            print(f"   {l:18s} {c['status']} no plugin request  traceresponse={c.get('traceresponse')}")
            continue
        h = dict((k.lower(), v) for k, v in ups[0].get("raw_headers") or [])
        print(f"   {l:18s} {c['status']} tp={rel(h.get('traceparent'), c):34s} ts={h.get('tracestate')!s:24s} "
              f"baggage={'caller' if (h.get('baggage') or '').startswith('lpr.') else h.get('baggage')}  "
              f"x-pass-traceparent={'yes' if 'x-pass-traceparent' in h else 'no'}")
