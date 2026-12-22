"""Per-alias summary for the round 4 extra legs (failsilent, coldv2, dbcfg, drift); usage: legsum.py <abs cell dir>.

For every key alias the client used: client statuses, spend rows (status, silent flag, whether request, response and
messages are empty), admin callback success/failure events and which carry a prompt marker, sink payloads with a prompt
marker, and Jaeger traces with a prompt marker. Base and head side by side.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

D = Path(sys.argv[1])
CELLW = D.name.replace("-", "")
PRM = re.compile(r"PRM_[A-Za-z0-9]+_END")


def jl(name):
    p = D / name
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def side(s):
    client = json.loads((D / f"client-{s}.json").read_text())
    col = json.loads((D / f"collected-{s}.json").read_text())
    sink = []
    for e in jl(f"sink-{s}.jsonl"):
        b = e.get("body")
        sink += b if isinstance(b, list) else [b]
    return client, col.get("spend") or [], jl(f"cb-{s}.jsonl"), sink, col.get("jaeger") or []


def md(row):
    m = row.get("metadata")
    try:
        return json.loads(m) if isinstance(m, str) else (m or {})
    except Exception:
        return {}


def empty(v):
    return v in (None, "", "{}", {}, [], "[]")


def summ(s, n, data):
    client, spend, cb, sink, jaeger = data
    alias = f"{CELLW}-{n}"
    st = {k: [r.get("status") for r in v] for k, v in client.items() if k == n or k.startswith(n + "_")}
    rows = [r for r in spend if md(r).get("user_api_key_alias") == alias]
    rs = Counter((r.get("status"), bool(md(r).get("is_silent_experiment")),
                  "empty" if all(empty(r.get(c)) for c in ("messages", "response", "proxy_server_request")) else "content",
                  bool(PRM.search(json.dumps(r, default=str)))) for r in rows)
    ev = Counter(e["hook"] for e in cb if e.get("alias") == alias and e["hook"] in ("async_log_success_event", "async_log_failure_event"))
    evp = Counter(e["hook"] for e in cb if e.get("alias") == alias and e["hook"] in ("async_log_success_event", "async_log_failure_event") and e.get("prompt_paths"))
    sk = [p for p in sink if isinstance(p, dict) and (p.get("metadata") or {}).get("user_api_key_alias") == alias]
    skp = sum(bool(PRM.search(json.dumps(p, default=str))) for p in sk)
    tr = [t for t in jaeger if any(tag.get("value") == alias for sp in t.get("spans", []) for tag in sp.get("tags", []))]
    trp = sum(bool(PRM.search(json.dumps(t, default=str))) for t in tr)
    return {"status": st, "spend(status,silent,content,PRM)": {str(k): v for k, v in rs.items()}, "events": dict(ev), "events_with_PRM": dict(evp),
            "sink": len(sk), "sink_PRM": skp, "traces": len(tr), "traces_PRM": trp}


B, H = side("base"), side("head")
names = sorted({k.split("_")[0] for k in list(B[0]) + list(H[0]) if not k.startswith("config")})
for n in names:
    b, h = summ("base", n, B), summ("head", n, H)
    same = {k: b[k] == h[k] for k in b}
    print(f"{n}: {'SAME' if all(same.values()) else 'DIFF ' + ','.join(k for k, v in same.items() if not v)}")
    print("  base:", json.dumps(b, default=str))
    print("  head:", json.dumps(h, default=str))
