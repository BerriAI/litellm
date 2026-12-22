"""Two proxy instances sharing one database and Redis; the flag toggled at runtime through /config/update.

usage: scale.py <label> <port A> <port B> <tree>
Every request carries a fresh caller traceparent. A request "continues the caller" when its traceresponse names the
caller's trace id and "starts a new trace" otherwise. Writes ~/rig-qa87/out/scale-<label>.json.
"""
import json
import os
import secrets
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

label, pa, pb, tree = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
R = Path(os.path.expanduser("~/rig-qa87"))
MK = (R / "keys" / f"{tree}.mk").read_text().strip()
VKEY = (R / "keys" / f"{tree}.vkey").read_text().strip()
c = httpx.Client(timeout=60)
log = []


def probe(port, route="models"):
    ct = secrets.token_hex(16)
    h = {"Authorization": f"Bearer {VKEY}", "traceparent": f"00-{ct}-00f067aa0ba902b7-01", "tracestate": "vendor=caller",
         "baggage": "user.id=user-from-caller"}
    try:
        if route == "models":
            r = c.get(f"http://127.0.0.1:{port}/v1/models", headers=h)
        else:
            r = c.post(f"http://127.0.0.1:{port}/v1/chat/completions", headers=h,
                       json={"model": "gpt-nano", "max_tokens": 16, "messages": [{"role": "user", "content": "Say ok."}]})
        tr = r.headers.get("traceresponse")
        kind = "no traceresponse" if not tr else ("continues caller" if tr.split("-")[1] == ct else "new trace")
        status = r.status_code
    except httpx.TransportError as e:
        kind, status = f"error {type(e).__name__}", None
    rec = {"t": round(time.time(), 2), "port": port, "route": route, "status": status, "kind": kind}
    log.append(rec)
    return rec


def round_robin(n, route="models"):
    return [probe(pa if i % 2 == 0 else pb, route) for i in range(n)]


def summary(recs):
    return {str(p): dict(Counter(r["kind"] for r in recs if r["port"] == p)) for p in (pa, pb)}


def set_flag(value):
    r = c.post(f"http://127.0.0.1:{pa}/config/update", headers={"Authorization": f"Bearer {MK}"},
               json={"environment_variables": {"OTEL_IGNORE_CONTEXT_PROPAGATION": value}})
    return r.status_code, r.text[:200]


def converge(want, limit=150):
    """Polls both instances until 8 consecutive requests on each give ``want``; returns seconds taken or None."""
    t0 = time.time()
    streak = {pa: 0, pb: 0}
    while time.time() - t0 < limit:
        for p in (pa, pb):
            rec = probe(p)
            streak[p] = streak[p] + 1 if rec["kind"] == want else 0
        if all(v >= 8 for v in streak.values()):
            return round(time.time() - t0, 1)
        time.sleep(1)
    return None


out = {"label": label, "ports": [pa, pb]}
out["phase0_flag_unset"] = summary(round_robin(16) + round_robin(4, "chat"))
out["set_true"] = set_flag("true")
out["converge_true_s"] = converge("new trace")
out["phase1_after_true"] = summary(round_robin(16) + round_robin(4, "chat"))
out["set_false"] = set_flag("false")
out["converge_false_s"] = converge("continues caller")
out["phase2_after_false"] = summary(round_robin(16) + round_robin(4, "chat"))
(R / "out" / f"scale-{label}.json").write_text(json.dumps(out, indent=1))
(R / "out" / f"scale-{label}-raw.jsonl").write_text("\n".join(json.dumps(r) for r in log))
print(json.dumps(out))
