"""Cold storage leg summary: per scenario and side, the first turn and follow-up status, and the follow-up's answer or
error text (does the model see the first turn's PRM tag?); usage: coldsum.py <abs cell dir>."""
import json
import sys
from pathlib import Path

D = Path(sys.argv[1])


def text(body):
    if not isinstance(body, dict):
        return str(body)[:200]
    if body.get("error"):
        e = body["error"]
        return "ERROR " + (e.get("message", "") if isinstance(e, dict) else str(e))[:220]
    out = []
    for item in body.get("output") or []:
        for c in item.get("content") or []:
            if isinstance(c, dict) and c.get("text"):
                out.append(c["text"])
    return " ".join(out)[:200]


for s in ("base", "head"):
    c = json.loads((D / f"client-{s}.json").read_text())
    for n in sorted(k for k in c if not k.endswith("_t1")):
        t1 = c.get(n + "_t1", [{}])[-1]
        fu = c[n][-1]
        print(f"{s} {n}: t1={t1.get('status')} follow-up={fu.get('status')} -> {text(fu.get('body'))!r}")
