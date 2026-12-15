"""For one burst round, compares each call's client wait with the times its spend row records (start, end, and the
time to first token) so a stall can be placed inside or outside the provider call. usage: stall_probe.py <port> <burst json>"""
import json, sys
from datetime import datetime

import httpx

PORT, PATH = sys.argv[1], sys.argv[2]
admin = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", headers={"Authorization": "Bearer sk-<rig master key>"}, timeout=60)
runs = [r for r in json.load(open(PATH))["runs"] if r["tag"] == "burst"]


def ts(v):
    return datetime.fromisoformat(str(v).replace("Z", "+00:00")) if v else None


rows = []
for r in sorted(runs, key=lambda r: -r["secs"])[:12] + sorted(runs, key=lambda r: r["secs"])[:3]:
    if not r["call_id"]:
        rows.append((r["secs"], r["nolog"], "no call id", r["status"]))
        continue
    got = admin.get("/spend/logs", params={"request_id": r["call_id"]}).json()
    got = got if isinstance(got, list) else [got]
    for row in got[:1]:
        s, e, c = ts(row.get("startTime")), ts(row.get("endTime")), ts(row.get("completionStartTime"))
        rows.append((r["secs"], r["nolog"], round((e - s).total_seconds(), 2) if s and e else None,
                     round((c - s).total_seconds(), 2) if s and c else None, str(s)[11:23]))
print("client secs | no-log | spend row end-start secs | first token secs | start")
for x in rows:
    print(" | ".join(str(v) for v in x))
