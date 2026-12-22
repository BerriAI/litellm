"""Key spend against the sum of that key's spend rows, per stress key and leg, read after the runs settled."""
import json, os, httpx
MK = open("$SCRATCH/qa3r/sec/mk").read().strip()
H = {"Authorization": f"Bearer {MK}"}
for leg, port in (("base", 29310), ("head", 29311)):
    keys = httpx.get(f"http://127.0.0.1:{port}/key/list", params={"return_full_object": "true", "size": 100}, headers=H, timeout=120).json().get("keys", [])
    for k in sorted(keys, key=lambda k: k.get("key_alias") or ""):
        alias = k.get("key_alias") or ""
        if not alias.split("-")[0] in ("load1", "scale1", "spike1", "chaos1", "chaos2", "restart1"):
            continue
        rows = httpx.get(f"http://127.0.0.1:{port}/spend/logs", params={"api_key": k["token"]}, headers=H, timeout=120).json()
        rows = rows if isinstance(rows, list) else []
        total = sum(r.get("spend") or 0 for r in rows)
        print(f"{leg} {alias:18s} rows={len(rows):4d} sum_rows={total:.6f} key_spend={k.get('spend') or 0:.6f} diff={(k.get('spend') or 0) - total:+.6f}")
