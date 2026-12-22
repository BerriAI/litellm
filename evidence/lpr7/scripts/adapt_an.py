"""Adaptive leg analysis: per side and variant, did the adaptive router learn from the session's turns?

usage: adapt_an.py <out/cell-dir>. Sources: client-<side>.jsonl (turn statuses and served models), tables-<side>.json
(LiteLLM_AdaptiveRouterSession rows per session id, LiteLLM_AdaptiveRouterState cells), and the proxy DEBUG lines
`AdaptiveRouter[adaptive]: feedback_target=...` counted per variant by time window (sessions of one side run one after
another). Prints a table and writes adapt-an.json.
"""
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

D = Path(sys.argv[1])
FB = re.compile(r"^(\d\d:\d\d:\d\d).*AdaptiveRouter\[adaptive\]: feedback_target=(\S+) current_model=(\S+) delta=(.*)$")


def secs(hms):
    h, m, s = map(int, hms.split(":"))
    return h * 3600 + m * 60 + s


res = {}
for side in ("base", "prev", "head"):
    cp = D / f"client-{side}.jsonl"
    if not cp.exists():
        continue
    recs = [json.loads(l) for l in cp.read_text().splitlines()]
    sess = defaultdict(list)
    for r in recs:
        sess[r["session"]].append(r)
    windows = []
    for sid, rs in sess.items():
        ts = [r["t"] for r in rs]
        t0 = datetime.fromtimestamp(min(ts) - 8)
        t1 = datetime.fromtimestamp(max(ts) + 2)
        windows.append((sid, rs[0]["variant"], secs(t0.strftime("%H:%M:%S")), secs(t1.strftime("%H:%M:%S"))))
    fb = defaultdict(list)
    log = D / f"proxy-{side}.log"
    for line in (log.read_text(errors="replace").splitlines() if log.exists() else []):
        m = FB.search(line)
        if not m:
            continue
        t = secs(m.group(1))
        for sid, var, a, b in windows:
            if a <= t <= b:
                fb[sid].append({"t": m.group(1), "target": m.group(2), "model": m.group(3), "delta": m.group(4)[:160]})
                break
        else:
            fb["<outside any session window>"].append({"t": m.group(1), "delta": m.group(4)[:160]})
    tabs = json.loads((D / f"tables-{side}.json").read_text()) if (D / f"tables-{side}.json").exists() else {}
    srows, arows = {}, {}
    for row in tabs.get("LiteLLM_AutoRouterSession") or []:
        arows[str(row.get("session_id"))] = {k: row.get(k) for k in ("turns", "models", "last_model", "same_model_turns")}
    for tname, rows in tabs.items():
        if tname == "LiteLLM_AdaptiveRouterSession" and isinstance(rows, list):
            for row in rows:
                sid = row.get("session_id") or row.get("sessionId") or row.get("id")
                srows[str(sid)] = {k: (v if not isinstance(v, str) or len(v) < 80 else f"<str len={len(v)}>") for k, v in row.items()}
    state = {t: rows for t, rows in tabs.items() if "state" in t.lower()}
    out = {}
    for sid, rs in sess.items():
        nonzero = [f for f in fb.get(sid, []) if re.search(r"=[1-9]", f["delta"])]
        out[sid] = {"variant": rs[0]["variant"], "turns": [(r["turn"], r["route"], r["status"], r["served"]) for r in rs],
                    "feedback_lines": len(fb.get(sid, [])), "nonzero_deltas": len(nonzero),
                    "deltas": [f["delta"] for f in fb.get(sid, [])],
                    "db_session_row": sid in srows,
                    "auto_router_session_row": arows.get(sid),
                    "db_row": {k: v for k, v in srows.get(sid, {}).items() if k.endswith("_count") or k in ("model_name", "classified_type", "last_processed_turn", "terminal_status")},
                    "db_row_holds_prompt_marker": any("PRM_" in str(v) for v in srows.get(sid, {}).values()),
                    "db_row_content_redacted": any("redacted-by-litellm" in str(v) for v in srows.get(sid, {}).values()), }
    res[side] = {"sessions": out, "outside": fb.get("<outside any session window>", []), "state": state,
                 "session_rows": srows}
(D / "adapt-an.json").write_text(json.dumps(res, indent=1, default=str))
for side, r in res.items():
    print(f"#### {side}")
    for sid, s in sorted(r["sessions"].items(), key=lambda kv: (kv[1]["variant"], kv[0])):
        print(f"  {s['variant']:9s} {sid[-22:]:22s} fb_lines={s['feedback_lines']:2d} nonzero={s['nonzero_deltas']:2d} "
              f"db_row={s['db_session_row']!s:5s} marker_in_row={s['db_row_holds_prompt_marker']!s:5s} redacted_in_row={s['db_row_content_redacted']!s:5s} "
              f"turns={[(t, st) for t, _, st, _ in s['turns']]}")
        if s["db_row"]:
            print(f"      adaptive session row: {s['db_row']}")
        print(f"      auto-router session row: {s['auto_router_session_row']}")
    print(f"  feedback lines outside session windows: {len(r['outside'])}")
    for t, rows in r["state"].items():
        if isinstance(rows, list):
            for row in rows:
                print("  state", t, {k: row.get(k) for k in row if k not in ("created_at", "updated_at", "id")})
