"""Summarizes the two Mac burst rounds of each redact-mode proxy (r1 both legs at once, r2 one leg at a time). usage: burst_summary.py <raw dir>"""
import json, sys
RAW = sys.argv[1]
tot = {}
for leg in ("bm", "hm"):
    for b in ("burst_r1", "burst_r2"):
        d = json.load(open(f"{RAW}/{leg}-redact-extra-{b}.json"))
        s, runs = d["summary"], d["runs"]
        g = [r for r in runs if r["tag"] == "burst"]
        ok = sum(r["status"] == 200 for r in g)
        nl_ok = sum(r["status"] == 200 for r in g if r["nolog"])
        pl_ok = ok - nl_ok
        slow = sum(r["secs"] >= 60 for r in g)
        slow20 = sum(r["secs"] >= 15 for r in g)
        fast = sorted(r["secs"] for r in g if r["secs"] < 10)
        t = tot.setdefault(leg, [0, 0, 0])
        t[0] += ok; t[1] += len(g); t[2] += slow
        dn, dp, bn, bp = s["redis_down/nolog"], s["redis_down/plain"], s["redis_back/nolog"], s["redis_back/plain"]
        print(f"{leg} {b}: burst 200s {ok}/{len(g)} (no-log {nl_ok}, plain {pl_ok}), >=15s {slow20}, >=60s {slow}, fast p50 {fast[len(fast)//2] if fast else None}, wall {s['burst_wall_secs']}s"
              f" | no-log sink events {s['burst/nolog']['sink_events']} with prompt {s['burst/nolog']['sink_prompt']}, spend rows with no-log prompt {s['burst/nolog']['spend_prompt']}"
              f" | spend rows {s['spend_rows_burst_key']}, prom {s['prom_requests_burst_key']}"
              f" | redis down {dn['client_ok'] + dp['client_ok']}/20 (no-log sink {dn['sink_events']}, prompt {dn['sink_prompt']}, spend prompt {dn['spend_prompt']})"
              f" | redis back {bn['client_ok'] + bp['client_ok']}/10 | outage spend rows {s['spend_rows_outage_key']}, prom {s['prom_requests_outage_key']}, proxy alive {s['proxy_alive']}")
print({k: f"{v[0]}/{v[1]} returned 200, {v[2]} took 60 s or more" for k, v in tot.items()})
