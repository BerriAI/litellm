"""lat.py <label>: 16 alternating rounds of non-stream + stream chat per side; median and p90 seconds."""
import json, os, statistics, sys, time, httpx
R = os.path.expanduser("~/rig-lpr93b")
lab = sys.argv[1]
mk = {s: open(f"{R}/mk-{s}").read().strip() for s in "ab"}
port = {"a": 24720, "b": 24721}
t = {(s, k): [] for s in "ab" for k in ("sync", "stream")}
st = {s: {} for s in "ab"}
with httpx.Client(timeout=60) as c:
    for i in range(16):
        for s in "ab":
            for k in ("sync", "stream"):
                body = {"model": "gpt-real", "max_tokens": 5, "stream": k == "stream", "messages": [{"role": "user", "content": f"Reply ok. ref lat-{lab}-{i}"}],
                        "metadata": {"spend_logs_metadata": {"caller_tag": f"lat-{lab}-{i}"}}}
                t0 = time.time()
                r = c.post(f"http://127.0.0.1:{port[s]}/v1/chat/completions", headers={"Authorization": f"Bearer {mk[s]}"}, json=body)
                _ = r.text
                t[(s, k)].append(time.time() - t0)
                st[s][r.status_code] = st[s].get(r.status_code, 0) + 1
out = {f"{s}-{k}": {"median": round(statistics.median(v), 3), "p90": round(sorted(v)[int(0.9 * len(v)) - 1], 3)} for (s, k), v in t.items()}
print(lab, json.dumps(out), "statuses", st)
