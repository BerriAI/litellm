"""One burst of 100 chat completions at once on one proxy (half no-log, or all plain), while sampling every 0.5 s the
proxy's TCP connections to port 443 that are connecting (SYN-SENT) or open (ESTAB). Prints the latency histogram, the
peak connecting and open counts, and the proxy's own x-litellm-overhead-duration-ms and response-duration header values
for the slowest calls. usage: conn_probe.py <port> <label> <mixed|plain>"""
import asyncio, collections, json, re, subprocess, sys, threading, time, uuid

import httpx, openai

PORT, LABEL, MODE = sys.argv[1], sys.argv[2], sys.argv[3]
BASE = f"http://127.0.0.1:{PORT}"
admin = httpx.Client(base_url=BASE, headers={"Authorization": "Bearer sk-<rig master key>"}, timeout=120)
leader = int(open(f"/tmp/lit11195-qa-{LABEL}/proxy.pid").read().strip())


def group_pids():
    out = subprocess.run(["ps", "-eo", "pid=,pgid="], capture_output=True, text=True).stdout.split("\n")
    return {int(p) for line in out if line.split() and int(line.split()[1]) == leader for p in [line.split()[0]]}


samples, stop = [], threading.Event()


def sampler():
    pids = group_pids()
    while not stop.is_set():
        row = {}
        for state in ("syn-sent", "established"):
            out = subprocess.run(["ss", "-tnpH", "state", state, "( dport = :443 )"], capture_output=True, text=True).stdout
            row[state] = sum(1 for line in out.splitlines() if any(int(p) in pids for p in re.findall(r"pid=(\d+)", line)))
        samples.append((round(time.monotonic() - t0, 1), row["syn-sent"], row["established"]))
        time.sleep(0.5)


async def one(c, nolog):
    t = time.monotonic()
    try:
        r = await c.chat.completions.with_raw_response.create(
            model="gpt-mini", messages=[{"role": "user", "content": f"ref pm{uuid.uuid4().hex}. Reply with the word ok."}],
            extra_body={"no-log": True} if nolog else {})
        h = r.headers
        return (200, nolog, round(time.monotonic() - t, 2), h.get("x-litellm-overhead-duration-ms"), h.get("x-litellm-response-duration-ms"))
    except Exception as e:
        return (type(e).__name__, nolog, round(time.monotonic() - t, 2), None, None)


async def burst(key):
    c = openai.AsyncOpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=120)
    return await asyncio.gather(*[one(c, MODE == "mixed" and i < 50) for i in range(100)])


key = admin.post("/key/generate", json={"key_alias": f"qa-{LABEL}-probe-{uuid.uuid4().hex[:6]}"}).json()["key"]
before = len(group_pids())
t0 = time.monotonic()
th = threading.Thread(target=sampler, daemon=True)
th.start()
res = asyncio.run(burst(key))
wall = round(time.monotonic() - t0, 2)
time.sleep(1)
stop.set()
th.join()
hist = collections.Counter(int(r[2] // 2 * 2) for r in res)
print(f"{LABEL} {MODE}: 200s {sum(r[0] == 200 for r in res)} of 100, wall {wall}s, secs buckets {sorted(hist.items())}")
print(f"  proxy processes {before}, peak connecting to :443 {max(s[1] for s in samples)}, peak open to :443 {max(s[2] for s in samples)}, "
      f"open at start {samples[0][2]}")
print("  samples t,connecting,open: " + " ".join(f"{t}:{a}/{b}" for t, a, b in samples if a or t < 3)[:900])
slow = sorted(res, key=lambda r: -r[2])[:5]
print("  slowest (status, no-log, client secs, overhead ms, response ms): " + json.dumps(slow))
