#!/usr/bin/env python3
"""bench.py NAME IMAGE [-e K=V ...] [--workers N] [--dur S] [--rounds R] [--conc C] -> one JSON line appended to results.jsonl"""
import argparse, json, os, re, secrets, subprocess, sys, time, urllib.request
p = argparse.ArgumentParser()
p.add_argument("name"); p.add_argument("image")
p.add_argument("-e", action="append", default=[])
p.add_argument("--workers", type=int, default=1)
p.add_argument("--dur", type=int, default=30)
p.add_argument("--rounds", type=int, default=3)
p.add_argument("--conc", type=int, default=16)
p.add_argument("--cpus", default="0-1")
p.add_argument("--out", default="results.jsonl")
p.add_argument("--extra", nargs="*", default=[])
a = p.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
KEY = secrets.token_hex(16)
os.environ["BENCH_KEY"] = KEY
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True)
CN = "lbench"
sh(f"docker rm -f {CN}")
envs = " ".join(f"-e {e}" for e in [*a.e, f"LITELLM_MASTER_KEY={KEY}"])
t0 = time.time()
r = sh(f"docker run -d --name {CN} --network host --cpuset-cpus {a.cpus} {envs} -v {os.path.join(HERE, 'config.yaml')}:/cfg/config.yaml:ro "
       f"{a.image} --config /cfg/config.yaml --port 4000 --num_workers {a.workers} {' '.join(a.extra)}")
if r.returncode: sys.exit(r.stderr)
cid = r.stdout.strip()
while True:
    try:
        if urllib.request.urlopen("http://127.0.0.1:4000/health/liveliness", timeout=2).status == 200: break
    except Exception: pass
    if time.time() - t0 > 300: sys.exit("not ready: " + sh(f"docker logs {CN} 2>&1 | tail -20").stdout)
    time.sleep(0.1)
ready = time.time() - t0
cg = f"/sys/fs/cgroup/system.slice/docker-{cid}.scope"
def cpu():
    return int(re.search(r"usage_usec (\d+)", open(f"{cg}/cpu.stat").read()).group(1))
def mem():
    pids = open(f"{cg}/cgroup.procs").read().split()
    rss = pss = 0
    for pid in pids:
        o = sh(f"sudo cat /proc/{pid}/smaps_rollup").stdout
        rss += int(re.search(r"Rss:\s+(\d+)", o).group(1)); pss += int(re.search(r"Pss:\s+(\d+)", o).group(1))
    st = open(f"{cg}/memory.stat").read()
    return {"procs": len(pids), "rss_mb": round(rss/1024, 1), "pss_mb": round(pss/1024, 1),
            "cg_anon_mb": round(int(re.search(r"^anon (\d+)", st, re.M).group(1))/2**20, 1),
            "cg_cur_mb": round(int(open(f"{cg}/memory.current").read())/2**20, 1)}
startup_cpu = cpu()
time.sleep(3)
res = {"name": a.name, "image": a.image, "env": a.e, "workers": a.workers, "ready_s": round(ready, 2),
       "startup_cpu_s": round(startup_cpu/1e6, 2), "idle": mem(), "rounds": []}
def wrk(dur):
    o = sh(f"taskset -c 2-3 wrk -t2 -c{a.conc} -d{dur}s --timeout 30s -s {os.path.join(HERE, 'mixed.lua')} http://127.0.0.1:4000").stdout
    m = re.search(r"JSON (\{.*\})", o)
    if not m: sys.exit("wrk failed: " + o)
    return json.loads(m.group(1))
wrk(5)
for i in range(a.rounds):
    c0 = cpu(); w = wrk(a.dur); c1 = cpu()
    w["rps"] = round(w["requests"]/w["duration_s"], 1)
    w["cpu_ms_per_req"] = round((c1-c0)/1000/max(w["requests"], 1), 3)
    w["mem"] = mem()
    res["rounds"].append(w)
time.sleep(10)
res["after"] = mem()
sh(f"docker rm -f {CN}")
open(a.out, "a").write(json.dumps(res) + "\n")
print(json.dumps(res))
