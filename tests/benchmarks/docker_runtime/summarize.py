import json,statistics as S,collections,sys
g=collections.defaultdict(list)
for l in open(sys.argv[1]):
    d=json.loads(l)
    if len(d['rounds'])==2: g[d['name']].append(d)
print(f"{'name':22}{'n':>3} {'ready med/min':>14} {'idleRSS':>8}{'loadRSS':>8} {'rps med/max':>12} {'cpu/req med/min':>16}")
for n,ds in g.items():
    rd=[d['ready_s'] for d in ds]; rs=[r for d in ds for r in d['rounds']]
    rp=[r['rps'] for r in rs]; c=[r['cpu_ms_per_req'] for r in rs]
    print(f"{n:22}{len(ds):>3} {S.median(rd):>7.2f}/{min(rd):<6.2f} {S.median([d['idle']['rss_mb'] for d in ds]):>8.1f}{S.median([d['after']['rss_mb'] for d in ds]):>8.1f} {S.median(rp):>6.1f}/{max(rp):<5.1f} {S.median(c):>8.2f}/{min(c):<6.2f} rps/run {[round(S.mean(r['rps'] for r in d['rounds'])) for d in ds]} errs {sum(r['errors'] for r in rs)}")
