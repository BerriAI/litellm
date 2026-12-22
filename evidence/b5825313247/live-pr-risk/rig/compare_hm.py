"""compare_hm.py <outdir>: head (a) vs merged tree (b), both with the setting set; listed values must match exactly."""
import json, re, sys
from collections import Counter
OUT = sys.argv[1]
res = json.load(open(f"{OUT}/results.json")); col = json.load(open(f"{OUT}/collected.json"))
P = "litellm.metadata.spend_logs_metadata."
def st(r):
    if not isinstance(r, dict): return r
    if "status" in r: return r["status"]
    return {k: v.get("status") for k, v in r.items() if isinstance(v, dict) and "status" in v}
def labels(rr, top):
    m = {"_": top}
    for k, v in (rr or {}).items():
        if isinstance(v, dict) and isinstance(v.get("trace"), str): m[k] = v["trace"]
    return m
def nm(n): return re.sub(r"(file-[A-Za-z0-9]+|batch_[a-f0-9]+)", "<id>", n)
same = diff = 0; lines = []
for name, r in res.items():
    a, b = r.get("a", {}), r.get("b", {})
    issues = []
    if st(a) != st(b): issues.append(f"status {st(a)} vs {st(b)}")
    la, lb = labels(a, r["trace"]), labels(b, r["trace"])
    for lab in set(la) | set(lb):
        sa = col["a"][name]["traces"].get(la.get(lab), []); sb = col["b"][name]["traces"].get(lb.get(lab), [])
        va = sorted(json.dumps({k: v for k, v in sp["attrs"].items() if k.startswith(P)}, sort_keys=True) for sp in sa if sp["kind"] == 2)
        vb = sorted(json.dumps({k: v for k, v in sp["attrs"].items() if k.startswith(P)}, sort_keys=True) for sp in sb if sp["kind"] == 2)
        if va != vb: issues.append(f"[{lab}] listed values differ a={va} b={vb}"[:400])
        ca = Counter(nm(sp["name"]) for sp in sa if not sp["name"].startswith("postgres.")); cb = Counter(nm(sp["name"]) for sp in sb if not sp["name"].startswith("postgres."))
        if ca != cb: issues.append(f"[{lab}] non-db span names only-a={dict(ca-cb)} only-b={dict(cb-ca)}")
    sa_ = sorted(json.dumps(x.get("slm"), sort_keys=True) for x in col["a"][name]["spend"]); sb_ = sorted(json.dumps(x.get("slm"), sort_keys=True) for x in col["b"][name]["spend"])
    if sa_ != sb_: issues.append(f"spend slm differ {sa_[:1]} vs {sb_[:1]}"[:300])
    if issues: diff += 1; lines.append(f"DIFF {name}"); lines += ["   - " + i for i in issues]
    else: same += 1; lines.append(f"SAME {name} status={st(b)}")
lines.append(f"head-vs-merged scenarios={len(res)} same={same} diff={diff}")
open(f"{OUT}/compare_head_vs_merged.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
