"""compare.py <outdir> <mode unset|set>: base (a) vs head (b) parity on everything but the listed-key namespace."""
import json
import sys
from collections import Counter

OUT, MODE = sys.argv[1], sys.argv[2]
res = json.load(open(f"{OUT}/results.json"))
col = json.load(open(f"{OUT}/collected.json"))
P = "litellm.metadata.spend_logs_metadata."
VOLATILE_HDR = {"x-litellm-key-spend", "set-cookie", "cf-ray", "alt-svc", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens",
                "openai-processing-ms", "x-envoy-upstream-service-time", "x-request-id", "x-openai-proxy-wasm"}
lines = []
fails = []


def flat_status(r):
    if not isinstance(r, dict):
        return r
    if "status" in r:
        return r["status"]
    return {k: v.get("status") for k, v in r.items() if isinstance(v, dict) and "status" in v}


def hdrs(r):
    out = {}
    if not isinstance(r, dict):
        return out
    if "hdr_names" in r:
        out["_"] = sorted(set(r["hdr_names"]) - VOLATILE_HDR)
    for k, v in r.items():
        if isinstance(v, dict) and "hdr_names" in v:
            out[k] = sorted(set(v["hdr_names"]) - VOLATILE_HDR)
    return out


import re


def norm_name(n):
    return re.sub(r"(file-[A-Za-z0-9]+|batch_[a-f0-9]+)", "<id>", n)


def span_sig(spans, strip_listed):
    sig = Counter()
    keys = {}
    for sp in spans:
        sp = dict(sp, name=norm_name(sp["name"]))
        ks = frozenset(k for k in sp["attrs"] if not (strip_listed and k.startswith(P)))
        sig[(sp["name"], sp["kind"])] += 1
        keys.setdefault((sp["name"], sp["kind"]), []).append(ks)
    return sig, keys


for name, r in res.items():
    a, b = r.get("a", {}), r.get("b", {})
    ca, cb = col["a"][name], col["b"][name]
    issues = []
    if flat_status(a) != flat_status(b):
        issues.append(f"status a={flat_status(a)} b={flat_status(b)}")
    if hdrs(a) != hdrs(b):
        ha, hb = hdrs(a), hdrs(b)
        for k in set(ha) | set(hb):
            d1 = set(ha.get(k, [])) - set(hb.get(k, [])); d2 = set(hb.get(k, [])) - set(ha.get(k, []))
            if d1 or d2:
                issues.append(f"hdr[{k}] only-a={sorted(d1)} only-b={sorted(d2)}")
    for fld in ("body_keys", "sse_done", "is_error", "rpc_error", "tools", "events"):
        if isinstance(a, dict) and (a.get(fld) != b.get(fld)):
            issues.append(f"{fld} a={str(a.get(fld))[:80]} b={str(b.get(fld))[:80]}")
    # spans
    def labels(rr, top):
        m = {"_": top}
        if isinstance(rr, dict):
            for k, v in rr.items():
                if isinstance(v, dict) and isinstance(v.get("trace"), str):
                    m[k] = v["trace"]
        return m
    la, lb = labels(a, r["trace"]), labels(b, r["trace"])
    for lab in set(la) | set(lb):
        sa, sb = ca["traces"].get(la.get(lab), []), cb["traces"].get(lb.get(lab), [])
        siga, keysa = span_sig(sa, False)
        sigb, keysb = span_sig(sb, MODE == "set")
        if siga != sigb:
            issues.append(f"span names only-a={dict(siga - sigb)} only-b={dict(sigb - siga)}")
        for nk in set(keysa) & set(keysb):
            ua = frozenset().union(*keysa[nk]); ub = frozenset().union(*keysb[nk])
            if ua != ub:
                issues.append(f"span {nk[0]!r} attr keys only-a={sorted(ua - ub)[:6]} only-b={sorted(ub - ua)[:6]}")
        listed_a = [(sp["name"], k) for sp in sa for k in sp["attrs"] if k.startswith(P)]
        if listed_a:
            issues.append(f"BASE has listed attrs {listed_a[:3]}")
        listed_b_nonserver = [(sp["name"], k) for sp in sb if sp["kind"] != 2 for k in sp["attrs"] if k.startswith(P)]
        if listed_b_nonserver:
            issues.append(f"HEAD listed attrs on non-server spans {listed_b_nonserver[:3]}")
        if MODE == "unset":
            listed_b = [(sp["name"], k) for sp in sb for k in sp["attrs"] if k.startswith(P)]
            if listed_b:
                issues.append(f"HEAD stamped with setting unset {listed_b[:3]}")
    # spend rows
    def srow(rows):
        return sorted(json.dumps({k: x.get(k) for k in ("call_type", "status", "model", "slm", "applied")}, sort_keys=True) for x in rows)
    if srow(ca["spend"]) != srow(cb["spend"]):
        issues.append(f"spend rows differ a={srow(ca['spend'])[:2]} b={srow(cb['spend'])[:2]}")
    def prow(rows):
        return sorted(json.dumps({k: x.get(k) for k in ("kind", "call_type", "status", "slm", "applied_guardrails", "md_keys", "kw_keys", "lp_md_slm")}, sort_keys=True) for x in rows)
    if prow(ca["probe"]) != prow(cb["probe"]):
        pa, pb = prow(ca["probe"]), prow(cb["probe"])
        issues.append(f"probe rows differ n={len(pa)}/{len(pb)} first-diff a={[x for x in pa if x not in pb][:1]} b={[x for x in pb if x not in pa][:1]}")
    def wrow(rows):
        return sorted(json.dumps({k: x.get(k) for k in ("method", "path", "hdr_keys", "body_keys")}, sort_keys=True) for x in rows)
    if wrow(ca["wire"]) != wrow(cb["wire"]):
        issues.append(f"provider wire differs n={len(ca['wire'])}/{len(cb['wire'])} a={wrow(ca['wire'])[:1]} b={wrow(cb['wire'])[:1]}")
    head_vals = {}
    for t, spans in cb["traces"].items():
        for sp in spans:
            if sp["kind"] == 2:
                v = {k[len(P):]: x for k, x in sp["attrs"].items() if k.startswith(P)}
                if v:
                    head_vals[sp["name"]] = v
    counts = f"spans {sum(len(v) for v in ca['traces'].values())}/{sum(len(v) for v in cb['traces'].values())} spend {len(ca['spend'])}/{len(cb['spend'])} probe {len(ca['probe'])}/{len(cb['probe'])} wire {len(ca['wire'])}/{len(cb['wire'])}"
    verdict = "SAME" if not issues else "DIFF"
    lines.append(f"{verdict} {name:30s} status={flat_status(b)} {counts}")
    for i in issues:
        lines.append(f"     - {i}")
    if MODE == "set":
        for sn, v in head_vals.items():
            lines.append(f"     head {sn!r}: {json.dumps(v)[:300]}")
    if issues:
        fails.append(name)
lines.append(f"OTLP exports a={col['a']['otlp_exports_total']} b={col['b']['otlp_exports_total']} bytes a={col['a']['otlp_bytes_total']} b={col['b']['otlp_bytes_total']}")
lines.append(f"scenarios={len(res)} diff={len(fails)} {fails}")
open(f"{OUT}/compare.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
