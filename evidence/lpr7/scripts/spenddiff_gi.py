"""Column-by-column spend row diff (guardrail_information timing fields dropped), base vs head, per scenario: usage spenddiff.py <out/cell-dir> [scen,...]

Rows of one scenario are paired by (is_silent_experiment, model). Volatile columns (ids, times, hashes) are
dropped; metadata is compared as a flattened key->value map with volatile keys dropped.
"""
import json
import re
import sys
from pathlib import Path

D = Path(sys.argv[1])
ONLY = set(sys.argv[2].split(",")) if len(sys.argv) > 2 and sys.argv[2] else None
CELLW = D.name.replace("-", "")
VOL = {"request_id", "startTime", "endTime", "completionStartTime", "api_key", "session_id", "spend", "completion_tokens",
       "total_tokens", "request_duration_ms", "response_cost", "user_api_key", "litellm_call_id", "id", "created_at",
       "model_id", "updated_at"}
MVOL = ("user_api_key", "litellm_call_id", "spend_logs_metadata", "user_api_key_hash", "token", "response_cost",
        "additional_usage_values", "usage_object", "headers", "requester_ip", "_hidden", "litellm_overhead", "latency",
        "request_id", "key_hash", "model_id", "trace_id", "proxy_server_url", "attempted", "response_id",
        "completion_tokens", "total_tokens", "output_tokens", "api_base", "cost_breakdown", "model_info.id",
        "deployment", "_pre_call_executed_guardrails", "applied_guardrails")


def parse(v):
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return v
    return v


def flat(o, p=""):
    out = {}
    if isinstance(o, dict):
        for k, v in o.items():
            out.update(flat(v, f"{p}.{k}"))
    elif isinstance(o, list):
        out[p] = json.dumps(o, sort_keys=True, default=str)[:200]
    else:
        out[p] = o
    return out


def keypaths(o, p=""):
    out = set()
    if isinstance(o, dict):
        for k, v in o.items():
            out.add(f"{p}.{k}")
            out |= keypaths(v, f"{p}.{k}")
    elif isinstance(o, list):
        for v in o:
            out |= keypaths(v, p + "[]")
    return out


def rows(side):
    col = json.loads((D / f"collected-{side}.json").read_text())
    out = {}
    for r in col.get("spend") or []:
        md = parse(r.get("metadata")) or {}
        alias = md.get("user_api_key_alias") if isinstance(md, dict) else None
        if not alias or not alias.startswith(CELLW + "-"):
            continue
        n = alias.split("-", 1)[1]
        out.setdefault(n, []).append(r)
    return out


def key(r):
    md = parse(r.get("metadata")) or {}
    return (bool(md.get("is_silent_experiment")) if isinstance(md, dict) else False, r.get("model"), r.get("status"))


_GI_TIMING = ("start_time", "end_time", "duration")


def _drop_gi_timing(md):
    gi = md.get("guardrail_information") if isinstance(md, dict) else None
    if isinstance(gi, list):
        md["guardrail_information"] = [{k: v for k, v in g.items() if k not in _GI_TIMING} if isinstance(g, dict) else g for g in gi]
    return md


def norm(r):
    o = {}
    for k, v in r.items():
        if k in VOL:
            continue
        v = parse(v)
        if k == "metadata" and isinstance(v, dict):
            v = _drop_gi_timing(v)
            for fk, fv in flat(v).items():
                if not any(m in fk for m in MVOL):
                    o["metadata" + fk] = fv
        elif k in ("response", "proxy_server_request", "messages") and isinstance(v, (dict, list)) and v:
            o[k] = "content-free" if v in ({}, []) else "keys:" + ",".join(sorted(keypaths(v)))[:400]
        else:
            o[k] = re.sub(r"29\d\d\d", "PORT", json.dumps(v, sort_keys=True, default=str)[:300])
    return o


SA, SB = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("base", "head")
B, H = rows(SA), rows(SB)
for n in sorted(set(B) | set(H)):
    if ONLY and n not in ONLY:
        continue
    bb = {key(r): norm(r) for r in B.get(n, [])}
    hh = {key(r): norm(r) for r in H.get(n, [])}
    if set(bb) != set(hh):
        print(n, "row keys differ", sorted(map(str, bb)), sorted(map(str, hh)))
    for k in sorted(set(bb) & set(hh), key=str):
        a, b = bb[k], hh[k]
        diff = {c: (a.get(c), b.get(c)) for c in sorted(set(a) | set(b)) if a.get(c) != b.get(c)}
        print(n, "silent" if k[0] else "primary", k[1], k[2], "IDENTICAL" if not diff else "")
        for c, (x, y) in diff.items():
            print(f"     {c}: {SA}={str(x)[:140]!s} {SB}={str(y)[:140]!s}")
