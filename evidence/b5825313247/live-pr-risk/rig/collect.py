"""collect.py <outdir> <variant>: join results.json with spans (OTLP recorder logs), spend rows, probe rows, provider wire."""
import json
import os
import subprocess
import sys
from collections import defaultdict

OUT, VARIANT = sys.argv[1], sys.argv[2]
R = os.path.expanduser("~/rig-lpr93b")
res = json.load(open(f"{OUT}/results.json"))
PG = {"a": os.environ.get("RIG_PG_a", "lpr93b-pg-a"), "b": os.environ.get("RIG_PG_b", "lpr93b-pg-b")}


def traces_of(obj, acc):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "trace" and isinstance(v, str):
                acc.add(v)
            else:
                traces_of(v, acc)
    return acc


def val(v):
    if not v:
        return None
    k, x = next(iter(v.items()))
    if k == "arrayValue":
        return [val(i) for i in x.get("values", [])]
    return x


def spans_by_trace(side, wanted):
    out = defaultdict(list)
    exports = 0
    nbytes = 0
    path = f"{R}/logs/otlp-{side}.jsonl"
    for line in open(path):
        r = json.loads(line)
        exports += 1
        nbytes += len(r["body"])
        try:
            b = json.loads(r["body"])
        except Exception:
            continue
        for rs in b.get("resourceSpans", []):
            for ss in rs.get("scopeSpans", []):
                for sp in ss.get("spans", []):
                    t = (sp.get("traceId") or "").lower()
                    if t in wanted:
                        attrs = {a["key"]: val(a.get("value")) for a in sp.get("attributes", [])}
                        out[t].append({"name": sp.get("name"), "kind": sp.get("kind"), "attrs": attrs,
                                       "start": int(sp.get("startTimeUnixNano", 0)), "end": int(sp.get("endTimeUnixNano", 0)),
                                       "status": (sp.get("status") or {}).get("code"),
                                       "events": [e.get("name") for e in sp.get("events", [])]})
    return out, exports, nbytes


def jaeger_spans(side, wanted):
    import urllib.request
    port = 24703 if side == "a" else 24705
    out = defaultdict(list)
    kinds = {"server": 2, "internal": 1, "client": 3, "producer": 4, "consumer": 5}
    for t in wanted:
        try:
            d = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/traces/{t}", timeout=10))
        except Exception:
            continue
        for tr in d.get("data", []):
            for sp in tr.get("spans", []):
                tags = {x["key"]: x["value"] for x in sp.get("tags", [])}
                kind = kinds.get(str(tags.pop("span.kind", "internal")), 1)
                out[t].append({"name": sp["operationName"], "kind": kind, "attrs": {k: v for k, v in tags.items() if not k.startswith("otel.") and k not in ("error", "internal.span.format")},
                               "start": sp["startTime"] * 1000, "end": (sp["startTime"] + sp["duration"]) * 1000, "status": 2 if tags.get("error") else None, "events": []})
    return out


def spend_rows(side):
    q = ("select coalesce(json_agg(json_build_object('request_id', request_id, 'call_type', call_type, 'status', status, "
         "'model', model, 'slm', metadata->'spend_logs_metadata', 'applied', metadata->'applied_guardrails', 'api_base', api_base)), '[]') "
         'from "LiteLLM_SpendLogs"')
    p = subprocess.run(["docker", "exec", PG[side], "psql", "-U", "llmproxy", "-d", "litellm", "-At", "-c", q], capture_output=True, text=True)
    try:
        return json.loads(p.stdout or "[]")
    except Exception:
        return [{"error": p.stderr[:300]}]


def jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


collected = {}
for side in ("a", "b"):
    wanted = set()
    for name, r in res.items():
        traces_of({"trace": r["trace"], **{k: v for k, v in r.get(side, {}).items()}}, wanted)
    spans, exports, nbytes = spans_by_trace(side, wanted)
    if os.environ.get("RIG_JAEGER"):
        spans = jaeger_spans(side, wanted)
    rows = spend_rows(side)
    probe = jsonl(f"{R}/logs/probe-{VARIANT}-{side}.jsonl")
    wire = jsonl(f"{R}/logs/prov-{side}.jsonl")
    collected[side] = {"otlp_exports_total": exports, "otlp_bytes_total": nbytes}
    for name, r in res.items():
        tag = r["tag"]
        ts = sorted(traces_of({"trace": r["trace"], **r.get(side, {})}, set()))
        sub = {"traces": {t: spans.get(t, []) for t in ts}}
        sub["spend"] = [x for x in rows if tag in json.dumps(x)]
        sub["probe"] = [x for x in probe if tag in json.dumps(x)]
        w = [x for x in wire if tag in x.get("body", "")]
        sub["wire"] = [{"method": x["method"], "path": x["path"].split("?")[0], "hdr_keys": sorted(k.lower() for k in x["headers"]),
                        "body_keys": sorted(json.loads(x["body"]).keys()) if x["body"].startswith("{") else None,
                        "body_len": len(x["body"])} for x in w]
        collected[side][name] = sub
json.dump(collected, open(f"{OUT}/collected.json", "w"), indent=1)
print("collected", {s: (collected[s]["otlp_exports_total"], collected[s]["otlp_bytes_total"]) for s in ("a", "b")})
