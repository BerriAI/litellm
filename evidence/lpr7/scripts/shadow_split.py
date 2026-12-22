"""Per scenario and side, which destinations logged the primary call and which logged each silent-model shadow call.

usage: shadow_split.py <out/cell-dir> [scen,...]

Destinations: lpr_cb (admin callback, async_log_success_event / async_log_failure_event), generic_api sink, Langfuse
(OTLP to the sink), Datadog (agent mode to the sink), Jaeger (OTel), Prometheus (litellm_requests_metric_total and
litellm_proxy_total_requests_metric_total by requested_model), spend rows, and the provider wire (requests holding the
scenario's prompt marker, by model in the body). Every call is classified by its model group. Also prints the
x-litellm-disable-callbacks value each callback event saw. Writes <dir>/shadow-split.json and prints a table.
"""
import base64
import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

D = Path(sys.argv[1])
ONLY = set(sys.argv[2].split(",")) if len(sys.argv) > 2 and sys.argv[2] else None
CELLW = D.name.replace("-", "")
ALIAS_RE = re.compile(re.escape(CELLW) + r"-([a-z]\d+[a-z]*)")
PRIMARY = {"gpt-silent", "gpt-silent2", "claude-silent", "gpt-silent-bad", "gpt-silent-slow", "gpt-mini", "claude-haiku", "slow-silent", "gpt-silent-gg", "claude-silent-c", "gpt-silent-gem"}


def role(model_group):
    if model_group is None:
        return "?"
    return "P" if model_group in PRIMARY else f"S:{model_group}"


def jl(name):
    p = D / name
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def decode_sink(side):
    gen, lf, dd = [], [], []
    for e in jl(f"sink-{side}.jsonl"):
        path, body = e["path"], e["body"]
        if path.startswith("/log"):
            items = body if isinstance(body, list) else (body.get("logs") or body.get("data") or [body]) if isinstance(body, dict) else []
            gen += [x for x in items if isinstance(x, dict)]
            continue
        raw = base64.b64decode(body["raw_b64"]) if isinstance(body, dict) and "raw_b64" in body else json.dumps(body).encode()
        enc = {k.lower(): v for k, v in e["headers"].items()}.get("content-encoding", "")
        if enc == "gzip" or raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        if "otel" in path or "traces" in path:
            from google.protobuf.json_format import MessageToDict
            from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
            req = ExportTraceServiceRequest()
            req.ParseFromString(raw)
            for rs in MessageToDict(req).get("resourceSpans", []):
                for ss in rs.get("scopeSpans", []):
                    for s in ss.get("spans", []):
                        attrs = {a["key"]: next(iter(a.get("value", {}).values()), None) for a in s.get("attributes", [])}
                        lf.append({"name": s.get("name"), "attrs": attrs, "text": json.dumps(s)})
        elif "/api/v2/logs" in path:
            d = json.loads(raw)
            for x in d if isinstance(d, list) else [d]:
                msg = x.get("message") if isinstance(x, dict) else None
                try:
                    msg = json.loads(msg) if isinstance(msg, str) else msg
                except Exception:
                    pass
                dd.append(msg if isinstance(msg, dict) else {"raw": x})
    return gen, lf, dd


def analyze(side):
    out = defaultdict(lambda: defaultdict(Counter))
    disable_seen = defaultdict(set)
    for e in jl(f"cb-{side}.jsonl"):
        m = ALIAS_RE.search(str(e.get("alias") or ""))
        if not m or e.get("hook") not in ("async_log_success_event", "async_log_failure_event"):
            continue
        n = m.group(1)
        seen = e.get("seen") or {}
        out[n]["cb"][role(seen.get("model_group")) + ("/fail" if "failure" in e["hook"] else "")] += 1
        disable_seen[(n, role(seen.get("model_group")))].add(json.dumps((seen.get("psr") or {}).get("disable")))
    gen, lf, dd = decode_sink(side)
    for x in gen:
        m = ALIAS_RE.search(str((x.get("metadata") or {}).get("user_api_key_alias") or ""))
        if m:
            out[m.group(1)]["generic_api"][role(x.get("model_group")) + ("/fail" if x.get("status") == "failure" else "")] += 1
    for s in lf:
        m = ALIAS_RE.search(s["text"])
        if m:
            silent = str(s["attrs"].get("langfuse.observation.metadata.is_silent_experiment")) == "True"
            out[m.group(1)]["langfuse"][("S:" if silent else "P:") + str(s["attrs"].get("langfuse.observation.model.name"))] += 1
    dd_seen = set()
    for x in dd:
        m = ALIAS_RE.search(json.dumps(x, default=str))
        key = (x.get("id"), x.get("model_group"), x.get("status"))
        if m and key not in dd_seen:  # the Datadog agent-mode logger re-sends its queue; count each logged call once
            dd_seen.add(key)
            out[m.group(1)]["datadog"][role(x.get("model_group")) + ("/fail" if x.get("status") == "failure" else "")] += 1
    col = json.loads((D / f"collected-{side}.json").read_text()) if (D / f"collected-{side}.json").exists() else {}
    t0 = min((D / f"tree-{x}.txt").stat().st_mtime for x in ("base", "head") if (D / f"tree-{x}.txt").exists()) - 5
    for t in col.get("jaeger") or []:
        for s in t.get("spans", []):
            if s.get("startTime", 0) / 1e6 < t0:  # Jaeger keeps spans of earlier runs of the same cell name
                continue
            tags = {tg["key"]: tg["value"] for tg in s.get("tags", [])}
            m = ALIAS_RE.search(str(tags.get("metadata.user_api_key_alias") or ""))
            if m and s.get("operationName") == "litellm_request":
                out[m.group(1)]["jaeger"][role(tags.get("litellm.model_group"))] += 1
    for line in (col.get("metrics") or "").splitlines():
        if line.startswith("#") or "api_key_alias=" not in line:
            continue
        name = line.split("{", 1)[0]
        if name not in ("litellm_proxy_total_requests_metric_total", "litellm_requests_metric_total"):
            continue
        m = ALIAS_RE.search(line)
        rm = re.search(r'requested_model="([^"]*)"', line) or re.search(r'model_group="([^"]*)"', line) or re.search(r'model="([^"]*)"', line)
        if m:
            try:
                v = float(line.rsplit(" ", 1)[1])
            except Exception:
                v = 0
            out[m.group(1)]["prom:" + name.replace("litellm_", "").replace("_metric_total", "")][role(rm.group(1) if rm else None)] += int(v)
    for r in col.get("spend") or []:
        md = r.get("metadata")
        md = json.loads(md) if isinstance(md, str) else (md or {})
        m = ALIAS_RE.search(str(md.get("user_api_key_alias") or ""))
        if m:
            out[m.group(1)]["spend"][role(r.get("model_group")) + ("/fail" if r.get("status") == "failure" else "")] += 1
    for w in jl(f"wire-{side}.jsonl") + jl(f"awire-{side}.jsonl") + jl(f"gwire-{side}.jsonl"):
        b = w.get("body") or ""
        m = re.search(r"PRM_([a-z]\d+)" + re.escape(CELLW) + "_END", b)
        if not m:
            continue
        try:
            model = json.loads(b).get("model") or w.get("path", "").split("?")[0].rsplit("/", 1)[-1]
        except Exception:
            model = "?"
        out[m.group(1)]["wire"][str(model)] += 1
    return out, disable_seen


res = {}
SIDES = [x for x in ("base", "head", "prev") if (D / f"cb-{x}.jsonl").exists()]
for side in SIDES:
    o, ds = analyze(side)
    res[side] = {n: {dest: dict(c) for dest, c in v.items()} for n, v in o.items()}
    res[side + "_disable_seen"] = {f"{n}|{r}": sorted(v) for (n, r), v in ds.items()}
(D / "shadow-split.json").write_text(json.dumps(res, indent=1, sort_keys=True))
client = {s: json.loads((D / f"client-{s}.json").read_text()) if (D / f"client-{s}.json").exists() else {} for s in SIDES}
names = sorted(set().union(*[set(res[s]) for s in SIDES], *[set(client[s]) for s in SIDES]))
DESTS = ("cb", "generic_api", "langfuse", "datadog", "jaeger", "prom:proxy_total_requests", "prom:requests", "spend", "wire")
for n in names:
    if ONLY and n not in ONLY:
        continue
    st = {s: [c.get("status") for c in client[s].get(n, [])] for s in SIDES}
    print(f"== {n}  status " + " ".join(f"{s}={st[s]}" for s in SIDES))
    for dest in DESTS:
        vals = {s: res[s].get(n, {}).get(dest, {}) for s in SIDES}
        if any(vals.values()):
            flag = "" if vals["base"] == vals["head"] else "   <-- head differs from base"
            if "prev" in vals and vals["prev"] != vals["head"]:
                flag += "   <-- head differs from prev"
            print(f"   {dest:26s} " + "  ".join(f"{s}={json.dumps(vals[s], sort_keys=True)}" for s in SIDES) + flag)
    for side in SIDES:
        seen = {k.split("|", 1)[1]: v for k, v in res[side + "_disable_seen"].items() if k.split("|", 1)[0] == n}
        if seen:
            print(f"   disable header seen by callback, {side}: {seen}")
