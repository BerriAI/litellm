"""compare9.py <labelA> <labelB> [--all]: per-cell diff of the caller/operator/upstream/sink-visible observables of two
drive_sess runs, after normalizing per-run randomness (trace ids, uuids, label-specific session ids, Sentry/Datadog
baggage values, team ids). Prints every cell whose normalized observable differs, and the affinity summary."""
import json
import os
import re
import sys
from pathlib import Path

R4 = Path(os.environ.get("LPR_R4", "/Users/yucheng/rigs/lit11969-lpr/rfff0/vm/lpr/rb4b9"))
HEX32 = re.compile(r"^[0-9a-f]{32}$")
UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def load(label: str) -> dict:
    return json.loads((R4 / f"result-{label}-drive_sess.json").read_text())


def classify(value, cell: dict, label: str):
    if value is None or value == "":
        return value
    if isinstance(value, list):
        return [classify(v, cell, label) for v in value]
    v = str(value)
    caller = (cell.get("caller") or {}).get("trace")
    if v == cell.get("proxy_trace"):
        return "<proxy-trace>"
    if caller and v == caller:
        return "<caller-trace>"
    if v.startswith("lpr-"):
        return v.replace(label, "<L>")
    if HEX32.match(v):
        return "<hex32>"
    if UUID.match(v):
        return "<uuid>"
    return v


def norm_bag(b: str | None, label: str) -> str | None:
    if b is None:
        return None
    out = []
    for member in b.split(","):
        k, sep, v = member.partition("=")
        ks = k.strip()
        if ks.startswith(("sentry-", "_dd.", "dd.")) or UUID.match(v.strip()) or ks in ("litellm.team.id",) and UUID.match(v.strip()):
            v = "<v>"
        if ks == "litellm.team.alias" and v.startswith("lpr-"):
            v = "<alias>"
        if ks == "litellm.api_key.hash" and re.fullmatch(r"[0-9a-f]{64}", v.strip()):
            v = "<hash>"
        if ks == "litellm.metadata.user_api_key_alias" and v.startswith("lpr-"):
            v = "<keyalias>"
        out.append(f"{k}{sep}{v}")
    return ",".join(out).replace(label, "<L>")


ROUTE_TP = "00-6c707236726f7574657472616365aa01-6c70723673706e01-01"
TS_NAMES = {"lprroute=r1": "ROUTE_TS", "lprcaller=c1,vendor=v1": "CALLER_TS", "lprxpass=x1": "XPASS_TS"}


def tp_rel(tp: str | None, cell: dict) -> str | None:
    if not tp:
        return None
    parts = tp.split("-")
    if len(parts) != 4:
        return "malformed"
    c = cell.get("caller") or {}
    tid, ptid = parts[1], cell.get("proxy_trace")
    if c.get("xpass_tp") and tp == c["xpass_tp"]:
        return "xpass-exact" + ("(=caller)" if tp == c.get("traceparent") else "")
    if tp == ROUTE_TP:
        return "route-exact" + ("(=caller)" if tp == c.get("traceparent") else "")
    if tp == c.get("traceparent"):
        return "caller-exact"
    if tid == c.get("trace"):
        return "proxy-span@caller-trace" if tid == ptid else "caller-trace"
    if tid == ptid:
        return "proxy"
    if c.get("xpass_tp") and tid == c["xpass_tp"].split("-")[1]:
        return "xpass-trace"
    if tid == ROUTE_TP.split("-")[1]:
        return "route-trace"
    return "other"


def ts_name(ts: str | None) -> str | None:
    if ts is None:
        return None
    return TS_NAMES.get(ts, ts)


def norm_hdr(k: str, v: str, cell: dict, label: str) -> str:
    c = cell.get("caller") or {}
    if v == c.get("traceparent"):
        return "<caller-traceparent>"
    if k.lower() == "traceparent":
        return f"<tp:{tp_rel(v, cell)}>"
    if k.lower() == "baggage":
        return norm_bag(v, label)
    if k.lower() == "sentry-trace":
        return "<sentry-trace:" + str(len(v.split("-"))) + " parts>"
    return v.replace(label, "<L>")


def observable(cell: dict, label: str) -> dict:
    ups = sorted({(u["dest"], u["path"], norm_bag(u["baggage"], label), tuple(u["x_pass"]), tp_rel(u["traceparent"], cell),
                   ts_name(u.get("tracestate")))
                  for u in cell.get("upstream", []) if not (u["path"] or "").startswith("/.well-known")}, key=repr)
    spend = cell.get("spend_row")
    tags = None
    if spend:
        try:
            tags = sorted(t for t in json.loads(spend["request_tags"] or "[]") if not t.startswith("User-Agent"))
        except Exception:
            tags = spend["request_tags"]
    hooks = {}
    for e in cell.get("hook_events", []):
        if e["event"] in ("pre_call_hook", "log_success", "log_failure", "post_call_failure_hook"):
            s = {k: classify(v, cell, label) for k, v in (e.get("sess") or {}).items()
                 if v not in (None, "", []) and k not in ("litellm_trace_id", "metadata.trace_id", "litellm_metadata.trace_id", "slo.trace_id")}
            hooks.setdefault(e["event"], s)
    conv = sorted({str(classify(v, cell, label)) for s in cell.get("proxy_spans", []) for k, v in s["watched"].items()
                   if "conversation" in k or "session" in k})
    plug = [tuple((k, norm_hdr(k, v, cell, label)) for k, v in (u.get("raw_headers") or []))
            for u in cell.get("upstream", []) if u["dest"] == "plugin"]
    sf = cell.get("spans_full") or {}
    proxy_ids = {sp["trace"] for sp in sf.get("proxy", [])}
    spans = None
    if sf:
        spans = {"meta_trace_spans": sorted({sp["name"] for sp in sf.get("meta", [])}),
                 "http_trace_spans": sorted({sp["name"] for sp in sf.get("http", []) if sp["trace"] not in proxy_ids})
                 if (cell.get("caller") or {}).get("trace") != cell.get("proxy_trace") else "same-as-proxy",
                 "proxy_trace_spans": sorted({sp["name"] for sp in sf.get("proxy", [])})}
    return {
        "plugin_raw_headers": plug,
        "mcp": cell.get("mcp"),
        "sdk_spans": spans,
        "status": cell.get("status"),
        "error": (cell.get("error") or "")[:90] or None,
        "upstream": ups,
        "spend": None if not spend else {"session_id": classify(spend["session_id"], cell, label), "tags": tags,
                                          "status": spend["status"]},
        "hooks": hooks,
        "span_session": conv,
    }


def affinity(r: dict) -> dict:
    out = {}
    for prefix in ("s_aff_", "s_aff_ct", "s_affh_"):
        dests = [u["dest"] for t, c in r["cells"].items() if t.startswith(prefix) and (prefix != "s_aff_" or not t.startswith("s_aff_ct"))
                 for u in c.get("upstream", [])]
        out[prefix] = {d: dests.count(d) for d in sorted(set(dests))}
    return out


AFF = re.compile(r"^s_aff")


def main() -> None:
    a, b = sys.argv[1], sys.argv[2]
    ra, rb = load(a), load(b)
    shown = 0
    for tag in sorted(set(ra["cells"]) | set(rb["cells"])):
        if AFF.match(tag):
            continue
        ca, cb = ra["cells"].get(tag), rb["cells"].get(tag)
        if ca is None or cb is None:
            print(f"{tag}: only in {a if cb is None else b}")
            continue
        oa, ob = observable(ca, a), observable(cb, b)
        diff = {k for k in oa if oa[k] != ob[k]}
        if diff or "--all" in sys.argv:
            shown += 1
            print(f"== {tag}  differs in {sorted(diff)}")
            for k in sorted(diff) if diff else oa:
                print(f"   {a:>18}: {k} = {json.dumps(oa[k])[:600]}")
                print(f"   {b:>18}: {k} = {json.dumps(ob[k])[:600]}")
    print(f"-- {shown} differing cells of {len(set(ra['cells']) | set(rb['cells']))}")
    print(f"-- affinity {a}: {affinity(ra)}")
    print(f"-- affinity {b}: {affinity(rb)}")


main()
