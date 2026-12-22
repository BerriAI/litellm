"""Compare base vs head for one rig cell: usage compare.py <out/cell-dir> [--twins]

Prints a per-scenario table of every observable (client, outbound wire, admin callback hooks, guardrail,
generic_api sink, spend rows, Prometheus, Jaeger) and the symmetric difference of each sink's key-path set.
Writes the same to <dir>/compare.json and <dir>/compare.txt.
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

D = Path(sys.argv[1])
CELLW = D.name.replace("-", "")  # e.g. redact-1w -> redact1w
RESP_RE = re.compile(r"elp[a-z]{2,8}ip", re.IGNORECASE)
TWINS = {"s02": "s05", "s03": "s20", "s06": "s21", "s08": "s22", "s09": "s23", "s10": "s24", "s11": "s13",
         "s14": "s26", "s17": "s25", "s28": "s32", "s29": "s31", "s33": "s34", "s16": "s40", "s44": "s45", "s46": "s47",
         "e01": "e02", "e04": "e05", "e06": "e07", "e08": "e09", "e10": "e11", "e12": "e13", "e14": "e15",
         "e16": "e17", "e18": "e19", "e21": "e22", "e23": "e24", "e26": "e27", "e28": "e29", "e30": "e31",
         "e32": "e33", "e34": "e35", "e36": "e37", "p01": "p02", "p03": "p04", "p05": "p06", "p07": "p08",
         "v01": "v02", "c01": "c02", "c04": "c05", "o1": "s05", "i01": "i02", "s48": "s49", "s52": "s53", "s54": "s70", "s55": "s67", "s56": "s66", "s57": "s71", "s58": "s72", "s59": "s73", "s62": "s74", "s63": "s75", "s68": "s76"}
NOLOG = {"s02", "s03", "s06", "s07", "s08", "s09", "s10", "s11", "s14", "s15", "s16", "s17", "s18", "s27", "s28", "s29",
         "s33", "s42", "s44", "s46", "e01", "e04", "e06", "e08", "e10", "e12", "e14", "e16", "e18", "e20", "e21", "e23",
         "e26", "e28", "e30", "e32", "e34", "e36", "p01", "p03", "p05", "p07", "v01", "c01", "c04",
         "o1", "o2", "o3", "o5", "i01", "b01", "b02", "b03", "s48", "s50", "s51", "s52", "s54", "s55", "s56", "s57", "s58", "s59", "s62", "s63", "s68", "s69"}


def jl(p):
    p = D / p
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def scan(obj, marker):
    prompt, resp, paths = set(), set(), set()

    def walk(o, path, depth):
        if depth > 14:
            return
        if isinstance(o, str):
            s = o
            if marker in s:
                prompt.add(path)
            if RESP_RE.search(s):
                resp.add(path)
            # nested JSON strings
            if len(s) > 1 and s[0] in "{[":
                try:
                    walk(json.loads(s), path + "<json>", depth + 1)
                except Exception:
                    pass
            return
        if isinstance(o, dict):
            for k, v in o.items():
                p = f"{path}.{k}"
                paths.add(p)
                walk(v, p, depth + 1)
        elif isinstance(o, list):
            for v in o:
                paths.add(path + "[]")
                walk(v, path + "[]", depth + 1)

    walk(obj, "", 0)
    return prompt, resp, paths


def get(d, *ks):
    for k in ks:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def load_side(side):
    client = json.loads((D / f"client-{side}.json").read_text()) if (D / f"client-{side}.json").exists() else {}
    col = json.loads((D / f"collected-{side}.json").read_text()) if (D / f"collected-{side}.json").exists() else {}
    sink_payloads = []
    for e in jl(f"sink-{side}.jsonl"):
        b = e.get("body")
        items = b if isinstance(b, list) else (b.get("logs") or b.get("data") or [b]) if isinstance(b, dict) else []
        sink_payloads += [x for x in items if isinstance(x, dict)]
    return {
        "client": client,
        "wire": jl(f"wire-{side}.jsonl"),
        "cb": jl(f"cb-{side}.jsonl"),
        "guard": jl(f"guard-{side}.jsonl"),
        "sink": sink_payloads,
        "spend": col.get("spend") if isinstance(col.get("spend"), list) else [],
        "metrics": col.get("metrics") or "",
        "jaeger": col.get("jaeger") if isinstance(col.get("jaeger"), list) else [],
    }


def summarize(S, n):
    alias = f"{CELLW}-{n}"
    marker = f"PRM_{n}{CELLW}_END"
    r = {}
    cl = S["client"].get(n, [])
    r["client"] = {"status": [c.get("status") for c in cl], "answer_marker": [c.get("answer_has_resp_marker") for c in cl],
                   "headers": sorted(set().union(*[set(c.get("headers") or []) for c in cl])) if cl else []}
    # wire
    w = [e for e in S["wire"] if marker in (e.get("body") or "")]
    norm = []
    for e in w:
        try:
            body = json.loads(e["body"])
        except Exception:
            body = e.get("body")
        hdr = {k.lower(): v for k, v in (e.get("headers") or {}).items()
               if k.lower() not in ("x-stainless-retry-count", "x-stainless-read-timeout")}
        norm.append({"method": e.get("method"), "path": e.get("path"), "headers": hdr, "body": body})
    r["wire"] = {"count": len(w), "norm": norm}
    # admin callback
    hooks = defaultdict(lambda: {"n": 0, "prompt": set(), "resp": set(), "paths": set(), "seen": None})
    for e in S["cb"]:
        if e.get("alias") != alias:
            continue
        h = hooks[e["hook"]]
        h["n"] += 1
        h["prompt"] |= set(e.get("prompt_paths") or [])
        h["resp"] |= set(e.get("resp_paths") or [])
        h["paths"] |= set(e.get("paths") or [])
        if h["seen"] is None:
            h["seen"] = {k: v for k, v in (e.get("seen") or {}).items() if k != "top_keys"}
            h["top_keys"] = (e.get("seen") or {}).get("top_keys")
    r["cb"] = dict(hooks)
    r["guard"] = [{k: v for k, v in g.items() if k != "ts"} for g in S["guard"] if g.get("alias") == alias]
    # sink
    sp = [p for p in S["sink"] if get(p, "metadata", "user_api_key_alias") == alias]
    pr, rs, pa = set(), set(), set()
    for p in sp:
        a, b, c = scan(p, marker)
        pr |= a; rs |= b; pa |= c
    r["sink"] = {"n": len(sp), "prompt": pr, "resp": rs, "paths": pa,
                 "status": sorted({str(p.get("status")) for p in sp}),
                 "tokens": [p.get("total_tokens") for p in sp]}
    # spend
    rows = []
    for row in S["spend"]:
        md = row.get("metadata")
        if isinstance(md, str):
            try:
                md = json.loads(md)
            except Exception:
                md = {}
        if (md or {}).get("user_api_key_alias") == alias:
            rows.append(row)
    pr, rs, pa = set(), set(), set()
    for row in rows:
        a, b, c = scan(row, marker)
        pr |= a; rs |= b; pa |= c
    psr = []
    for row in rows:
        v = row.get("proxy_server_request")
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except Exception:
                v = {}
        psr.append((v or {}).get("no-log") if isinstance(v, dict) else None)
    r["spend"] = {"n": len(rows), "status": [row.get("status") for row in rows], "prompt": pr, "resp": rs, "paths": pa,
                  "stored_no_log": psr, "spend>0": [bool(row.get("spend")) for row in rows],
                  "tokens": [row.get("total_tokens") for row in rows],
                  "prompt_tokens": [row.get("prompt_tokens") for row in rows],
                  "spend_val": [row.get("spend") for row in rows],
                  "sys_marker": any(f"SYS_{n}{CELLW}_END" in json.dumps(row, default=str) for row in rows)}
    # prometheus
    lines = [l for l in S["metrics"].splitlines() if f'api_key_alias="{alias}"' in l and not l.startswith("#")]
    metric_vals = defaultdict(float)
    for l in lines:
        name = l.split("{", 1)[0]
        try:
            metric_vals[name] += float(l.rsplit(" ", 1)[1])
        except Exception:
            pass
    r["prom"] = {"names": sorted(metric_vals), "requests": metric_vals.get("litellm_requests_metric_total", 0.0),
                 "failed": metric_vals.get("litellm_proxy_failed_requests_metric_total", 0.0)}
    # jaeger: traces with any span tag == alias
    traces = []
    for t in S["jaeger"]:
        if any(tag.get("value") == alias for s in t.get("spans", []) for tag in s.get("tags", [])):
            traces.append(t)
    pr, rs = set(), set()
    span_keys = defaultdict(set)
    names = Counter()
    for t in traces:
        for s in t.get("spans", []):
            names[s.get("operationName")] += 1
            for tag in s.get("tags", []):
                span_keys[s.get("operationName")].add(tag.get("key"))
                v = tag.get("value")
                if isinstance(v, str):
                    if marker in v:
                        pr.add(f"{s.get('operationName')}:{tag.get('key')}")
                    if RESP_RE.search(v):
                        rs.add(f"{s.get('operationName')}:{tag.get('key')}")
            for lg in s.get("logs", []):
                for f in lg.get("fields", []):
                    v = f.get("value")
                    if isinstance(v, str) and marker in v:
                        pr.add(f"{s.get('operationName')}:log:{f.get('key')}")
    r["jaeger"] = {"traces": len(traces), "spans": dict(names), "prompt": pr, "resp": rs,
                   "keys": {k: sorted(v) for k, v in span_keys.items()}}
    return r


REPORTERS = ("log_success_event", "log_failure_event", "async_log_success_event", "async_log_failure_event",
             "log_post_api_call")


def brief(r):
    cb = r["cb"]
    cbs = ",".join(f"{h}:{v['n']}" for h, v in sorted(cb.items()))
    leak = sorted({h for h, v in cb.items() if h in REPORTERS and (v["prompt"] or v["resp"])})
    return (f"st={r['client']['status']} wire={r['wire']['count']} cb[{cbs}] cbLeak={leak or '-'} "
            f"sink={r['sink']['n']}/{'P' if r['sink']['prompt'] else '-'}{'R' if r['sink']['resp'] else '-'} "
            f"spend={r['spend']['n']}{r['spend']['status']}/{'P' if r['spend']['prompt'] else '-'}{'R' if r['spend']['resp'] else '-'}"
            f"/pt={r['spend']['prompt_tokens']}"
            f"{'/cost=' + str(r['spend']['spend_val']) if 'failure' in r['spend']['status'] else ''}"
            f"/nolog={r['spend']['stored_no_log']} prom={r['prom']['requests']:.0f}/{r['prom']['failed']:.0f} "
            f"jaeger={r['jaeger']['traces']}/{'P' if r['jaeger']['prompt'] else '-'}{'R' if r['jaeger']['resp'] else '-'}")


def normp(p):
    p = re.sub(r"0x[0-9a-f]+", "0x", p)
    p = re.sub(r"\b315[0-2]\d\b", "PORT", p)
    p = re.sub(r"\('OpenTelemetry', \d+", "('OpenTelemetry', N", p)
    return p


def setdiff(a, b):
    a, b = {normp(x) for x in a}, {normp(x) for x in b}
    return {"only_base": sorted(a - b), "only_head": sorted(b - a)}


def main():
    B, H = load_side("base"), load_side("head")
    names = sorted(set(B["client"]) | set(H["client"]))
    out, txt = {}, []
    for n in names:
        rb, rh = summarize(B, n), summarize(H, n)
        diffs = {}
        if rb["wire"]["norm"] != rh["wire"]["norm"]:
            wb = [(x["method"], x["path"], x["body"], x["headers"]) for x in rb["wire"]["norm"]]
            wh = [(x["method"], x["path"], x["body"], x["headers"]) for x in rh["wire"]["norm"]]
            diffs["wire"] = {"base": wb, "head": wh}
        for sink in ("sink", "spend"):
            d = setdiff(rb[sink]["paths"], rh[sink]["paths"])
            if d["only_base"] or d["only_head"]:
                diffs[f"{sink}_paths"] = d
        for h in set(rb["cb"]) | set(rh["cb"]):
            pb = rb["cb"].get(h, {}).get("paths", set())
            ph = rh["cb"].get(h, {}).get("paths", set())
            d = setdiff(pb, ph)
            if d["only_base"] or d["only_head"]:
                diffs[f"cb_{h}_paths"] = {"only_base": d["only_base"][:60], "only_head": d["only_head"][:60],
                                          "n_only_base": len(d["only_base"]), "n_only_head": len(d["only_head"])}
            sb = rb["cb"].get(h, {}).get("seen")
            sh = rh["cb"].get(h, {}).get("seen")
            if sb != sh:
                diffs[f"cb_{h}_seen"] = {"base": sb, "head": sh}
            if rb["cb"].get(h, {}).get("prompt") != rh["cb"].get(h, {}).get("prompt"):
                diffs[f"cb_{h}_prompt_paths"] = {"base": sorted(rb["cb"].get(h, {}).get("prompt", set())),
                                                  "head": sorted(rh["cb"].get(h, {}).get("prompt", set()))}
            if rb["cb"].get(h, {}).get("resp") != rh["cb"].get(h, {}).get("resp"):
                diffs[f"cb_{h}_resp_paths"] = {"base": sorted(rb["cb"].get(h, {}).get("resp", set())),
                                                "head": sorted(rh["cb"].get(h, {}).get("resp", set()))}
        if rb["prom"]["names"] != rh["prom"]["names"]:
            diffs["prom_names"] = setdiff(rb["prom"]["names"], rh["prom"]["names"])
        jk = setdiff([f"{k}:{x}" for k, v in rb["jaeger"]["keys"].items() for x in v],
                     [f"{k}:{x}" for k, v in rh["jaeger"]["keys"].items() for x in v])
        if jk["only_base"] or jk["only_head"]:
            diffs["jaeger_keys"] = jk
        if rb["guard"] != rh["guard"]:
            diffs["guard"] = {"base": rb["guard"], "head": rh["guard"]}
        if rb["client"]["headers"] != rh["client"]["headers"]:
            diffs["client_headers"] = setdiff(rb["client"]["headers"], rh["client"]["headers"])
        line_b, line_h = brief(rb), brief(rh)
        txt.append(f"{n}{' NOLOG' if n in NOLOG else ''}\n  base: {line_b}\n  head: {line_h}\n  "
                   f"same_brief={line_b == line_h} diff_keys={sorted(diffs)}")
        out[n] = {"base": rb, "head": rh, "diffs": diffs}
    # twin check on head: no-log event vs header-redacted event, path sets
    tw = {}
    for a, b in TWINS.items():
        if a in out and b in out:
            ra, rb_ = out[a]["head"], out[b]["head"]
            entry = {}
            for sink in ("sink", "spend"):
                entry[sink] = setdiff(rb_[sink]["paths"], ra[sink]["paths"])
            for h in set(ra["cb"]) | set(rb_["cb"]):
                d = setdiff(rb_["cb"].get(h, {}).get("paths", set()), ra["cb"].get(h, {}).get("paths", set()))
                if d["only_base"] or d["only_head"]:
                    entry[f"cb_{h}"] = {"only_header_twin": d["only_base"][:40], "only_nolog": d["only_head"][:40]}
            entry["jaeger_spans"] = {"header_twin": rb_["jaeger"]["spans"], "nolog": ra["jaeger"]["spans"]}
            tw[f"{a}~{b}"] = entry
    out["_twins_head"] = tw
    (D / "compare.json").write_text(json.dumps(out, default=lambda o: sorted(o) if isinstance(o, set) else str(o), indent=1))
    (D / "compare.txt").write_text("\n".join(txt) + "\n")
    print("\n".join(txt))


main()
