"""Second-pass checks over one cell dir: usage extra.py <out/cell-dir>

1. Secondary markers per scenario (SYS_<tag>_END system prompt, CALLERMD_<tag>_END caller metadata,
   TOOLDESC_<tag>_END tool description): which sinks hold each, base vs head.
2. Spend rows: for every scenario, the row's content columns (messages, response, proxy_server_request) and
   prompt/completion tokens and spend, base vs head, plus the full metadata key set diff.
3. Prometheus: series holding the scenario's label value (custom metadata label cells).
Writes <dir>/extra.json and <dir>/extra.txt.
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

D = Path(sys.argv[1])
CELLW = D.name.replace("-", "")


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


def load(side):
    col = json.loads((D / f"collected-{side}.json").read_text()) if (D / f"collected-{side}.json").exists() else {}
    client = json.loads((D / f"client-{side}.json").read_text()) if (D / f"client-{side}.json").exists() else {}
    return {
        "client": client,
        "wire": [json.dumps(e) for e in jl(f"wire-{side}.jsonl")],
        "cb": jl(f"cb-{side}.jsonl"),
        "sink": sink_items(side),
        "spend": col.get("spend") if isinstance(col.get("spend"), list) else [],
        "metrics": col.get("metrics") or "",
        "jaeger": col.get("jaeger") if isinstance(col.get("jaeger"), list) else [],
    }


def sink_items(side):
    items = []
    for e in jl(f"sink-{side}.jsonl"):
        b = e.get("body")
        got = b if isinstance(b, list) else (b.get("logs") or b.get("data") or [b]) if isinstance(b, dict) else []
        items += [x for x in got if isinstance(x, dict)]
    return items


def parse(v):
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return v
    return v


def keypaths(o, path=""):
    out = set()
    if isinstance(o, dict):
        for k, v in o.items():
            p = f"{path}.{k}"
            out.add(p)
            out |= keypaths(v, p)
    elif isinstance(o, list):
        for v in o:
            out |= keypaths(v, path + "[]")
    return out


def rows_for(S, alias):
    out = []
    for row in S["spend"]:
        md = parse(row.get("metadata")) or {}
        if isinstance(md, dict) and md.get("user_api_key_alias") == alias:
            out.append(row)
    return out


def summary(S, n):
    alias = f"{CELLW}-{n}"
    tag = f"{n}{CELLW}"
    marks = {"SYS": f"SYS_{tag}_END", "CALLERMD": f"CALLERMD_{tag}_END", "TOOLDESC": f"TOOLDESC_{tag}_END",
             "LABEL": f"lab-{tag}", "VSDOC": "VSDOC_lpr4x58679_END", "VSWORD": "mangosteen",
             "CF_BLOCKWORD": "zebracrossing", "CF_MASKWORD": "tangerine",
             "CITY": f"PRMCITY{tag}"}
    r = {"markers": {}}
    rows = rows_for(S, alias)
    cbs = [e for e in S["cb"] if e.get("alias") == alias]
    shared = {"VSDOC", "VSWORD", "CF_BLOCKWORD", "CF_MASKWORD"}
    sink_a = [json.dumps(x, default=str) for x in S["sink"] if (x.get("metadata") or {}).get("user_api_key_alias") == alias]
    jae_a = [json.dumps(t) for t in S["jaeger"]
             if any(tg.get("value") == alias for sp in t.get("spans", []) for tg in sp.get("tags", []))]
    prom_a = [l for l in S["metrics"].splitlines() if not l.startswith("#") and f'api_key_alias="{alias}"' in l]
    for mname, m in marks.items():
        where = []
        if mname not in shared and any(m in w for w in S["wire"]):
            where.append("wire")
        if any(m in x for x in sink_a):
            where.append("sink")
        if any(m in json.dumps(row, default=str) for row in rows):
            where.append("spend")
        if any(m in t for t in jae_a):
            where.append("jaeger")
        if any(m in l for l in prom_a) or (mname == "LABEL" and any(m in l for l in S["metrics"].splitlines() if not l.startswith("#"))):
            where.append("prom")
        r["markers"][mname] = where
    r["sink_n"] = len(sink_a)
    r["jaeger_traces"] = len(jae_a)
    r["spend_rows"] = []
    for row in rows:
        md = parse(row.get("metadata")) or {}
        r["spend_rows"].append({
            "status": row.get("status"),
            "messages": parse(row.get("messages")),
            "response": parse(row.get("response")),
            "proxy_server_request": parse(row.get("proxy_server_request")),
            "prompt_tokens": row.get("prompt_tokens"),
            "completion_tokens": row.get("completion_tokens"),
            "spend": row.get("spend"),
            "metadata_keys": sorted(keypaths(md)),
            "error_information": md.get("error_information") if isinstance(md, dict) else None,
        })
    lab = marks["LABEL"]
    r["prom_label_series"] = sorted({l.split("{", 1)[0] for l in S["metrics"].splitlines()
                                     if not l.startswith("#") and lab in l})
    return r


def trunc(v, n=160):
    s = json.dumps(v, default=str)
    return s if len(s) <= n else s[:n] + "..."


def main():
    B, H = load("base"), load("head")
    names = sorted(set(B["client"]) | set(H["client"]))
    out, txt = {}, []
    for n in names:
        rb, rh = summary(B, n), summary(H, n)
        out[n] = {"base": rb, "head": rh}
        lines = [n]
        for side, r in (("base", rb), ("head", rh)):
            mk = {k: v for k, v in r["markers"].items() if v}
            rows = [(x["status"], trunc(x["messages"], 60), trunc(x["response"], 60), trunc(x["proxy_server_request"], 120),
                     x["prompt_tokens"], x["completion_tokens"], x["spend"]) for x in r["spend_rows"]]
            lines.append(f"  {side}: markers={mk} prom_label={r['prom_label_series']} rows={rows}")
        mb = set().union(*[set(x["metadata_keys"]) for x in rb["spend_rows"]]) if rb["spend_rows"] else set()
        mh = set().union(*[set(x["metadata_keys"]) for x in rh["spend_rows"]]) if rh["spend_rows"] else set()
        if mb != mh:
            lines.append(f"  metadata keys only_base={sorted(mb - mh)[:30]} only_head={sorted(mh - mb)[:30]}")
        txt.append("\n".join(lines))
    (D / "extra.json").write_text(json.dumps(out, default=str, indent=1))
    (D / "extra.txt").write_text("\n".join(txt) + "\n")
    print("\n".join(txt))


main()
