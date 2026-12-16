"""relaytab9.py <dir> <label>...: per relay/MCP/A2A cell, status and each upstream hop's baggage, traceparent relation and tracestate."""
import json, re, sys
d, labels = sys.argv[1], sys.argv[2:]
import os
CELLS = sys_cells = [c for c in os.environ.get("CELLS", "").split(",") if c]
res = {}
for lab in labels:
    try:
        res[lab] = json.load(open(f"{d}/result-{lab}-drive_sess.json"))["cells"]
    except FileNotFoundError:
        res[lab] = {}
sys.path.insert(0, "/Users/yucheng/rigs/lit11969-lpr/ra807")
ROUTE_TP = "00-6c707236726f7574657472616365aa01-6c70723673706e01-01"
TS_NAMES = {"lprroute=r1": "ROUTE_TS", "lprcaller=c1,vendor=v1": "CALLER_TS", "lprxpass=x1": "XPASS_TS"}
def tprel(u, cell):
    tp = u.get("traceparent")
    if not tp: return "-"
    parts = tp.split("-")
    if len(parts) != 4: return "malformed"
    c = cell.get("caller") or {}
    tid, ptid = parts[1], cell.get("proxy_trace")
    if c.get("xpass_tp") and tp == c["xpass_tp"]: return "xpass-exact" + ("(=caller)" if tp == c.get("traceparent") else "")
    if tp == ROUTE_TP: return "route-exact" + ("(=caller)" if tp == c.get("traceparent") else "")
    if tp == c.get("traceparent"): return "caller-exact"
    if tid == c.get("trace"): return "proxy@caller" if tid == ptid else "caller-trace"
    if tid == ptid: return "proxy"
    return "other"
def tsn(v):
    return "-" if v is None else TS_NAMES.get(v, v)[:40]
def bag(v):
    if v is None: return "None"
    v = re.sub(r"(sentry-[a-z_]+)=[^,]*", r"\1", v)
    v = re.sub(r"(sentry-[a-z_]+,)+sentry-[a-z_]+", "<sentry*>", v)
    v = v.replace("lpr.caller=1,user.id=caller-user,session.id=lpr-sid-relay,litellm.team.id=caller-team", "CALLER")
    v = v.replace("lpr.xpass=1,session.id=lpr-sid-xpass", "XPASS")
    return v[:60]
for c in CELLS:
    row = []
    for lab in labels:
        cell = res[lab].get(c)
        if not cell:
            row.append("n/a"); continue
        ups = cell.get("upstream") or []
        hops = sorted({f"{u['dest']}:{bag(u.get('baggage'))}|tp={tprel(u, cell)}|ts={tsn(u.get('tracestate'))}" for u in ups if not (u.get('path') or '').startswith('/.well-known')})
        row.append(f"{cell['status']} " + (";".join(hops) if hops else "no-upstream"))
    print(f"{c:20s} " + "  ||  ".join(row))
