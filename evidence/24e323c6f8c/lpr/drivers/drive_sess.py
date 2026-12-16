"""drive_sess.py <label> <out.json> [cells]

Cells for the two runtime changes at b4b952adc15 against the proxy on :15900:
  s_*  every caller of _session_id_from_baggage: chat, /v1/messages, /v1/responses, streaming, explicit session
       sources beside a baggage session.id, the complexity-router child session (x-parent-session-id), session
       affinity routing on a two-deployment group, count_tokens routing, A2A, and hostile baggage shapes;
  t_*/q_*  request_tag_mappings (plain and `required`);
  r_*  every relay that copies caller headers, x-pass-baggage, route-configured baggage, preserve_trace_context,
       repeated and non-ASCII baggage;
  m_*/a_*  MCP extra_headers/static_headers baggage and A2A static_headers/extra_headers baggage.
For each cell it records the status, what each recorder saw go upstream (baggage, traceparent, x-pass headers), the
probe callback's per-hook session fields, the spend row (session_id, tags) and the proxy spans' session attributes.
Every prompt carries a marker ``lpr-<cell>.``."""
import hashlib
import json
import secrets
import subprocess
import sys
import time
from pathlib import Path

import httpx

PROXY = "http://127.0.0.1:15900"
JAEGER = "http://127.0.0.1:15903"
RIG = Path("/home/yucheng_berri_ai/w/wt-lit11969-lpr9-58ff91dd/.cvm-out/lpr")
R4 = RIG / "rb4b9"
WIRES = {name: R4 / f"wire-{name}.jsonl" for name in
         ("anthropic", "openai", "openai2", "cursor", "mcp", "mcp2", "mcp3", "mcp4", "mcp5", "a2a1", "a2a2", "a2a3", "a2a4")}
WIRES["fail500"] = R4 / "fail500.jsonl"
WIRES["plugin"] = R4 / "wire-plugin.jsonl"
MASTER = {"Authorization": "Bearer " + (RIG / "master.key").read_text().strip()}
label, out_path = sys.argv[1], sys.argv[2]
only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 and sys.argv[3] else None
BAG_EVENTS = R4 / f"bag-{label}.jsonl"
CALLER_BAG = "lpr.caller=1,user.id=caller-user,session.id=lpr-sid-relay,litellm.team.id=caller-team"
ROUTE_TP = "00-6c707236726f7574657472616365aa01-6c70723673706e01-01"
ROUTE_TS = "lprroute=r1"
CALLER_TS = "lprcaller=c1,vendor=v1"
XPASS_TS = "lprxpass=x1"

results: dict = {"label": label, "cells": {}, "setup": {}}
ADMIN: dict = {}
client = httpx.Client(base_url=PROXY, timeout=90)


def want(tag: str) -> bool:
    return only is None or tag in only or any(tag.startswith(p[:-1]) for p in only if p.endswith("*"))


def caller_ctx() -> dict:
    t, s = secrets.token_hex(16), secrets.token_hex(8)
    return {"trace": t, "span": s, "traceparent": f"00-{t}-{s}-01"}


def wire_offsets() -> dict[str, int]:
    return {k: (len(p.read_text().splitlines()) if p.exists() else 0) for k, p in WIRES.items()}


def wire_since(offs: dict[str, int]) -> list[dict]:
    seen = []
    for k, p in WIRES.items():
        lines = p.read_text().splitlines() if p.exists() else []
        for line in lines[offs[k]:]:
            rec = json.loads(line)
            hdrs = {h.lower(): v for h, v in (rec.get("headers") or {}).items()}
            seen.append({
                "dest": k, "path": rec.get("path"), "method": rec.get("method"),
                "traceparent": hdrs.get("traceparent"),
                "tracestate": hdrs.get("tracestate"),
                "baggage": hdrs.get("baggage"),
                "x_pass": sorted(h for h in hdrs if h.startswith("x-pass-")),
                "headers": rec.get("headers"),
                "raw_headers": rec.get("raw_headers"),
                "body_head": (rec.get("body") or "")[:160],
            })
    return seen


def chat(tag: str, model: str = "lpr-gpt", **extra) -> dict:
    return {"model": model, "max_tokens": 5, "messages": [{"role": "user", "content": f"Say ok. lpr-{tag}."}], **extra}


def msgs(tag: str, model: str = "lpr-gpt") -> dict:
    return {"model": model, "max_tokens": 5, "messages": [{"role": "user", "content": f"Say ok. lpr-{tag}."}]}


def resp_body(tag: str) -> dict:
    return {"model": "lpr-gpt", "max_output_tokens": 16, "input": f"Say ok. lpr-{tag}."}


def relay_body(tag: str, **extra) -> dict:
    return {"model": "gpt-4.1-mini", "max_tokens": 2, "messages": [{"role": "user", "content": f"lpr-{tag}."}], **extra}


def a2a_body(tag: str) -> dict:
    return {"jsonrpc": "2.0", "id": f"rq-{tag}-{label}-{secrets.token_hex(3)}", "method": "message/send", "params": {"message": {
        "role": "user", "messageId": f"m-{tag}-{secrets.token_hex(3)}", "parts": [{"kind": "text", "text": f"lpr-{tag}."}]}}}


def record(tag: str, resp: httpx.Response | None, offs, caller: dict | None, t0: float, error: str | None = None,
           extra: dict | None = None) -> dict:
    time.sleep(0.6)
    cell = {
        "status": resp.status_code if resp is not None else f"client-error {error}",
        "traceresponse": resp.headers.get("traceresponse") if resp is not None else None,
        "call_id": resp.headers.get("x-litellm-call-id") if resp is not None else None,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "upstream": wire_since(offs),
        "caller": caller or {},
        "marker": f"lpr-{tag}.",
        **(extra or {}),
    }
    if resp is not None:
        cell["resp_session_headers"] = {k: v for k, v in resp.headers.items() if "session" in k.lower()}
        if resp.headers.get("content-type", "").startswith("application/json"):
            try:
                j = resp.json()
                if isinstance(j, dict):
                    cell["resp_id"] = j.get("id") if isinstance(j.get("id"), str) else None
                    err = j.get("error")
                    cell["error"] = (err.get("message") if isinstance(err, dict) else str(err))[:220] if err else None
                    if "detail" in j:
                        cell["error"] = str(j["detail"])[:220]
            except Exception:
                pass
    results["cells"][tag] = cell
    ups = ",".join(f"{u['dest']}:{u['baggage']!r}" for u in cell["upstream"])
    print(f"[{label}] {tag}: {cell['status']} up=[{ups[:300]}] {cell['elapsed_s']}s", flush=True)
    return cell


def sent_headers(headers) -> list:
    pairs = headers.multi_items() if isinstance(headers, httpx.Headers) else (headers.items() if isinstance(headers, dict) else headers)
    out = []
    for k, v in pairs:
        k = k.decode() if isinstance(k, bytes) else k
        v = v.decode("utf-8", "replace") if isinstance(v, bytes) else v
        out.append([k, f"<redacted len={len(v)}>" if k.lower() in ("authorization", "x-api-key") else v])
    return out


def send(tag: str, method: str, path: str, headers, body=None, caller=None, c: httpx.Client | None = None,
         extra: dict | None = None) -> dict:
    extra = {**(extra or {}), "request": {"method": method, "path": path, "headers": sent_headers(headers), "body": body}}
    offs, t0 = wire_offsets(), time.monotonic()
    try:
        r = (c or client).request(method, path, headers=headers, json=body, timeout=90)
        return record(tag, r, offs, caller, t0, extra=extra)
    except httpx.HTTPError as e:
        return record(tag, None, offs, caller, t0, error=type(e).__name__, extra=extra)


def stream(tag: str, headers, body, caller=None) -> dict:
    offs, t0 = wire_offsets(), time.monotonic()
    chunks, resp_id = 0, None
    try:
        with client.stream("POST", "/chat/completions", headers=headers, json=body) as r:
            for line in r.iter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    chunks += 1
                    try:
                        resp_id = json.loads(line[6:]).get("id") or resp_id
                    except Exception:
                        pass
            resp = r
        return record(tag, resp, offs, caller, t0, extra={"chunks": chunks > 0, "resp_id": resp_id})
    except httpx.HTTPError as e:
        return record(tag, None, offs, caller, t0, error=type(e).__name__)


def setup() -> dict:
    team = client.post("/team/new", headers=MASTER, json={"team_alias": f"lpr-team-{label}"}).json()
    key = client.post("/key/generate", headers=MASTER, json={
        "team_id": team.get("team_id"), "key_alias": f"lpr-sess-{label}-{secrets.token_hex(3)}",
        "allowed_passthrough_routes": ["/relay/forward", "/relay/plain", "/relay/preserve", "/relay/hdrbag",
                                       "/relay/plainhdr", "/relay/hdrtp", "/relay/plainhdrtp", "/relay/hdrtpts",
                                       "/relay/plainhdrtpts", "/relay/hdrts", "/relay/plainhdrts", "/relay/preservenf",
                                       "/relay/preservebag", "/anthropic/v1/messages"],
    }).json().get("key")
    admin = client.post("/user/new", headers=MASTER, json={"user_role": "proxy_admin", "user_alias": f"lpr-admin-{label}",
                                                           "user_email": f"lpr-admin-{label}@example.invalid"}).json()
    ADMIN["Authorization"] = f"Bearer {admin.get('key')}"
    results["setup"] = {"team_id": team.get("team_id"), "key_set": bool(key), "admin_key_set": bool(admin.get("key")),
                        "admin_role": admin.get("user_role")}
    return {"Authorization": f"Bearer {key}"}


def mcp_tools() -> dict[str, tuple[str, str | None]]:
    listed = client.get("/mcp-rest/tools/list", headers=MASTER)
    tools = listed.json().get("tools", []) if listed.status_code == 200 else []
    out = {}
    for t in tools:
        info = t.get("mcp_info") or {}
        if t["name"].endswith("add"):
            out[info.get("server_name")] = (t["name"], info.get("server_id"))
    results["setup"]["mcp_tools"] = {k: v[0] for k, v in out.items()}
    return out


def mcp_rpc(tag: str, key: dict, server: str, tool: str, bag: str | None) -> None:
    hdrs = {**key, "Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    init = client.post(f"/mcp/{server}", headers=hdrs, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "lpr", "version": "1"}}})
    sess = init.headers.get("mcp-session-id")
    sh = {**hdrs, **({"mcp-session-id": sess} if sess else {})}
    client.post(f"/mcp/{server}", headers=sh, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    c = caller_ctx()
    send(tag, "POST", f"/mcp/{server}", {**sh, "traceparent": c["traceparent"], **({"baggage": bag} if bag else {})},
         {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": tool, "arguments": {"a": 1, "b": 2}}},
         caller=c)


def mcp_rpc_hdrs(tag: str, key: dict, server: str, tool: str, caller: dict, extra: dict) -> None:
    hdrs = {**key, "Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    init = client.post(f"/mcp/{server}", headers=hdrs, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "lpr", "version": "1"}}})
    sess = init.headers.get("mcp-session-id")
    sh = {**hdrs, **({"mcp-session-id": sess} if sess else {})}
    client.post(f"/mcp/{server}", headers=sh, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    send(tag, "POST", f"/mcp/{server}", {**sh, **extra},
         {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": tool, "arguments": {"a": 1, "b": 2}}},
         caller=caller)


def jaeger_full(trace_id: str) -> list[dict]:
    try:
        r = httpx.get(f"{JAEGER}/api/traces/{trace_id}", timeout=10)
        data = (r.json().get("data") or []) if r.status_code == 200 else []
    except Exception:
        return []
    out = []
    for t in data:
        procs = t.get("processes") or {}
        for sp in t["spans"]:
            out.append({"name": sp["operationName"], "service": (procs.get(sp.get("processID")) or {}).get("serviceName"),
                        "trace": sp["traceID"], "span": sp["spanID"],
                        "refs": [f"{r['refType']}:{r['traceID']}/{r['spanID']}" for r in sp.get("references", [])]})
    return sorted(out, key=lambda x: (x["name"], x["span"]))


def mcp_summary(resp: httpx.Response) -> dict:
    try:
        text = resp.text
        data = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
        j = json.loads(data[-1]) if data else resp.json()
    except Exception:
        return {"raw": resp.text[:200]}
    if not isinstance(j, dict):
        return {"raw": str(j)[:200]}
    if "error" in j:
        return {"error": j["error"]}
    res = j.get("result") or {}
    if "tools" in res:
        names = sorted(t.get("name") for t in res["tools"])
        return {"tools": len(names), "names_head": names[:5], "names_sha": hashlib.sha256(",".join(names).encode()).hexdigest()[:16]}
    if "content" in res:
        texts = [c.get("text", "") for c in res.get("content") or []]
        return {"isError": res.get("isError"), "text": [t[:200] for t in texts]}
    return {"result_keys": sorted(res)}


def mcp_call(tag: str, path: str, auth: dict, method: str, params: dict | None, http_tp: bool, meta: bool,
             bag: str | None = CALLER_BAG) -> None:
    if not want(tag):
        return
    hdrs = {**auth, "Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    init = client.post(path, headers=hdrs, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "lpr", "version": "1"}}})
    sess = init.headers.get("mcp-session-id")
    sh = {**hdrs, **({"mcp-session-id": sess} if sess else {})}
    client.post(path, headers=sh, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    c = caller_ctx() if http_tp else {}
    m = caller_ctx() if meta else {}
    if http_tp:
        sh["traceparent"] = c["traceparent"]
    if bag:
        sh["baggage"] = bag
    body_params = dict(params or {})
    if meta:
        body_params["_meta"] = {"traceparent": m["traceparent"], "tracestate": "lprmeta=m1"}
        c["meta_traceparent"] = m["traceparent"]
        c["meta_trace"] = m["trace"]
    body = {"jsonrpc": "2.0", "id": 7, "method": method, **({"params": body_params} if body_params or method != "tools/list" else {})}
    offs, t0 = wire_offsets(), time.monotonic()
    try:
        r = client.post(path, headers=sh, json=body, timeout=90)
        record(tag, r, offs, c, t0, extra={"mcp": mcp_summary(r), "init_status": init.status_code,
                                           "request": {"method": "POST", "path": path, "headers": sent_headers(sh),
                                                       "body": body}})
    except httpx.HTTPError as e:
        record(tag, None, offs, c, t0, error=type(e).__name__)


def affinity(key: dict) -> None:
    """Eight sequential requests on one keep-alive connection (one worker) to a two-deployment group, all with the
    same baggage session.id, then a count_tokens call with it; the control sends the session as a header."""
    sid = f"lpr-sid-aff-{label}"
    with httpx.Client(base_url=PROXY, timeout=90) as c1:
        for i in range(8):
            send(f"s_aff_{i}", "POST", "/chat/completions", {**key, "baggage": f"session.id={sid}"},
                 chat(f"s_aff_{i}", model="lpr-aff"), c=c1)
        for i in range(4):
            send(f"s_aff_ct{i}", "POST", "/v1/messages/count_tokens", {**key, "baggage": f"session.id={sid}"},
                 msgs(f"s_aff_ct{i}", model="lpr-aff"), c=c1)
    with httpx.Client(base_url=PROXY, timeout=90) as c2:
        for i in range(8):
            send(f"s_affh_{i}", "POST", "/chat/completions", {**key, "x-litellm-session-id": f"{sid}-hdr"},
                 chat(f"s_affh_{i}", model="lpr-aff"), c=c2)


def run() -> None:
    key = setup()
    tools = mcp_tools()
    sess_cells = [
        ("s_chat", "/chat/completions", {"baggage": "session.id=lpr-sid-chat,lpr.caller=1"}, chat("s_chat"), False),
        ("s_chat_tp", "/chat/completions", {"baggage": "session.id=lpr-sid-chattp"}, chat("s_chat_tp"), True),
        ("s_chat_master", "/chat/completions", {"baggage": "session.id=lpr-sid-master"}, chat("s_chat_master"), False),
        ("s_msgs", "/v1/messages", {"baggage": "session.id=lpr-sid-msgs"}, msgs("s_msgs"), False),
        ("s_msgs_tp", "/v1/messages", {"baggage": "session.id=lpr-sid-msgstp"}, msgs("s_msgs_tp"), True),
        ("s_resp", "/v1/responses", {"baggage": "session.id=lpr-sid-resp"}, resp_body("s_resp"), False),
        ("s_hdr", "/chat/completions", {"x-litellm-session-id": "lpr-sid-hdr", "baggage": "session.id=lpr-sid-hdrbag"},
         chat("s_hdr"), False),
        ("s_meta", "/chat/completions", {"baggage": "session.id=lpr-sid-metabag"},
         chat("s_meta", metadata={"session_id": "lpr-sid-meta"}), False),
        ("s_meta_same", "/chat/completions", {"baggage": "session.id=lpr-sid-same"},
         chat("s_meta_same", metadata={"session_id": "lpr-sid-same"}), False),
        ("s_msgs_meta", "/v1/messages", {"baggage": "session.id=lpr-sid-msgsmetabag"},
         {**msgs("s_msgs_meta"), "litellm_metadata": {"session_id": "lpr-sid-msgsmeta"}}, False),
        ("s_child", "/chat/completions", {"x-parent-session-id": "lpr-sid-parent", "baggage": "session.id=lpr-sid-child"},
         chat("s_child"), False),
        ("s_child_same", "/chat/completions",
         {"x-parent-session-id": "lpr-sid-parent2", "baggage": "session.id=lpr-sid-parent2"}, chat("s_child_same"), False),
        ("s_child_none", "/chat/completions", {"x-parent-session-id": "lpr-sid-parent3"}, chat("s_child_none"), False),
        ("s_child_msgs", "/v1/messages", {"x-parent-session-id": "lpr-sid-parent4", "baggage": "session.id=lpr-sid-child4"},
         msgs("s_child_msgs"), False),
        ("s_none", "/chat/completions", {}, chat("s_none"), False),
        ("s_none_tp", "/chat/completions", {}, chat("s_none_tp"), True),
        ("s_bag_nosess", "/chat/completions", {"baggage": "lpr.caller=1"}, chat("s_bag_nosess"), False),
        ("s_multi", "/chat/completions", {"baggage": "session.id=lpr-sid-m1,session.id=lpr-sid-m2"}, chat("s_multi"), False),
        ("s_prop", "/chat/completions", {"baggage": "session.id=lpr-sid-prop;p=1"}, chat("s_prop"), False),
        ("s_pct", "/chat/completions", {"baggage": "session.id=lpr%2Dsid%20pct"}, chat("s_pct"), False),
        ("s_long", "/chat/completions", {"baggage": "session.id=lpr-sid-long-" + "x" * 6000}, chat("s_long"), False),
        ("s_empty", "/chat/completions", {"baggage": "session.id=,lpr.caller=1"}, chat("s_empty"), False),
        ("s_spaces", "/chat/completions", {"baggage": "session.id =  lpr-sid-spaces  ,x=1"}, chat("s_spaces"), False),
        ("s_badchars", "/chat/completions", {"baggage": "session.id=lpr sid<bad>\"q\""}, chat("s_badchars"), False),
        ("s_unauth", "/chat/completions", {"baggage": "session.id=lpr-sid-unauth"}, chat("s_unauth"), False),
    ]
    for tag, path, hdrs, body, with_tp in sess_cells:
        if not want(tag):
            continue
        c = caller_ctx() if with_tp else None
        auth = MASTER if tag == "s_chat_master" else ({} if tag == "s_unauth" else key)
        send(tag, "POST", path, {**auth, **hdrs, **({"traceparent": c["traceparent"]} if c else {})}, body, caller=c)
    if want("s_stream"):
        stream("s_stream", {**key, "baggage": "session.id=lpr-sid-stream"}, chat("s_stream", stream=True))
    if want("s_dup"):
        send("s_dup", "POST", "/chat/completions",
             [*key.items(), ("baggage", "lpr.a=1"), ("baggage", "session.id=lpr-sid-dup2")], chat("s_dup"))
    if want("s_dup2"):
        send("s_dup2", "POST", "/chat/completions",
             [*key.items(), ("baggage", "session.id=lpr-sid-dupA"), ("baggage", "session.id=lpr-sid-dupB")], chat("s_dup2"))
    if want("s_aff"):
        affinity(key)
    if want("s_a2a"):
        send("s_a2a", "POST", "/a2a/lpra-static/message/send", {**MASTER, "baggage": "session.id=lpr-sid-a2a"},
             a2a_body("s_a2a"))

    # request_tag_mappings
    tag_cells = [
        ("t_chat", "/chat/completions", key, {"baggage": "lpr.proj=alpha,lpr.env=prod,session.id=lpr-sid-tag"}, chat("t_chat")),
        ("t_chat_dev", "/chat/completions", key, {"baggage": "lpr.proj=beta,lpr.env=dev"}, chat("t_chat_dev")),
        ("t_msgs", "/v1/messages", key, {"baggage": "lpr.proj=gamma,lpr.env=prod"}, msgs("t_msgs")),
        ("t_resp", "/v1/responses", key, {"baggage": "lpr.proj=delta"}, resp_body("t_resp")),
        ("t_relay", "/relay/forward", key, {"baggage": "lpr.proj=relay,lpr.env=prod"}, relay_body("t_relay")),
        ("q_with", "/chat/completions", key, {"baggage": "lpr.req=yes,lpr.proj=q"}, chat("q_with")),
        ("q_without", "/chat/completions", key, {"baggage": "lpr.proj=q"}, chat("q_without")),
        ("q_none", "/chat/completions", key, {}, chat("q_none")),
        ("q_msgs_with", "/v1/messages", key, {"baggage": "lpr.req=yes"}, msgs("q_msgs_with")),
        ("q_relay_with", "/relay/forward", key, {"baggage": "lpr.req=yes"}, relay_body("q_relay_with")),
        ("q_relay_without", "/relay/forward", key, {"baggage": "lpr.proj=q"}, relay_body("q_relay_without")),
        ("q_relay_xpass", "/relay/plain", key, {"baggage": "lpr.req=yes", "x-pass-baggage": "lpr.req=yes"},
         relay_body("q_relay_xpass")),
    ]
    for tag, path, auth, hdrs, body in tag_cells:
        if want(tag):
            send(tag, "POST", path, {**auth, **hdrs}, body)
    if want("t_stream"):
        stream("t_stream", {**key, "baggage": "lpr.proj=stream,lpr.env=prod"}, chat("t_stream", stream=True))

    # relays that copy caller headers, and the operator's own baggage
    xb = "lpr.xpass=1,session.id=lpr-sid-xpass"
    relay_cells = [
        ("r_forward", "/relay/forward", {"baggage": CALLER_BAG}, True),
        ("r_forward_notp", "/relay/forward", {"baggage": CALLER_BAG}, False),
        ("r_xpass", "/relay/forward", {"baggage": CALLER_BAG, "x-pass-baggage": xb}, True),
        ("r_xpass_only", "/relay/forward", {"x-pass-baggage": xb}, True),
        ("r_xpass_same", "/relay/forward", {"baggage": xb, "x-pass-baggage": xb}, True),
        ("r_hdrbag", "/relay/hdrbag", {"baggage": CALLER_BAG}, True),
        ("r_hdrbag_none", "/relay/hdrbag", {}, True),
        ("r_hdrbag_same", "/relay/hdrbag", {"baggage": "lpr.op=route"}, True),
        ("r_hdrbag_xpass", "/relay/hdrbag", {"baggage": CALLER_BAG, "x-pass-baggage": xb}, True),
        ("r_plainhdr", "/relay/plainhdr", {"baggage": CALLER_BAG}, True),
        ("r_plainhdr_same", "/relay/plainhdr", {"baggage": "lpr.op=plainroute"}, True),
        ("r_plain", "/relay/plain", {"baggage": CALLER_BAG}, True),
        ("r_plain_xpass", "/relay/plain", {"baggage": CALLER_BAG, "x-pass-baggage": xb}, True),
        ("r_preserve", "/relay/preserve", {"baggage": CALLER_BAG}, True),
        ("r_preserve_xpass", "/relay/preserve", {"baggage": CALLER_BAG, "x-pass-baggage": xb}, True),
        ("r_upper", "/relay/forward", {"BAGGAGE": CALLER_BAG}, True),
        ("r_hostile_long", "/relay/forward", {"baggage": "lpr.caller=1,lpr.long=" + "z" * 7000}, True),
        ("r_hostile_malformed", "/relay/forward", {"baggage": "=;;,%zz,,a==b,=x,key with space=1,lpr.caller=1;prop=1"}, True),
        ("r_tp_only", "/relay/forward", {}, True),
    ]
    for tag, path, hdrs, with_tp in relay_cells:
        if not want(tag):
            continue
        c = caller_ctx() if with_tp else None
        send(tag, "POST", path, {**key, **hdrs, **({"traceparent": c["traceparent"]} if c else {})}, relay_body(tag), caller=c)
    route_tp = {"trace": "6c707236726f7574657472616365aa01", "span": "6c70723673706e01",
                "traceparent": "00-6c707236726f7574657472616365aa01-6c70723673706e01-01"}
    for tag, path, same in (("r_hdrtp_same", "/relay/hdrtp", True), ("r_hdrtp_diff", "/relay/hdrtp", False),
                            ("r_plainhdrtp_same", "/relay/plainhdrtp", True),
                            ("r_plainhdrtp_diff", "/relay/plainhdrtp", False)):
        if want(tag):
            c = route_tp if same else caller_ctx()
            send(tag, "POST", path, {**key, "traceparent": c["traceparent"], "baggage": CALLER_BAG}, relay_body(tag),
                 caller=c)

    # round a807: route-configured traceparent/tracestate, copied caller tracestate, x-pass-traceparent
    route_ctx = {"trace": "6c707236726f7574657472616365aa01", "span": "6c70723673706e01", "traceparent": ROUTE_TP}

    def tcell(tag: str, path: str, tp: str | None, ts: str | None, more: dict | None = None, bag: bool = True,
              xpass_tp: str | None = None, xpass_ts: str | None = None) -> None:
        if not want(tag):
            return
        c = dict(route_ctx) if tp == "route" else (caller_ctx() if tp == "random" else {})
        hdrs = {**key}
        if c:
            hdrs["traceparent"] = c["traceparent"]
        if ts:
            hdrs["tracestate"] = ts
        if bag:
            hdrs["baggage"] = CALLER_BAG
        if xpass_tp == "own":
            hdrs["x-pass-traceparent"] = c["traceparent"]
            c["xpass_tp"] = c["traceparent"]
        elif xpass_tp == "other":
            x = caller_ctx()
            hdrs["x-pass-traceparent"] = x["traceparent"]
            c["xpass_tp"] = x["traceparent"]
        if xpass_ts:
            hdrs["x-pass-tracestate"] = xpass_ts
        hdrs.update(more or {})
        c["tracestate"] = ts
        if path.startswith("/anthropic"):
            body = {"model": "claude-haiku-4-5", "max_tokens": 4, "messages": [{"role": "user", "content": f"lpr-{tag}."}]}
        else:
            body = relay_body(tag)
        send(tag, "POST", path, hdrs, body, caller=c)

    for fwd, base_path in (("", "/relay/hdrtpts"), ("plain", "/relay/plainhdrtpts")):
        n = f"r_{fwd}hdrtpts"
        tcell(f"{n}_same", base_path, "route", ROUTE_TS)
        tcell(f"{n}_samets_diff", base_path, "route", CALLER_TS)
        tcell(f"{n}_same_nots", base_path, "route", None)
        tcell(f"{n}_diff", base_path, "random", CALLER_TS)
        tcell(f"{n}_none", base_path, None, None, bag=False)
    tcell("r_hdrtpts_xpass", "/relay/hdrtpts", "route", ROUTE_TS, xpass_tp="other")
    tcell("r_hdrtpts_malformed", "/relay/hdrtpts", "route", "=,,bad key=1,lprcaller=c1")
    tcell("r_hdrtp_same_ts", "/relay/hdrtp", "route", CALLER_TS)
    tcell("r_hdrtp_none", "/relay/hdrtp", None, None, bag=False)
    tcell("r_plainhdrtp_same_ts", "/relay/plainhdrtp", "route", CALLER_TS)
    for fwd, base_path in (("", "/relay/hdrts"), ("plain", "/relay/plainhdrts")):
        n = f"r_{fwd}hdrts"
        tcell(f"{n}_tpts", base_path, "random", CALLER_TS)
        tcell(f"{n}_tp", base_path, "random", None)
        tcell(f"{n}_ts", base_path, None, CALLER_TS)
        tcell(f"{n}_none", base_path, None, None, bag=False)
    tcell("r_forward_ts", "/relay/forward", "random", CALLER_TS)
    tcell("r_forward_tsonly", "/relay/forward", None, CALLER_TS)
    tcell("r_forward_ts_malformed", "/relay/forward", "random", "=,,bad key=1,lprcaller=c1")
    tcell("r_plain_ts", "/relay/plain", "random", CALLER_TS)
    tcell("r_preserve_ts", "/relay/preserve", "random", CALLER_TS)
    tcell("r_preserve_hdr_upper", "/relay/preserve", "random", None, more={"TRACESTATE": CALLER_TS})
    tcell("r_xpass_tp_own", "/relay/forward", "random", CALLER_TS, xpass_tp="own")
    tcell("r_xpass_tp_own_ts", "/relay/forward", "random", CALLER_TS, xpass_tp="own", xpass_ts=CALLER_TS)
    tcell("r_xpass_tp_other", "/relay/forward", "random", CALLER_TS, xpass_tp="other")
    tcell("r_xpass_tp_other_ts", "/relay/forward", "random", CALLER_TS, xpass_tp="other", xpass_ts=XPASS_TS)
    tcell("r_xpass_tp_only", "/relay/forward", None, None, xpass_tp="other", bag=False)
    tcell("r_xpass_ts_only", "/relay/forward", "random", CALLER_TS, xpass_ts=XPASS_TS)
    tcell("r_plain_xpass_tp_own", "/relay/plain", "random", CALLER_TS, xpass_tp="own")
    tcell("r_plain_xpass_tp_other", "/relay/plain", "random", CALLER_TS, xpass_tp="other", xpass_ts=XPASS_TS)
    tcell("r_preserve_xpass_tp", "/relay/preserve", "random", CALLER_TS, xpass_tp="other")
    tcell("r_anthropic_ts", "/anthropic/v1/messages", "random", CALLER_TS)
    tcell("r_anthropic_xpass_tp_own", "/anthropic/v1/messages", "random", CALLER_TS, xpass_tp="own")
    tcell("r_anthropic_xpass_tp_other", "/anthropic/v1/messages", "random", CALLER_TS, xpass_tp="other", xpass_ts=XPASS_TS)
    if want("r_dup_ts"):
        c = caller_ctx()
        c["tracestate"] = "lprdup=first|lprdup=second"
        send("r_dup_ts", "POST", "/relay/forward", [*key.items(), ("traceparent", c["traceparent"]),
                                                    ("tracestate", "lprdup=first"), ("tracestate", "lprdup=second")],
             relay_body("r_dup_ts"), caller=c)
    if want("r_preserve_dup_ts"):
        c = caller_ctx()
        c["tracestate"] = "lprdup=first|lprdup=second"
        send("r_preserve_dup_ts", "POST", "/relay/preserve", [*key.items(), ("traceparent", c["traceparent"]),
                                                              ("tracestate", "lprdup=first"), ("tracestate", "lprdup=second")],
             relay_body("r_preserve_dup_ts"), caller=c)
    if want("r_cursor_ts"):
        c = caller_ctx()
        c["tracestate"] = CALLER_TS
        send("r_cursor_ts", "GET", "/cursor/v0/me", {**MASTER, "traceparent": c["traceparent"], "tracestate": CALLER_TS,
                                                      "baggage": CALLER_BAG}, None, caller=c)
    if want("r_stream"):
        c = caller_ctx()
        offs, t0 = wire_offsets(), time.monotonic()
        try:
            with client.stream("POST", "/relay/forward", headers={**key, "traceparent": c["traceparent"], "baggage": CALLER_BAG},
                               json=relay_body("r_stream", stream=True)) as r:
                n = sum(1 for line in r.iter_lines() if line.startswith("data: "))
                resp = r
            record("r_stream", resp, offs, c, t0, extra={"chunks": n > 0})
        except httpx.HTTPError as e:
            record("r_stream", None, offs, c, t0, error=type(e).__name__)
    if want("r_dup"):
        c = caller_ctx()
        send("r_dup", "POST", "/relay/forward", [*key.items(), ("traceparent", c["traceparent"]),
                                                 ("baggage", "lpr.dup=first"), ("baggage", "lpr.dup=second")],
             relay_body("r_dup"), caller=c)
    if want("r_nonascii"):
        c = caller_ctx()
        send("r_nonascii", "POST", "/relay/forward",
             httpx.Headers([*key.items(), ("traceparent", c["traceparent"]), ("baggage", "lpr.caller=café ✓".encode("utf-8"))]),
             relay_body("r_nonascii"), caller=c)
    for tag, hdrs in (("r_anthropic", {"baggage": CALLER_BAG}),
                      ("r_anthropic_xpass", {"baggage": CALLER_BAG, "x-pass-baggage": xb}),
                      ("r_anthropic_none", {})):
        if want(tag):
            c = caller_ctx()
            send(tag, "POST", "/anthropic/v1/messages", {**key, "traceparent": c["traceparent"], **hdrs},
                 {"model": "claude-haiku-4-5", "max_tokens": 4, "messages": [{"role": "user", "content": f"lpr-{tag}."}]},
                 caller=c)
    if want("r_anthropic_nonascii"):
        c = caller_ctx()
        send("r_anthropic_nonascii", "POST", "/anthropic/v1/messages",
             httpx.Headers([*key.items(), ("traceparent", c["traceparent"]), ("baggage", "lpr.caller=café ✓".encode("utf-8"))]),
             {"model": "claude-haiku-4-5", "max_tokens": 4, "messages": [{"role": "user", "content": "lpr-r_anthropic_nonascii."}]},
             caller=c)
    if want("r_cursor"):
        c = caller_ctx()
        send("r_cursor", "GET", "/cursor/v0/me", {**MASTER, "traceparent": c["traceparent"], "baggage": CALLER_BAG}, None, caller=c)

    # MCP and A2A operator-named baggage
    for tag, server in (("m_extra_rest", "lprbagx"), ("m_static_rest", "lprbags"), ("m_echo_rest", "lprecho")):
        if want(tag) and server in tools:
            name, server_id = tools[server]
            c = caller_ctx()
            send(tag, "POST", "/mcp-rest/tools/call", {**key, "traceparent": c["traceparent"], "baggage": CALLER_BAG},
                 {"server_id": server_id, "name": name, "arguments": {"a": 2, "b": 3}}, caller=c)
    for tag, server, bag in (("m_extra_rpc", "lprbagx", CALLER_BAG), ("m_static_rpc", "lprbags", CALLER_BAG),
                             ("m_extra_rpc_none", "lprbagx", None)):
        if want(tag) and server in tools:
            mcp_rpc(tag, key, server, tools[server][0], bag)
    for tag, agent, hdrs in (("a_static", "lpra-static", {"baggage": CALLER_BAG}),
                             ("a_extra", "lpra-extra", {"baggage": CALLER_BAG}),
                             ("a_static_none", "lpra-static", {})):
        if want(tag):
            c = caller_ctx()
            send(tag, "POST", f"/a2a/{agent}/message/send", {**MASTER, "traceparent": c["traceparent"], **hdrs},
                 a2a_body(tag), caller=c)

    for tag, server, tp, ts in (("m_tpx_rest", "lprtpx", "random", CALLER_TS), ("m_tps_rest", "lprtps", "random", CALLER_TS),
                                ("m_tps_rest_same", "lprtps", "route", ROUTE_TS), ("m_tpx_rest_none", "lprtpx", None, None)):
        if want(tag) and server in tools:
            name, server_id = tools[server]
            c = dict(route_ctx) if tp == "route" else (caller_ctx() if tp == "random" else {})
            c["tracestate"] = ts
            send(tag, "POST", "/mcp-rest/tools/call", {**key, **({"traceparent": c["traceparent"]} if tp else {}),
                                                       **({"tracestate": ts} if ts else {}), "baggage": CALLER_BAG},
                 {"server_id": server_id, "name": name, "arguments": {"a": 2, "b": 3}}, caller=c)
    for tag, server, tp, ts in (("m_tpx_rpc", "lprtpx", "random", CALLER_TS), ("m_tps_rpc", "lprtps", "random", CALLER_TS),
                                ("m_tps_rpc_same", "lprtps", "route", ROUTE_TS)):
        if want(tag) and server in tools:
            c = dict(route_ctx) if tp == "route" else caller_ctx()
            c["tracestate"] = ts
            mcp_rpc_hdrs(tag, key, server, tools[server][0], c,
                         {"traceparent": c["traceparent"], "tracestate": ts, "baggage": CALLER_BAG})
    for tag, agent, tp, ts in (("a_tpstatic", "lpra-tpstatic", "random", CALLER_TS),
                               ("a_tpstatic_same", "lpra-tpstatic", "route", ROUTE_TS),
                               ("a_tpstatic_none", "lpra-tpstatic", None, None),
                               ("a_tpextra", "lpra-tpextra", "random", CALLER_TS),
                               ("a_tpextra_none", "lpra-tpextra", None, None)):
        if want(tag):
            c = dict(route_ctx) if tp == "route" else (caller_ctx() if tp == "random" else {})
            c["tracestate"] = ts
            send(tag, "POST", f"/a2a/{agent}/message/send", {**MASTER, **({"traceparent": c["traceparent"]} if tp else {}),
                                                             **({"tracestate": ts} if ts else {}), "baggage": CALLER_BAG},
                 a2a_body(tag), caller=c)

    # round fff09: preserve-route baggage, /plugin-proxy, admin MCP and /mcp _meta trace context
    tcell("r_preservenf", "/relay/preservenf", "random", CALLER_TS)
    tcell("r_preservenf_xpass", "/relay/preservenf", "random", CALLER_TS, more={"x-pass-baggage": xb})
    tcell("r_preservebag", "/relay/preservebag", "random", CALLER_TS)
    tcell("r_preservebag_same", "/relay/preservebag", "random", CALLER_TS, more={"baggage": "lpr.op=preserve"})
    tcell("r_preserve_xpass_only", "/relay/preserve", "random", CALLER_TS, bag=False, more={"x-pass-baggage": xb})
    tcell("r_preserve_notp", "/relay/preserve", None, None)
    plug = "/plugin-proxy/lprplug"
    for tag, method, path, hdrs, body, auth in (
        ("p_plug_full", "POST", f"{plug}/v1/echo?q=1", {"traceparent": "TP", "tracestate": CALLER_TS, "baggage": CALLER_BAG,
                                                        "x-lpr-custom": "keep-me", "x-pass-baggage": xb}, {"lpr": "p_plug_full"}, MASTER),
        ("p_plug_none", "POST", f"{plug}/v1/echo", {"x-lpr-custom": "keep-me"}, {"lpr": "p_plug_none"}, MASTER),
        ("p_plug_get", "GET", f"{plug}/status?x=2", {"traceparent": "TP", "baggage": CALLER_BAG}, None, MASTER),
        ("p_plug_bagonly", "POST", f"{plug}/v1/echo", {"baggage": CALLER_BAG}, {"lpr": "p_plug_bagonly"}, MASTER),
        ("p_plug_upper", "POST", f"{plug}/v1/echo", {"TRACEPARENT": "TP", "TRACESTATE": CALLER_TS, "BAGGAGE": CALLER_BAG},
         {"lpr": "p_plug_upper"}, MASTER),
        ("p_plug_nonadmin", "POST", f"{plug}/v1/echo", {"traceparent": "TP", "baggage": CALLER_BAG}, {"lpr": "x"}, key),
        ("p_plug_missing", "POST", "/plugin-proxy/lprnope/v1/echo", {"traceparent": "TP", "baggage": CALLER_BAG}, {"lpr": "x"}, MASTER),
        ("p_plug_tp_only", "POST", f"{plug}/v1/echo", {"traceparent": "TP"}, {"lpr": "p_plug_tp_only"}, MASTER),
        ("p_plug_tsonly", "POST", f"{plug}/v1/echo", {"tracestate": CALLER_TS}, {"lpr": "p_plug_tsonly"}, MASTER),
        ("p_plug_tp_malformed", "POST", f"{plug}/v1/echo", {"traceparent": "not-a-traceparent", "baggage": CALLER_BAG},
         {"lpr": "p_plug_tp_malformed"}, MASTER),
        ("p_plug_tp_unsampled", "POST", f"{plug}/v1/echo", {"traceparent": "TP0", "tracestate": CALLER_TS},
         {"lpr": "p_plug_tp_unsampled"}, MASTER),
        ("p_plug_xpass_tp", "POST", f"{plug}/v1/echo", {"x-pass-traceparent": "TP"}, {"lpr": "p_plug_xpass_tp"}, MASTER),
        ("p_plug_get_none", "GET", f"{plug}/status", {}, None, MASTER),
    ):
        if not want(tag):
            continue
        c = caller_ctx() if any(v in ("TP", "TP0") for v in hdrs.values()) else {}
        if any(v == "TP0" for v in hdrs.values()):
            c["traceparent"] = c["traceparent"][:-2] + "00"
        h = {**auth, **{k: (c["traceparent"] if v in ("TP", "TP0") else v) for k, v in hdrs.items()}}
        c["tracestate"] = hdrs.get("tracestate") or hdrs.get("TRACESTATE")
        if body is None:
            send(tag, method, path, h, None, caller=c)
        else:
            send(tag, method, path, h, body, caller=c)
    if want("p_plug_dup"):
        c = caller_ctx()
        c["tracestate"] = "lprdup=first|lprdup=second"
        send("p_plug_dup", "POST", f"{plug}/v1/echo", [*MASTER.items(), ("traceparent", c["traceparent"]),
                                                     ("tracestate", "lprdup=first"), ("tracestate", "lprdup=second"),
                                                     ("baggage", "lpr.dup=first"), ("baggage", "lpr.dup=second")],
             {"lpr": "p_plug_dup"}, caller=c)
    mcp_call("x_admin_list", "/admin/mcp", ADMIN, "tools/list", None, http_tp=True, meta=False)
    mcp_call("x_admin_list_meta", "/admin/mcp", ADMIN, "tools/list", {}, http_tp=True, meta=True)
    mcp_call("x_admin_call", "/admin/mcp", ADMIN, "tools/call", {"name": "list_budgets", "arguments": {}}, http_tp=True, meta=False)
    mcp_call("x_admin_call_meta", "/admin/mcp", ADMIN, "tools/call", {"name": "list_budgets", "arguments": {}},
             http_tp=True, meta=True)
    mcp_call("x_admin_call_meta_nohttp", "/admin/mcp", ADMIN, "tools/call", {"name": "list_budgets", "arguments": {}},
             http_tp=False, meta=True, bag=None)
    mcp_call("x_admin_bad", "/admin/mcp", ADMIN, "tools/call", {"name": "lpr_no_such_tool", "arguments": {}},
             http_tp=True, meta=True)
    mcp_call("x_admin_user", "/admin/mcp", key, "tools/list", None, http_tp=True, meta=False)
    mcp_call("x_admin_master", "/admin/mcp", MASTER, "tools/list", None, http_tp=True, meta=False)
    mcp_call("x_admin_user_call_meta", "/admin/mcp", key, "tools/call", {"name": "list_key_aliases", "arguments": {}},
             http_tp=True, meta=True)
    if "lprecho" in tools:
        mcp_call("m_meta_rpc", "/mcp/lprecho", key, "tools/call", {"name": tools["lprecho"][0], "arguments": {"a": 4, "b": 5}},
                 http_tp=True, meta=True)
        mcp_call("m_meta_rpc_nohttp", "/mcp/lprecho", key, "tools/call",
                 {"name": tools["lprecho"][0], "arguments": {"a": 6, "b": 7}}, http_tp=False, meta=True, bag=None)

    if want("after_alive"):
        send("after_alive", "POST", "/chat/completions", key, chat("after_alive"))


def jaeger(trace_id: str) -> list[dict]:
    try:
        r = httpx.get(f"{JAEGER}/api/traces/{trace_id}", timeout=10)
        data = (r.json().get("data") or []) if r.status_code == 200 else []
    except Exception:
        return []
    spans = []
    for t in data:
        for s in t["spans"]:
            tags = {tg["key"]: tg["value"] for tg in s.get("tags", [])}
            watched = {k: v for k, v in tags.items()
                       if "session" in k or "conversation" in k or k in ("user.id", "lpr.caller", "litellm.team.id")
                       or k.startswith("lpr.") or "request_tags" in k or k.endswith(".tags")}
            spans.append({"name": s["operationName"], "kind": tags.get("span.kind"), "watched": watched,
                          "trace": s["traceID"]})
    return spans


def attach() -> None:
    time.sleep(8)
    for cell in results["cells"].values():
        tr = cell.get("traceresponse")
        ptid = tr.split("-")[1] if tr and tr.count("-") == 3 else None
        cell["proxy_trace"] = ptid
        cell["proxy_spans"] = jaeger(ptid) if ptid else []
        caller = cell.get("caller") or {}
        if caller.get("meta_trace") or cell.get("mcp") is not None:
            cell["spans_full"] = {"proxy": jaeger_full(ptid) if ptid else [],
                                  "meta": jaeger_full(caller["meta_trace"]) if caller.get("meta_trace") else [],
                                  "http": jaeger_full(caller["trace"]) if caller.get("trace") else []}
    events = [json.loads(line) for line in BAG_EVENTS.read_text().splitlines()] if BAG_EVENTS.exists() else []
    for cell in results["cells"].values():
        mk, cid = cell["marker"], cell.get("call_id")
        cell["hook_events"] = [{k: e.get(k) for k in ("event", "baggage", "sess")}
                               for e in events if e.get("marker") == mk or (cid and e.get("call_id") == cid)]
    ids = {v for cell in results["cells"].values() for v in (cell.get("call_id"), cell.get("resp_id")) if v}
    rows: dict = {}
    for _ in range(30):
        if not ids:
            break
        q = ("select request_id, coalesce(session_id,''), coalesce(request_tags::text,''), coalesce(status,''), "
             "coalesce(call_type,'') from \"LiteLLM_SpendLogs\" where request_id in ("
             + ",".join(f"'{v}'" for v in ids) + ")")
        out = subprocess.run(["docker", "exec", "lit11969-lpr9-pg", "psql", "-U", "llmproxy", "-d", "litellm", "-At",
                              "-F", "\t", "-c", q], capture_output=True, text=True).stdout
        rows = {line.split("\t")[0]: line.split("\t")[1:] for line in out.splitlines() if line.strip()}
        need = [c for n, c in results["cells"].items() if c.get("status") == 200 and not n.startswith(("m_", "s_aff_ct"))]
        if all(c.get("call_id") in rows or c.get("resp_id") in rows for c in need):
            break
        time.sleep(5)
    for cell in results["cells"].values():
        r = rows.get(cell.get("call_id") or "") or rows.get(cell.get("resp_id") or "")
        cell["spend_row"] = None if r is None else {"session_id": r[0], "request_tags": r[1], "status": r[2],
                                                    "call_type": r[3]}


try:
    run()
finally:
    attach()
    Path(out_path).write_text(json.dumps(results, indent=1))
    print(f"[{label}] wrote {out_path}", flush=True)
