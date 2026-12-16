"""drive_bag.py <label> <out.json> [cells]

Baggage, streaming, disconnect, retry, realtime and concurrency cells against the proxy on :15900. For each cell it
records what the client got, what each recorder saw go upstream, the Jaeger spans of the proxy trace and the caller
trace (name, kind, parent and every baggage-relevant attribute), the probe callback's view of Baggage per hook, and the
spend row. Every prompt carries a marker ``lpr-<cell>.`` so events are matched by parsing, never by prefix."""
import asyncio
import json
import secrets
import subprocess
import sys
import time
from pathlib import Path

import httpx
import websockets

PROXY = "http://127.0.0.1:15900"
JAEGER = "http://127.0.0.1:15903"
RIG = Path("/home/yucheng_berri_ai/w/wt-lit11969-lpr8-a981637f/.cvm-out/lpr")
RIG4 = RIG / "rb4b9"
WIRES = {
    "anthropic": RIG4 / "wire-anthropic.jsonl",
    "openai": RIG4 / "wire-openai.jsonl",
    "cursor": RIG4 / "wire-cursor.jsonl",
    "mcp": RIG4 / "wire-mcp.jsonl",
    "fail500": RIG4 / "fail500.jsonl",
}
MASTER = {"Authorization": "Bearer " + (RIG / "master.key").read_text().strip()}
label, out_path = sys.argv[1], sys.argv[2]
only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
BAG_EVENTS = RIG4 / f"bag-{label}.jsonl"

WATCH_EXACT = {
    "litellm.team.id", "litellm.team.alias", "litellm.team.metadata", "litellm.api_key.hash", "litellm.end_user.id",
    "gen_ai.request.model", "litellm.provider.model", "user.id", "session.id", "lpr.caller", "lpr.long",
    "enduser.id", "litellm.session.id",
}
CALLER_BAG = ",".join([
    "litellm.team.id=caller-team", "litellm.team.alias=caller-alias", "litellm.api_key.hash=caller-hash",
    "gen_ai.request.model=caller-model", "litellm.metadata.lpr_caller=from-caller",
    "litellm.metadata.user_api_key_user_id=caller-uid", "user.id=caller-user", "lpr.caller=1",
])


def tid() -> str:
    return secrets.token_hex(16)


def sid() -> str:
    return secrets.token_hex(8)


def caller_ctx() -> dict:
    t, s = tid(), sid()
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
                "dest": k, "path": rec.get("path"),
                "traceparent": hdrs.get("traceparent", rec.get("traceparent")),
                "tracestate": hdrs.get("tracestate"),
                "baggage": hdrs.get("baggage", rec.get("baggage")),
                "header_keys": sorted(hdrs),
                "body_head": (rec.get("body") or rec.get("body_head") or "")[:400],
            })
    return seen


results: dict = {"label": label, "cells": {}, "setup": {}}
client = httpx.Client(base_url=PROXY, timeout=90)


def want(tag: str) -> bool:
    return only is None or tag in only


def body_chat(tag: str, model: str = "lpr-gpt", **extra) -> dict:
    return {"model": model, "max_tokens": 5, "messages": [{"role": "user", "content": f"Say ok. lpr-{tag}."}], **extra}


def record(tag: str, resp: httpx.Response | None, offs, caller: dict | None, started: float, extra: dict | None = None,
           error: str | None = None) -> dict:
    time.sleep(0.5)
    cell = {
        "status": resp.status_code if resp is not None else f"client-error {error}",
        "traceresponse": resp.headers.get("traceresponse") if resp is not None else None,
        "call_id": resp.headers.get("x-litellm-call-id") if resp is not None else None,
        "elapsed_s": round(time.monotonic() - started, 2),
        "upstream": wire_since(offs),
        "caller": caller or {},
        "marker": f"lpr-{tag}.",
        **(extra or {}),
    }
    if resp is not None and resp.headers.get("content-type", "").startswith("application/json"):
        try:
            j = resp.json()
            cell["body_keys"] = sorted(j) if isinstance(j, dict) else None
            cell["resp_id"] = j.get("id") if isinstance(j, dict) and isinstance(j.get("id"), str) else None
            cell["error"] = (j.get("error") or {}).get("message", "")[:200] if isinstance(j, dict) and isinstance(j.get("error"), dict) else None
        except Exception:
            pass
    results["cells"][tag] = cell
    print(f"[{label}] {tag}: {cell['status']} up={len(cell['upstream'])} {cell['elapsed_s']}s", flush=True)
    return cell


def post(tag: str, path: str, headers, body, caller=None, timeout=90) -> dict:
    offs, t0 = wire_offsets(), time.monotonic()
    try:
        r = client.post(path, headers=headers, json=body, timeout=timeout)
        return record(tag, r, offs, caller, t0)
    except httpx.HTTPError as e:
        return record(tag, None, offs, caller, t0, error=type(e).__name__)


def setup() -> tuple[dict, str]:
    team = client.post("/team/new", headers=MASTER, json={"team_alias": f"lpr-team-{label}"}).json()
    team_id = team.get("team_id")
    key = client.post("/key/generate", headers=MASTER, json={
        "team_id": team_id, "key_alias": f"lpr-bag-{label}-{secrets.token_hex(3)}",
        "allowed_passthrough_routes": ["/relay/forward", "/relay/plain", "/anthropic/v1/messages"],
    }).json().get("key")
    results["setup"] = {"team_id": team_id, "key_set": bool(key)}
    return {"Authorization": f"Bearer {key}"}, team_id


def stream_cell(tag: str, headers: dict, model: str, disconnect_after: int | None, caller: dict) -> None:
    offs, t0 = wire_offsets(), time.monotonic()
    chunks, text, finish, resp_id = 0, "", None, None
    body = body_chat(tag, model=model, stream=True, max_tokens=300 if disconnect_after else 8)
    if disconnect_after:
        body["messages"][0]["content"] = f"Count from 1 to 200 separated by spaces. lpr-{tag}."
    try:
        with httpx.Client(base_url=PROXY, timeout=90) as c, c.stream("POST", "/chat/completions", headers=headers, json=body) as r:
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue
                if line == "data: [DONE]":
                    break
                chunks += 1
                try:
                    ch = json.loads(line[6:])
                    resp_id = ch.get("id") or resp_id
                    delta = (ch.get("choices") or [{}])[0]
                    text += (delta.get("delta") or {}).get("content") or ""
                    finish = delta.get("finish_reason") or finish
                except Exception:
                    pass
                if disconnect_after and chunks >= disconnect_after:
                    break
            resp = r
        record(tag, resp, offs, caller, t0, extra={"chunks": chunks, "text_len": len(text), "finish": finish,
                                                     "disconnected": bool(disconnect_after), "resp_id": resp_id})
    except httpx.HTTPError as e:
        record(tag, None, offs, caller, t0, error=type(e).__name__)


async def realtime_cell(tag: str, key_headers: dict, abrupt: bool) -> None:
    offs, t0 = wire_offsets(), time.monotonic()
    c = caller_ctx()
    hdrs = {**key_headers, "traceparent": c["traceparent"], "baggage": CALLER_BAG}
    first, status = None, None
    try:
        ws = await websockets.connect("ws://127.0.0.1:15900/v1/realtime?model=lpr-realtime", additional_headers=hdrs,
                                      open_timeout=30)
        status = 101
        msg = await asyncio.wait_for(ws.recv(), timeout=30)
        first = json.loads(msg).get("type")
        if abrupt:
            ws.transport.abort()
            status = "101-aborted-by-client"
        else:
            await ws.send(json.dumps({"type": "session.update", "session": {"type": "realtime", "instructions": f"lpr-{tag}."}}))
            try:
                nxt = await asyncio.wait_for(ws.recv(), timeout=15)
                first = f"{first},{json.loads(nxt).get('type')}"
            except Exception:
                pass
            await ws.close()
    except Exception as e:
        status = f"client-error {type(e).__name__}: {str(e)[:120]}"
    time.sleep(1)
    cell = {"status": status, "first_events": first, "caller": c, "marker": f"lpr-{tag}.", "abrupt": abrupt,
            "upstream": wire_since(offs), "elapsed_s": round(time.monotonic() - t0, 2), "traceresponse": None}
    results["cells"][tag] = cell
    print(f"[{label}] {tag}: {status} first={first}", flush=True)


async def concurrency(key_headers: dict) -> None:
    offs = wire_offsets()
    callers = [caller_ctx() for _ in range(24)]

    async def one(ac: httpx.AsyncClient, i: int):
        h = {**key_headers, "traceparent": callers[i]["traceparent"],
             "baggage": f"litellm.metadata.lpr_caller=conc{i},user.id=conc-user-{i},lpr.caller=conc{i}"}
        r = await ac.post("/chat/completions", headers=h, json=body_chat(f"conc{i}"))
        return i, r.status_code, r.headers.get("traceresponse"), r.headers.get("x-litellm-call-id")

    async with httpx.AsyncClient(base_url=PROXY, timeout=120) as ac:
        done = await asyncio.gather(*(one(ac, i) for i in range(24)))
    time.sleep(1)
    for i, status, tr, call_id in done:
        results["cells"][f"conc{i}"] = {"status": status, "traceresponse": tr, "call_id": call_id, "caller": callers[i],
                                         "marker": f"lpr-conc{i}.", "conc_value": f"conc{i}", "upstream": []}
    print(f"[{label}] concurrency statuses: {sorted({d[1] for d in done})}", flush=True)


def mcp_tool_and_server() -> tuple[str, str | None]:
    listed = client.get("/mcp-rest/tools/list", headers=MASTER)
    tools = listed.json().get("tools", []) if listed.status_code == 200 else []
    add = next((t for t in tools if t["name"].endswith("add") and (t.get("mcp_info") or {}).get("server_name") == "lprecho"), None) \
        or next((t for t in tools if t["name"].endswith("add")), None)
    return (add["name"] if add else "add"), (add.get("mcp_info", {}).get("server_id") if add else None)


def run() -> None:
    key, team_id = setup()
    tool, server_id = mcp_tool_and_server()
    cells = [
        ("chat_bag", "/chat/completions", key, CALLER_BAG, body_chat("chat_bag")),
        ("chat_bag_master", "/chat/completions", MASTER, CALLER_BAG, body_chat("chat_bag_master")),
        ("chat_bag_long", "/chat/completions", key,
         "litellm.metadata.lpr_caller=from-caller,user.id=caller-user,lpr.long=" + "a" * 9000, body_chat("chat_bag_long")),
        ("chat_bag_malformed", "/chat/completions", key,
         "=;;,%zz,,a==b,=x,key with space=1,litellm.metadata.lpr_caller=from-caller;prop=1,litellm.team.id,user.id=caller-user",
         body_chat("chat_bag_malformed")),
        ("chat_bag_many", "/chat/completions", key,
         ",".join([f"lpr.m{i}=v" for i in range(200)] + ["litellm.metadata.lpr_caller=from-caller"]), body_chat("chat_bag_many")),
        ("chat_bag_pct", "/chat/completions", key,
         "litellm.metadata.lpr_caller=caf%C3%A9%20x,user.id=%E2%9C%93user", body_chat("chat_bag_pct")),
        ("chat_bag_session", "/chat/completions", key,
         "session.id=lpr-sess-bagsession,litellm.metadata.lpr_caller=from-caller", body_chat("chat_bag_session")),
        ("chat_bag_unauth", "/chat/completions", {}, CALLER_BAG, body_chat("chat_bag_unauth")),
        ("relay_bag", "/relay/forward", key, CALLER_BAG,
         {"model": "gpt-4.1-mini", "max_tokens": 2, "messages": [{"role": "user", "content": "lpr-relay_bag."}]}),
        ("relay_plain_bag", "/relay/plain", key, CALLER_BAG,
         {"model": "gpt-4.1-mini", "max_tokens": 2, "messages": [{"role": "user", "content": "lpr-relay_plain_bag."}]}),
        ("anthropic_bag", "/anthropic/v1/messages", key, CALLER_BAG,
         {"model": "claude-haiku-4-5", "max_tokens": 4, "messages": [{"role": "user", "content": "lpr-anthropic_bag."}]}),
        ("mcp_rest_bag", "/mcp-rest/tools/call", key, CALLER_BAG,
         {"server_id": server_id, "name": tool, "arguments": {"a": 2, "b": 3}}),
        ("messages_bag", "/v1/messages", key, CALLER_BAG,
         {"model": "lpr-gpt", "max_tokens": 5, "messages": [{"role": "user", "content": "Say ok. lpr-messages_bag."}]}),
        ("responses_bag", "/v1/responses", key, CALLER_BAG,
         {"model": "lpr-gpt", "max_output_tokens": 16, "input": "Say ok. lpr-responses_bag."}),
        ("retry_bag", "/chat/completions", key, CALLER_BAG, body_chat("retry_bag", model="lpr-retry")),
    ]
    for tag, path, auth, bag, body in cells:
        if not want(tag):
            continue
        c = caller_ctx()
        post(tag, path, {**auth, "traceparent": c["traceparent"], "baggage": bag}, body, caller=c)

    if want("chat_bag_repeated"):
        c = caller_ctx()
        offs, t0 = wire_offsets(), time.monotonic()
        r = client.post("/chat/completions", headers=[*key.items(), ("traceparent", c["traceparent"]),
                                                      ("baggage", "litellm.metadata.lpr_a=one"),
                                                      ("baggage", "litellm.metadata.lpr_b=two,user.id=caller-user2")],
                        json=body_chat("chat_bag_repeated"))
        record("chat_bag_repeated", r, offs, c, t0)

    if want("mcp_rpc_bag"):
        hdrs = {**key, "Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
        init = client.post("/mcp/", headers=hdrs, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "lpr", "version": "1"}}})
        sess = init.headers.get("mcp-session-id")
        sh = {**hdrs, **({"mcp-session-id": sess} if sess else {})}
        client.post("/mcp/", headers=sh, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        c = caller_ctx()
        post("mcp_rpc_bag", "/mcp/", {**sh, "traceparent": c["traceparent"], "baggage": CALLER_BAG},
             {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                 "name": tool, "arguments": {"a": 1, "b": 2},
                 "_meta": {"traceparent": caller_ctx()["traceparent"], "baggage": "litellm.metadata.lpr_meta=from-meta,user.id=meta-user"}}},
             caller=c)

    if want("chat_bag_stream"):
        c = caller_ctx()
        stream_cell("chat_bag_stream", {**key, "traceparent": c["traceparent"], "baggage": CALLER_BAG}, "lpr-gpt", None, c)
    if want("chat_bag_disconnect"):
        c = caller_ctx()
        stream_cell("chat_bag_disconnect", {**key, "traceparent": c["traceparent"], "baggage": CALLER_BAG}, "lpr-gpt-direct", 3, c)
        time.sleep(4)
    if want("realtime_bag"):
        asyncio.run(realtime_cell("realtime_bag", key, abrupt=False))
    if want("realtime_bag_abort"):
        asyncio.run(realtime_cell("realtime_bag_abort", key, abrupt=True))
    if want("conc"):
        asyncio.run(concurrency(key))
    # after-traffic liveness: a plain request must still work once the disconnect/abort cells ran
    if want("after_alive"):
        c = caller_ctx()
        post("after_alive", "/chat/completions", {**key, "traceparent": c["traceparent"]}, body_chat("after_alive"), caller=c)


def jaeger(trace_id: str) -> list[dict]:
    try:
        r = httpx.get(f"{JAEGER}/api/traces/{trace_id}", timeout=10)
        data = r.json().get("data") or [] if r.status_code == 200 else []
    except Exception:
        return []
    spans = []
    for t in data:
        for s in t["spans"]:
            tags = {tg["key"]: tg["value"] for tg in s.get("tags", [])}
            watched = {k: v for k, v in tags.items() if k in WATCH_EXACT or k.startswith("litellm.metadata.") or k.startswith("lpr.")}
            spans.append({
                "span": s["spanID"], "name": s["operationName"], "kind": tags.get("span.kind"),
                "parent": next((ref["spanID"] for ref in s.get("references", []) if ref["refType"] == "CHILD_OF"), None),
                "links": [ref["traceID"] for ref in s.get("references", []) if ref["refType"] == "FOLLOWS_FROM"],
                "watched": watched, "trace": s["traceID"],
            })
    return spans


def attach_observations(team_id: str | None) -> None:
    time.sleep(8)
    for tag, cell in results["cells"].items():
        tr = cell.get("traceresponse")
        ptid = tr.split("-")[1] if tr and tr.count("-") == 3 else None
        cell["proxy_spans"] = jaeger(ptid) if ptid else []
        ctid = (cell.get("caller") or {}).get("trace")
        cell["caller_spans"] = jaeger(ctid) if ctid and ctid != ptid else []
    events = [json.loads(line) for line in BAG_EVENTS.read_text().splitlines()] if BAG_EVENTS.exists() else []
    for tag, cell in results["cells"].items():
        mk = cell["marker"]
        cell["hook_events"] = [{k: e[k] for k in ("event", "baggage", "span_name", "span_recording", "thread")}
                               for e in events if e.get("marker") == mk]
    # spend rows, polled until the batch writer has flushed
    ids = {f"{tag}/{k}": cell[k] for tag, cell in results["cells"].items() for k in ("call_id", "resp_id") if cell.get(k)}
    rows = {}
    for _ in range(18):
        q = ("select request_id, coalesce(session_id,''), coalesce(request_tags::text,''), coalesce(status,''), "
             "coalesce(end_user,''), coalesce(metadata->>'user_api_key_team_id',''), coalesce(\"user\",'') "
             "from \"LiteLLM_SpendLogs\" where request_id in (" + ",".join(f"'{v}'" for v in ids.values()) + ")") if ids else None
        if not q:
            break
        out = subprocess.run(["docker", "exec", "lit11969-lpr8-pg", "psql", "-U", "llmproxy", "-d", "litellm", "-At", "-F", "\t", "-c", q],
                             capture_output=True, text=True).stdout
        rows = {line.split("\t")[0]: line.split("\t")[1:] for line in out.splitlines() if line.strip()}
        if len(rows) >= len(results["cells"]) - 6:
            break
        time.sleep(5)
    for tag, cell in results["cells"].items():
        r = rows.get(cell.get("call_id") or "") or rows.get(cell.get("resp_id") or "")
        tr = cell.get("traceresponse")
        ptid = tr.split("-")[1] if tr and tr.count("-") == 3 else None
        sess = None if r is None else r[0]
        sess_rel = ("caller-trace" if sess == (cell.get("caller") or {}).get("trace") else "proxy-trace" if sess == ptid
                    else sess if (sess or "").startswith("lpr-") else "<other>" if sess else "")
        cell["spend_row"] = None if r is None else {"session_id": sess_rel, "request_tags": r[1], "status": r[2],
                                                    "end_user": r[3], "team_id": "<team>" if r[4] == team_id else r[4],
                                                    "user": r[5]}


try:
    run()
finally:
    attach_observations(results["setup"].get("team_id"))
    Path(out_path).write_text(json.dumps(results, indent=1))
    print(f"[{label}] wrote {out_path}", flush=True)
