"""drive.py <leg> <outdir> [scenario-set]: run the scenario list against base (a, :24720) and head (b, :24721)."""
import asyncio
import base64
import json
import os
import secrets
import subprocess
import sys
import time

import httpx

LEG, OUT = sys.argv[1], sys.argv[2]
SET = sys.argv[3] if len(sys.argv) > 3 else "main"
SIDES = os.environ.get("RIG_SIDES", "a,b").split(",")
R = os.path.expanduser("~/rig-lpr93b")
PORT = {"a": 24720, "b": 24721}
MK = {s: open(f"{R}/mk-{s}").read().strip() for s in SIDES}
os.makedirs(OUT, exist_ok=True)
RUN = secrets.token_hex(3)


def tp():
    tid = secrets.token_hex(16)
    return tid, f"00-{tid}-{secrets.token_hex(8)}-01"


def url(side, path):
    return f"http://127.0.0.1:{PORT[side]}{path}"


def summarize(resp, stream=False):
    text = resp.text if not stream else resp
    out = {"status": resp.status_code, "hdr_names": sorted(h.lower() for h in resp.headers.keys()),
           "applied": resp.headers.get("x-litellm-applied-guardrails"),
           "call_id": resp.headers.get("x-litellm-call-id")}
    ct = resp.headers.get("content-type", "")
    if "json" in ct:
        try:
            j = resp.json()
            out["body_keys"] = sorted(j.keys()) if isinstance(j, dict) else type(j).__name__
            out["err"] = (json.dumps(j.get("error") or j.get("detail"))[:300]) if isinstance(j, dict) and (j.get("error") or j.get("detail")) else None
        except Exception:
            out["body_head"] = resp.text[:200]
    elif "event-stream" in ct:
        events = [l for l in resp.text.splitlines() if l.startswith("data:")]
        out["sse_events"] = len(events)
        out["sse_done"] = any(l.strip() == "data: [DONE]" for l in events)
        out["body_head"] = resp.text[:120]
    else:
        out["body_len"] = len(resp.content)
        out["ctype"] = ct.split(";")[0]
    return out


class Ctx:
    def __init__(self, side):
        self.side = side
        self.c = httpx.Client(timeout=90)
        self.team_key = None
        self.plain_key = None
        self.mcp_session = None


def setup(ctx):
    h = {"Authorization": f"Bearer {MK[ctx.side]}"}
    r = ctx.c.post(url(ctx.side, "/team/new"), headers=h, json={"team_alias": f"rigteam-{LEG}-{RUN}", "metadata": {"spend_logs_metadata": {"team_tag": "from-team"}, "allowed_passthrough_routes": ["/pt-chat", "/pt-noguard"]}, "object_permission": {"mcp_servers": ["rig-mcp-srv"]}})
    team_id = r.json().get("team_id")
    r = ctx.c.post(url(ctx.side, "/key/generate"), headers=h, json={"team_id": team_id, "metadata": {"spend_logs_metadata": {"key_tag": "from-key"}, "allowed_passthrough_routes": ["/pt-chat", "/pt-noguard"]}, "object_permission": {"mcp_servers": ["rig-mcp-srv"]}})
    ctx.team_key = r.json().get("key")
    r = ctx.c.post(url(ctx.side, "/key/generate"), headers=h, json={})
    ctx.plain_key = r.json().get("key")
    r = ctx.c.post(url(ctx.side, "/user/new"), headers=h, json={"user_id": f"rig-user-{LEG}-{RUN}"})
    ctx.user_key = r.json().get("key")
    assert ctx.team_key and ctx.plain_key, (r.status_code, r.text[:300])


def H(ctx, traceparent, key=None, slm_header=None, extra=None):
    h = {"Authorization": f"Bearer {key or ctx.team_key}", "traceparent": traceparent}
    if slm_header is not None:
        h["x-litellm-spend-logs-metadata"] = slm_header if isinstance(slm_header, str) else json.dumps(slm_header)
    if extra:
        h.update(extra)
    return h


def chat_body(tag, slm=None, stream=False, model="gpt-real", **kw):
    b = {"model": model, "messages": [{"role": "user", "content": f"Reply with the single word ok. ref {tag}."}], "max_tokens": 5, "stream": stream}
    if slm is not None:
        b["metadata"] = {"spend_logs_metadata": slm}
    b.update(kw)
    return b


def post(ctx, path, headers, **kw):
    return summarize(ctx.c.post(url(ctx.side, path), headers=headers, **kw))


# ---------------- MCP JSON-RPC over streamable HTTP ----------------
def _rpc_result(resp):
    ct = resp.headers.get("content-type", "")
    if "event-stream" in ct:
        for line in resp.text.splitlines():
            if line.startswith("data:"):
                try:
                    return json.loads(line[5:].strip())
                except Exception:
                    pass
        return None
    try:
        return resp.json()
    except Exception:
        return None


def mcp_session(ctx, native=False):
    if not native and ctx.mcp_session:
        return ctx.mcp_session
    if native and getattr(ctx, "native_session", None):
        return ctx.native_session
    tid, tpv = tp()
    h = {"Authorization": f"Bearer {ctx.user_key if native else ctx.team_key}", "Accept": "application/json, text/event-stream", "content-type": "application/json", "traceparent": tpv}
    if not native:
        h["x-mcp-servers"] = "rig_mcp"
    r = ctx.c.post(url(ctx.side, "/mcp/"), headers=h, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "rig", "version": "1"}}})
    sid = r.headers.get("mcp-session-id")
    h2 = dict(h)
    if sid:
        h2["mcp-session-id"] = sid
    ctx.c.post(url(ctx.side, "/mcp/"), headers=h2, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    if native:
        ctx.native_session = (sid, h2)
        return ctx.native_session
    ctx.mcp_session = (sid, h2)
    return ctx.mcp_session


def mcp_call(ctx, traceparent, method, params, slm_header=None, native=False):
    sid, base_h = mcp_session(ctx, native)
    h = dict(base_h)
    h["traceparent"] = traceparent
    if slm_header is not None:
        h["x-litellm-spend-logs-metadata"] = json.dumps(slm_header)
    r = ctx.c.post(url(ctx.side, "/mcp/"), headers=h, json={"jsonrpc": "2.0", "id": int(time.time() * 1000) % 100000, "method": method, "params": params})
    out = {"status": r.status_code, "hdr_names": sorted(k.lower() for k in r.headers.keys() if k.lower() != "mcp-session-id")}
    res = _rpc_result(r)
    if isinstance(res, dict):
        if "error" in res:
            out["rpc_error"] = json.dumps(res["error"])[:300]
        else:
            result = res.get("result") or {}
            out["is_error"] = result.get("isError")
            if method == "tools/list":
                out["tools"] = sorted(t.get("name") for t in result.get("tools", []))
            else:
                out["content"] = json.dumps(result.get("content"))[:300]
    return out


# ---------------- WebSocket ----------------
async def _ws_open(side, path, headers, first_frame=None, wait=12):
    import websockets
    got = []
    try:
        async with websockets.connect(f"ws://127.0.0.1:{PORT[side]}{path}", additional_headers=headers, open_timeout=20) as ws:
            if first_frame is not None:
                await ws.send(json.dumps(first_frame))
            end = time.time() + wait
            while time.time() < end:
                try:
                    m = await asyncio.wait_for(ws.recv(), timeout=max(0.1, end - time.time()))
                except asyncio.TimeoutError:
                    break
                try:
                    t = json.loads(m).get("type")
                except Exception:
                    t = "binary"
                got.append(t)
                if t in ("session.created", "response.done", "response.completed", "error") and (first_frame is None or t != "session.created"):
                    break
        return {"status": "open", "events": got[:10]}
    except Exception as e:
        return {"status": "error", "exc": type(e).__name__, "msg": str(e)[:200], "events": got[:10]}


def ws(ctx, path, headers, first_frame=None):
    return asyncio.run(_ws_open(ctx.side, path, headers, first_frame))


# ---------------- scenarios ----------------
SC = []


def sc(name, sets=("main",)):
    def deco(f):
        SC.append((name, sets, f))
        return f
    return deco


@sc("chat_basic")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/chat/completions", H(ctx, tpv), json=chat_body(tag, {"caller_tag": tag, "dot.key": "dotted-" + tag, "gr_detail.rule": "forged-literal", "gr_decision": "forged-body", "unlisted": "u-" + tag}))


@sc("chat_stream_end")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/chat/completions", H(ctx, tpv), json=chat_body(tag, {"caller_tag": tag, "stream_decision": "forged-stream"}, stream=True, guardrails=["rig-stream-end"]))


@sc("chat_stream_plain")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/chat/completions", H(ctx, tpv), json=chat_body(tag, {"caller_tag": tag, "post_decision": "forged-post"}, stream=True))


@sc("chat_block")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/chat/completions", H(ctx, tpv), json=chat_body(tag, {"caller_tag": "block-" + tag}))


@sc("chat_clear")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/chat/completions", H(ctx, tpv), json=chat_body(tag, {"caller_tag": "clear-" + tag}))


@sc("chat_header")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/chat/completions", H(ctx, tpv, slm_header={"caller_tag": tag, "gr_decision": "forged-header"}), json=chat_body(tag))


@sc("chat_header_body")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/chat/completions", H(ctx, tpv, slm_header={"caller_tag": "H-" + tag}), json=chat_body(tag, {"caller_tag": "B-" + tag}))


@sc("chat_plainkey")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/chat/completions", H(ctx, tpv, key=ctx.plain_key), json=chat_body(tag, {"caller_tag": tag}))


@sc("chat_keyforge")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/chat/completions", H(ctx, tpv), json=chat_body(tag, {"caller_tag": tag, "key_tag": "forged-key", "team_tag": "forged-team"}))


@sc("chat_provider_401")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/chat/completions", H(ctx, tpv), json=chat_body(tag, {"caller_tag": tag}, model="badkey"))


@sc("chat_provider_401_stream")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/chat/completions", H(ctx, tpv), json=chat_body(tag, {"caller_tag": tag}, model="badkey", stream=True))


@sc("chat_slow_timeout")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/chat/completions", H(ctx, tpv), json=chat_body(tag, {"caller_tag": tag}, model="slow"))


@sc("chat_long_value")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/chat/completions", H(ctx, tpv), json=chat_body(tag, {"caller_tag": tag, "long": "L" * 5000}))


@sc("messages")
def _(ctx, tag, tpv):
    b = {"model": "gpt-real", "max_tokens": 5, "messages": [{"role": "user", "content": f"Reply ok. ref {tag}."}]}
    return post(ctx, "/v1/messages", H(ctx, tpv, slm_header={"caller_tag": tag}), json=b)


@sc("messages_stream")
def _(ctx, tag, tpv):
    b = {"model": "gpt-real", "max_tokens": 5, "stream": True, "messages": [{"role": "user", "content": f"Reply ok. ref {tag}."}]}
    return post(ctx, "/v1/messages", H(ctx, tpv, slm_header={"caller_tag": tag}), json=b)


@sc("responses")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/responses", H(ctx, tpv, slm_header={"caller_tag": tag}), json={"model": "gpt-real", "input": f"Reply ok. ref {tag}.", "max_output_tokens": 16})


@sc("responses_stream")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/responses", H(ctx, tpv, slm_header={"caller_tag": tag}), json={"model": "gpt-real", "input": f"Reply ok. ref {tag}.", "max_output_tokens": 16, "stream": True})


@sc("embeddings")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/embeddings", H(ctx, tpv, slm_header={"caller_tag": tag}), json={"model": "emb", "input": f"ref {tag}"})


@sc("moderations")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/moderations", H(ctx, tpv, slm_header={"caller_tag": tag}), json={"model": "mod", "input": f"ref {tag}"})


@sc("speech")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/audio/speech", H(ctx, tpv, slm_header={"caller_tag": tag}), json={"model": "tts", "input": "ok", "voice": "alloy"})


@sc("transcription")
def _(ctx, tag, tpv):
    audio = open(f"{R}/ok.mp3", "rb").read()
    return post(ctx, "/v1/audio/transcriptions", H(ctx, tpv, slm_header={"caller_tag": tag}), data={"model": "stt"}, files={"file": ("ok.mp3", audio, "audio/mpeg")})


@sc("files_cycle")
def _(ctx, tag, tpv):
    line = json.dumps({"custom_id": tag, "method": "POST", "url": "/v1/chat/completions", "body": {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "ok"}], "max_tokens": 1}})
    up = ctx.c.post(url(ctx.side, "/v1/files"), headers=H(ctx, tpv, slm_header={"caller_tag": tag}), data={"purpose": "batch", "custom_llm_provider": "openai"}, files={"file": (f"{tag}.jsonl", line.encode(), "application/jsonl")})
    out = {"upload": summarize(up)}
    fid = up.json().get("id") if up.status_code == 200 else None
    ctx.file_id = fid
    if fid:
        for nm, (m, p) in {"get": ("GET", f"/v1/files/{fid}"), "content": ("GET", f"/v1/files/{fid}/content")}.items():
            t2, tp2 = tp()
            r = ctx.c.request(m, url(ctx.side, p), headers=H(ctx, tp2, slm_header={"caller_tag": f"{tag}-{nm}"}), params={"custom_llm_provider": "openai"})
            out[nm] = summarize(r)
            out[nm]["trace"] = t2
    return out


@sc("batch_cycle")
def _(ctx, tag, tpv):
    fid = getattr(ctx, "file_id", None)
    if not fid:
        return {"skipped": "no file"}
    r = ctx.c.post(url(ctx.side, "/v1/batches"), headers=H(ctx, tpv, slm_header={"caller_tag": tag}), json={"input_file_id": fid, "endpoint": "/v1/chat/completions", "completion_window": "24h", "custom_llm_provider": "openai"})
    out = {"create": summarize(r)}
    bid = r.json().get("id") if r.status_code == 200 else None
    if bid:
        t2, tp2 = tp()
        rc = ctx.c.post(url(ctx.side, f"/v1/batches/{bid}/cancel"), headers=H(ctx, tp2, slm_header={"caller_tag": f"{tag}-cancel"}), params={"custom_llm_provider": "openai"})
        out["cancel"] = summarize(rc)
        out["cancel"]["trace"] = t2
    return out


@sc("file_delete")
def _(ctx, tag, tpv):
    fid = getattr(ctx, "file_id", None)
    if not fid:
        return {"skipped": "no file"}
    r = ctx.c.delete(url(ctx.side, f"/v1/files/{fid}"), headers=H(ctx, tpv, slm_header={"caller_tag": tag}), params={"custom_llm_provider": "openai"})
    return summarize(r)


@sc("ft_list")
def _(ctx, tag, tpv):
    r = ctx.c.get(url(ctx.side, "/v1/fine_tuning/jobs"), headers=H(ctx, tpv, slm_header={"caller_tag": tag}), params={"custom_llm_provider": "openai"})
    return summarize(r)


@sc("rt_client_secret")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/realtime/client_secrets", H(ctx, tpv, slm_header={"caller_tag": tag}), json={"model": "rt"})


@sc("rt_ws_open")
def _(ctx, tag, tpv):
    return ws(ctx, "/v1/realtime?model=rt", H(ctx, tpv, slm_header={"caller_tag": tag}))


@sc("rt_ws_block")
def _(ctx, tag, tpv):
    return ws(ctx, "/v1/realtime?model=rt", H(ctx, tpv, slm_header={"caller_tag": "block-" + tag}))


@sc("images", ("extra", "extra2"))
def _(ctx, tag, tpv):
    return post(ctx, "/v1/images/generations", H(ctx, tpv, slm_header={"caller_tag": tag}), json={"model": "img", "prompt": "a small black dot", "size": "1024x1024", "quality": "low", "n": 1})


@sc("responses_ws", ("extra", "extra2"))
def _(ctx, tag, tpv):
    return ws(ctx, "/v1/responses?model=gpt-direct", H(ctx, tpv, slm_header={"caller_tag": tag, "gr_decision": "forged-ws"}),
              first_frame={"type": "response.create", "model": "gpt-direct", "input": f"Reply ok. ref {tag}.", "max_output_tokens": 16})


@sc("responses_ws_block", ("extra", "extra2"))
def _(ctx, tag, tpv):
    return ws(ctx, "/v1/responses?model=gpt-direct", H(ctx, tpv, slm_header={"caller_tag": "block-" + tag}),
              first_frame={"type": "response.create", "model": "gpt-direct", "input": f"Reply ok. ref {tag}.", "max_output_tokens": 16})


@sc("rt_ws_open_again", ("extra",))
def _(ctx, tag, tpv):
    return ws(ctx, "/v1/realtime?model=rt", H(ctx, tpv, slm_header={"caller_tag": tag}))


@sc("pt_block_fresh", ("extra",))
def _(ctx, tag, tpv):
    return post(ctx, "/pt-chat", H(ctx, tpv), json=chat_body(tag, {"caller_tag": "block-" + tag}, model="gpt-4o-mini"))


@sc("pt_header_body_extra", ("extra",))
def _(ctx, tag, tpv):
    return post(ctx, "/pt-chat", H(ctx, tpv, slm_header={"caller_tag": "H-" + tag}), json=chat_body(tag, {"long": "body-only-" + tag}, model="gpt-4o-mini"))


@sc("chat_header_body_extra", ("extra",))
def _(ctx, tag, tpv):
    return post(ctx, "/v1/chat/completions", H(ctx, tpv, slm_header={"caller_tag": "H-" + tag}), json=chat_body(tag, {"long": "body-only-" + tag}))


@sc("openai_pt_header_body", ("extra",))
def _(ctx, tag, tpv):
    return post(ctx, "/openai/v1/chat/completions", H(ctx, tpv, slm_header={"caller_tag": "H-" + tag}), json=chat_body(tag, {"caller_tag": "B-" + tag, "long": "body-only-" + tag}, model="gpt-4o-mini"))


@sc("pt_body")
def _(ctx, tag, tpv):
    return post(ctx, "/pt-chat", H(ctx, tpv), json=chat_body(tag, {"caller_tag": tag}, model="gpt-4o-mini"))


@sc("pt_header_forged")
def _(ctx, tag, tpv):
    return post(ctx, "/pt-chat", H(ctx, tpv, slm_header={"caller_tag": tag, "gr_decision": "forged-header"}), json=chat_body(tag, model="gpt-4o-mini"))


@sc("pt_header_body")
def _(ctx, tag, tpv):
    return post(ctx, "/pt-chat", H(ctx, tpv, slm_header={"caller_tag": "H-" + tag}), json=chat_body(tag, {"caller_tag": "B-" + tag}, model="gpt-4o-mini"))


@sc("pt_block")
def _(ctx, tag, tpv):
    return post(ctx, "/pt-chat", H(ctx, tpv), json=chat_body(tag, {"caller_tag": "block-" + tag}, model="gpt-4o-mini"))


@sc("pt_stream")
def _(ctx, tag, tpv):
    return post(ctx, "/pt-chat", H(ctx, tpv, slm_header={"caller_tag": tag}), json=chat_body(tag, model="gpt-4o-mini", stream=True))


@sc("pt_noguard_header")
def _(ctx, tag, tpv):
    return post(ctx, "/pt-noguard", H(ctx, tpv, slm_header={"caller_tag": tag, "gr_decision": "forged-header"}), json=chat_body(tag, model="gpt-4o-mini"))


@sc("openai_pt")
def _(ctx, tag, tpv):
    return post(ctx, "/openai/v1/chat/completions", H(ctx, tpv, slm_header={"caller_tag": tag, "gr_decision": "forged-header"}), json=chat_body(tag, {"caller_tag": "B-" + tag}, model="gpt-4o-mini"))


@sc("mcp_list")
def _(ctx, tag, tpv):
    return mcp_call(ctx, tpv, "tools/list", {}, slm_header={"caller_tag": tag})


@sc("mcp_echo")
def _(ctx, tag, tpv):
    return mcp_call(ctx, tpv, "tools/call", {"name": "rig_mcp-echo", "arguments": {"text": tag}}, slm_header={"caller_tag": tag, "gr_decision": "forged-header"})


@sc("mcp_block")
def _(ctx, tag, tpv):
    return mcp_call(ctx, tpv, "tools/call", {"name": "rig_mcp-echo", "arguments": {"text": "block-" + tag}}, slm_header={"caller_tag": tag, "gr_decision": "forged-header"})


@sc("mcp_blank")
def _(ctx, tag, tpv):
    return mcp_call(ctx, tpv, "tools/call", {"name": "rig_mcp-echo", "arguments": {"text": "blank-" + tag}}, slm_header={"caller_tag": tag, "gr_decision": "forged-header"})


@sc("mcp_fail")
def _(ctx, tag, tpv):
    return mcp_call(ctx, tpv, "tools/call", {"name": "rig_mcp-fail", "arguments": {"text": tag}}, slm_header={"caller_tag": tag, "gr_decision": "forged-header"})


@sc("mcp_native")
def _(ctx, tag, tpv):
    return mcp_call(ctx, tpv, "tools/call", {"name": "litellm_list_artifacts", "arguments": {"litellm_tool_target": "litellm_artifacts"}}, slm_header={"caller_tag": tag, "gr_decision": "forged-header"}, native=True)


@sc("mcp_rest")
def _(ctx, tag, tpv):
    return post(ctx, "/mcp-rest/tools/call", H(ctx, tpv, slm_header={"caller_tag": tag, "gr_decision": "forged-header"}), json={"name": "rig_mcp-echo", "arguments": {"text": tag}, "server_id": "rig-mcp-srv"})


@sc("auth_badkey")
def _(ctx, tag, tpv):
    return post(ctx, "/v1/chat/completions", H(ctx, tpv, key="<redacted>", slm_header={"caller_tag": tag}), json=chat_body(tag, {"caller_tag": tag}))


@sc("auth_none")
def _(ctx, tag, tpv):
    return summarize(ctx.c.post(url(ctx.side, "/v1/chat/completions"), headers={"traceparent": tpv, "x-litellm-spend-logs-metadata": json.dumps({"caller_tag": tag})}, json=chat_body(tag, {"caller_tag": tag})))


@sc("pt_auth_badkey")
def _(ctx, tag, tpv):
    return post(ctx, "/pt-chat", H(ctx, tpv, key="<redacted>", slm_header={"caller_tag": tag}), json=chat_body(tag, {"caller_tag": tag}, model="gpt-4o-mini"))


# ---- hostile header values (failure-mode leg) ----
HOSTILE = {
    "int": "5", "list": "[1, 2]", "empty": "", "string": '"just-a-string"', "badjson": "{not json",
    "inner_int": '{"caller_tag": 5}', "inner_list": '{"caller_tag": ["a"]}', "big": json.dumps({"caller_tag": "B" * 5000}),
    "nested_obj": '{"caller_tag": {"x": 1}, "gr_detail": "flat-string"}',
}
for hname, hval in HOSTILE.items():
    def _mk(hv):
        def f(ctx, tag, tpv):
            return post(ctx, "/v1/chat/completions", H(ctx, tpv, slm_header=hv), json=chat_body(tag))
        return f
    SC.append((f"hostile_chat_{hname}", ("hostile",), _mk(hval)))
    def _mk2(hv):
        def f(ctx, tag, tpv):
            return post(ctx, "/pt-chat", H(ctx, tpv, slm_header=hv), json=chat_body(tag, model="gpt-4o-mini"))
        return f
    SC.append((f"hostile_pt_{hname}", ("hostile",), _mk2(hval)))
    def _mk3(hv):
        def f(ctx, tag, tpv):
            return summarize(ctx.c.post(url(ctx.side, "/v1/chat/completions"), headers={"traceparent": tpv, "x-litellm-spend-logs-metadata": hv}, json=chat_body(tag)))
        return f
    SC.append((f"hostile_unauth_{hname}", ("hostile",), _mk3(hval)))


def _dup(ctx, tag, tpv):
    h = [("authorization", f"Bearer {ctx.team_key}"), ("traceparent", tpv), ("x-litellm-spend-logs-metadata", json.dumps({"caller_tag": "dup1-" + tag})), ("x-litellm-spend-logs-metadata", json.dumps({"caller_tag": "dup2-" + tag})), ("content-type", "application/json")]
    return summarize(ctx.c.post(url(ctx.side, "/v1/chat/completions"), headers=h, content=json.dumps(chat_body(tag))))


SC.append(("hostile_chat_duplicate_header", ("hostile",), _dup))


def run():
    results = {}
    ctxs = {s: Ctx(s) for s in SIDES}
    for s in SIDES:
        setup(ctxs[s])
    with open(f"{OUT}/keys.json", "w") as f:
        json.dump({s: {"team_key_tail": ctxs[s].team_key[-6:]} for s in SIDES}, f)
    if os.environ.get("RIG_WARM"):
        for s in SIDES:
            for _ in range(12):
                ctxs[s].c.get(url(s, "/v1/models"), headers={"Authorization": f"Bearer {ctxs[s].team_key}"})
                ctxs[s].c.get(url(s, "/v1/models"), headers={"Authorization": f"Bearer {ctxs[s].plain_key}"})
    if os.environ.get("RIG_PRE_HOOK"):
        print("pre-hook:", subprocess.run(os.environ["RIG_PRE_HOOK"], shell=True, capture_output=True, text=True).returncode, flush=True)
    only = os.environ.get("RIG_ONLY")
    for name, sets, fn in SC:
        if not set(SET.split("+")) & set(sets):
            continue
        if only and name not in only.split(","):
            continue
        tag = f"{LEG}-{name}-{RUN}"
        tid, tpv = tp()
        results[name] = {"tag": tag, "trace": tid}
        for s in SIDES:
            t0 = time.time()
            try:
                r = fn(ctxs[s], tag, tpv)
            except Exception as e:
                r = {"exception": f"{type(e).__name__}: {str(e)[:300]}"}
            r["secs"] = round(time.time() - t0, 2)
            results[name][s] = r
            print(f"{name:32s} {s} {json.dumps({k: v for k, v in r.items() if k in ('status', 'err', 'exception', 'secs', 'rpc_error', 'is_error', 'events')})[:220]}", flush=True)
        with open(f"{OUT}/results.json", "w") as f:
            json.dump(results, f, indent=1)
    if os.environ.get("RIG_POST_HOOK"):
        print("post-hook:", subprocess.run(os.environ["RIG_POST_HOOK"], shell=True, capture_output=True, text=True).returncode, flush=True)
    print("done", len(results))


if __name__ == "__main__":
    run()
