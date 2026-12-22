"""qa87 driver: sends every case to one proxy and records what the client saw.

usage: drive.py <leg> <port> <master key file> <vkey file> [case,case,...]
Writes ~/rig-qa87/out/<leg>-sent.jsonl, one record per case.
"""
import asyncio
import json
import os
import secrets
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

LEG, PORT = sys.argv[1], int(sys.argv[2])
MK = Path(sys.argv[3]).read_text().strip()
VKEY = Path(sys.argv[4]).read_text().strip()
ADMINKEY = Path(sys.argv[4].replace(".vkey", ".adminkey")).read_text().strip()
ONLY = set(sys.argv[5].split(",")) if len(sys.argv) > 5 and sys.argv[5] else None
P = f"http://127.0.0.1:{PORT}"
OUT = Path(os.path.expanduser(f"~/rig-qa87/out/{LEG}-sent.jsonl"))
OUT.parent.mkdir(parents=True, exist_ok=True)
CALLER_SPAN = "00f067aa0ba902b7"
OTHER_TRACE = "5eb9c0de5eb9c0de5eb9c0de5eb9c0de"


def mk():
    return "qa-" + secrets.token_hex(6)


def ctx(mark, sampled="01", baggage=True):
    ct = secrets.token_hex(16)
    h = {"traceparent": f"00-{ct}-{CALLER_SPAN}-{sampled}", "tracestate": "vendor=caller"}
    if baggage:
        h["baggage"] = (
            f"litellm.team.id=team-from-caller,user.id=user-from-caller,session.id=sess-{mark},"
            f"litellm.metadata.user_api_key_alias=alias-from-caller,qa.tenant=acme"
        )
    return ct, h


def auth(key=None):
    return {"Authorization": f"Bearer {key or VKEY}", "Content-Type": "application/json"}


def rec(case, mark, ct, sent_headers, method, path, resp=None, body_text=None, extra=None, err=None):
    r = {
        "leg": LEG,
        "case": case,
        "mark": mark,
        "caller_trace": ct,
        "sent": {k: v for k, v in sent_headers.items() if k.lower() not in ("authorization", "x-api-key")},
        "method": method,
        "path": path,
        "ts": time.time(),
    }
    if resp is not None:
        r["status"] = resp.status_code
        r["traceresponse"] = resp.headers.get("traceresponse")
        r["call_id"] = resp.headers.get("x-litellm-call-id")
        r["body"] = (body_text if body_text is not None else resp.text)[:400]
    if err:
        r["error"] = err
    if extra:
        r.update(extra)
    with OUT.open("a") as f:
        f.write(json.dumps(r) + "\n")
    return r


C = httpx.Client(timeout=120)


def chat_body(mark, model="gpt-nano", **kw):
    return {"model": model, "max_tokens": 16, "messages": [{"role": "user", "content": f"Say ok. {mark}"}], "user": f"enduser-{mark}", **kw}


def post(case, path, body, headers_extra, mark, ct, key=None, stream=False, extra=None):
    """One request; a connection-level failure (a worker the shared VM's earlyoom recycled mid-request) is retried
    once, as the OpenAI and Anthropic SDKs do, and the retry is recorded."""
    h = {**auth(key), **headers_extra}
    retried = None
    for attempt in (1, 2):
        try:
            if stream:
                with C.stream("POST", P + path, headers=h, json=body) as resp:
                    text = "".join(resp.iter_text())
                    return rec(case, mark, ct, headers_extra, "POST", path, resp, body_text=text, extra={**(extra or {}), "retried": retried})
            resp = C.post(P + path, headers=h, json=body)
            return rec(case, mark, ct, headers_extra, "POST", path, resp, extra={**(extra or {}), "retried": retried})
        except httpx.TransportError as e:
            if attempt == 2:
                raise
            retried = repr(e)[:160]
            time.sleep(3)


# ---------------- cases ----------------

def c_chat(case="chat"):
    m = mk(); ct, h = ctx(m)
    return post(case, "/v1/chat/completions", chat_body(m), h, m, ct)


def c_chat_stream():
    m = mk(); ct, h = ctx(m)
    return post("chat_stream", "/v1/chat/completions", chat_body(m, stream=True), h, m, ct, stream=True)


def c_messages(stream=False):
    m = mk(); ct, h = ctx(m)
    body = {"model": "claude-haiku", "max_tokens": 16, "messages": [{"role": "user", "content": f"Say ok. {m}"}], "stream": stream}
    return post("messages_stream" if stream else "messages", "/v1/messages", body, {**h, "anthropic-version": "2023-06-01"}, m, ct, stream=stream)


def c_responses():
    m = mk(); ct, h = ctx(m)
    return post("responses", "/v1/responses", {"model": "gpt-nano", "input": f"Say ok. {m}", "max_output_tokens": 16, "user": f"enduser-{m}"}, h, m, ct)


def c_embeddings():
    m = mk(); ct, h = ctx(m)
    return post("embeddings", "/v1/embeddings", {"model": "embed", "input": f"qa {m}"}, h, m, ct)


def c_models():
    m = mk(); ct, h = ctx(m)
    resp = C.get(P + "/v1/models", headers={**auth(), **h})
    return rec("models", m, ct, h, "GET", "/v1/models", resp)


def c_chat_no_tp():
    m = mk()
    return post("chat_no_traceparent", "/v1/chat/completions", chat_body(m), {}, m, None)


def c_chat_unsampled():
    m = mk(); ct, h = ctx(m, sampled="00")
    return post("chat_unsampled", "/v1/chat/completions", chat_body(m), h, m, ct)


def c_chat_malformed():
    m = mk()
    h = {"traceparent": "00-not-a-trace-zz", "tracestate": "vendor=caller"}
    return post("chat_malformed", "/v1/chat/completions", chat_body(m), h, m, None)


def c_chat_401():
    m = mk(); ct, h = ctx(m)
    return post("chat_401", "/v1/chat/completions", chat_body(m), h, m, ct, key="sk-qa87-wrong-key")


def c_chat_bad_model():
    m = mk(); ct, h = ctx(m)
    return post("chat_bad_model", "/v1/chat/completions", chat_body(m, model="no-such-model"), h, m, ct)


def c_langfuse_named():
    m = mk(); ct, h = ctx(m)
    named = str(uuid.uuid4())
    return post("langfuse_named", "/v1/chat/completions", chat_body(m, metadata={"trace_id": named}), h, m, ct,
                extra={"named_trace": named.replace("-", "")})


def c_session_header():
    m = mk(); ct, h = ctx(m)
    h["x-litellm-session-id"] = f"hdr-{m}"
    return post("chat_session_header", "/v1/chat/completions", chat_body(m), h, m, ct)


def relay(case, path, extra=None, baggage=True):
    m = mk(); ct, h = ctx(m, baggage=baggage)
    h.update(extra or {})
    body = {"model": "gpt-5.4-nano", "max_completion_tokens": 16, "messages": [{"role": "user", "content": f"Say ok. {m}"}]}
    return post(case, path, body, h, m, ct)


def c_relays():
    return [
        relay("relay_forward", "/relay/forward"),
        relay("relay_plain", "/relay/plain"),
        relay("relay_preserve", "/relay/preserve"),
        relay("relay_cfgbag", "/relay/cfgbag"),
        relay("relay_cfgtp", "/relay/cfgtp"),
        relay("relay_xpass_tp", "/relay/forward", {"x-pass-traceparent": f"00-{OTHER_TRACE}-1111111111111111-01", "x-pass-tracestate": "vendor=explicit"}),
        relay("relay_xpass_bag", "/relay/forward", {"x-pass-baggage": "xpass.k=explicit"}),
        relay("relay_forward_b3", "/relay/forward", {"x-b3-traceid": "463ac35c9f6413ad48485a3953bb6124"}),
        relay("openai_builtin", "/openai/v1/chat/completions"),
    ]


def c_anthropic_builtin():
    m = mk(); ct, h = ctx(m)
    body = {"model": "claude-haiku-4-5", "max_tokens": 8, "messages": [{"role": "user", "content": f"Say ok. {m}"}]}
    return post("anthropic_builtin", "/anthropic/v1/messages", body, {**h, "anthropic-version": "2023-06-01"}, m, ct)


def c_plugin():
    out = []
    m = mk(); ct, h = ctx(m)
    out.append(post("plugin_tp", "/plugin-proxy/qa-plugin/echo", {"note": m}, h, m, ct, key=MK))
    m = mk(); ct, h = ctx(m); h.pop("traceparent")
    out.append(post("plugin_no_tp", "/plugin-proxy/qa-plugin/echo", {"note": m}, h, m, ct, key=MK))
    return out


def mcp_session(path, key):
    h = {**auth(key), "Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-06-18"}
    init = C.post(P + path, headers=h, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "qa87", "version": "1"}}})
    sid = init.headers.get("mcp-session-id")
    if sid:
        h["MCP-Session-Id"] = sid
    C.post(P + path, headers=h, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    return h, init


def c_mcp(case, path, tool, args_fn, key=None):
    m = mk(); ct, th = ctx(m)
    meta_trace = secrets.token_hex(16)
    h, init = mcp_session(path, key)
    body = {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
        "name": tool, "arguments": args_fn(m), "_meta": {"traceparent": f"00-{meta_trace}-2222222222222222-01",
                                                          "baggage": "litellm.team.id=team-from-meta,qa.meta=1"}}}
    resp = C.post(P + path, headers={**h, **th}, json=body)
    return rec(case, m, ct, th, "POST", path, resp, extra={"meta_trace": meta_trace, "init_status": init.status_code,
                                                           "session": bool(h.get("MCP-Session-Id"))})


def c_mcps():
    return [
        c_mcp("mcp_call", "/mcp", "qa_math-add", lambda m: {"a": 1, "b": 2, "note": m}),
        c_mcp("mcp_call_xh", "/mcp", "qa_math_xh-add", lambda m: {"a": 1, "b": 2, "note": m}),
        c_mcp("admin_mcp_call", "/admin/mcp", "list_keys", lambda m: {}, key=ADMINKEY),
    ]


def c_realtime():
    r = _realtime()
    if r.get("status") != 101:
        time.sleep(3)
        r = _realtime(retried=r.get("error"))
    return r


def _realtime(retried=None):
    import websockets.sync.client as wsc
    m = mk(); ct, h = ctx(m)
    url = f"ws://127.0.0.1:{PORT}/v1/realtime?model=realtime"
    try:
        with wsc.connect(url, additional_headers={**{"Authorization": f"Bearer {VKEY}"}, **h}, open_timeout=30) as ws:
            first = ws.recv(timeout=30)
            status = 101
            th = ws.response.headers.get("traceresponse")
            ws.close()
        r = {"leg": LEG, "case": "realtime_ws", "mark": m, "caller_trace": ct, "sent": h, "method": "WS", "path": "/v1/realtime",
             "status": status, "traceresponse": th, "body": str(first)[:200], "ts": time.time(), "retried": retried}
    except Exception as e:  # noqa: BLE001
        r = {"leg": LEG, "case": "realtime_ws", "mark": m, "caller_trace": ct, "sent": h, "method": "WS", "path": "/v1/realtime",
             "status": None, "error": repr(e)[:300], "ts": time.time(), "retried": retried}
    if r.get("status") == 101 or retried is not None:
        with OUT.open("a") as f:
            f.write(json.dumps(r) + "\n")
    return r


def c_burst(n=20):
    def one(i):
        if i % 2:
            return c_chat(f"burst_chat_{i:02d}")
        m = mk(); ct, h = ctx(m)
        body = {"model": "claude-haiku", "max_tokens": 8, "messages": [{"role": "user", "content": f"Say ok. {m}"}]}
        return post(f"burst_messages_{i:02d}", "/v1/messages", body, {**h, "anthropic-version": "2023-06-01"}, m, ct)
    with ThreadPoolExecutor(n) as ex:
        return list(ex.map(one, range(n)))


def c_sdk_otel():
    """The end user's app: an OTel-instrumented service with an active span and Baggage calls the proxy through the
    OpenAI and Anthropic SDKs, propagating its context with the global W3C propagators (traceparent + baggage)."""
    from opentelemetry import baggage, context, propagate, trace
    from opentelemetry.sdk.trace import TracerProvider
    from openai import OpenAI
    from anthropic import Anthropic

    if not isinstance(trace.get_tracer_provider(), TracerProvider):
        trace.set_tracer_provider(TracerProvider())
    tracer = trace.get_tracer("qa87-client-app")
    out = []
    for case in ("sdk_openai_chat", "sdk_openai_stream", "sdk_anthropic_messages"):
        m = mk()
        tok = context.attach(baggage.set_baggage("session.id", f"sess-{m}", baggage.set_baggage("user.id", "user-from-caller",
                             baggage.set_baggage("litellm.team.id", "team-from-caller"))))
        try:
            with tracer.start_as_current_span("client-app request") as span:
                ct = format(span.get_span_context().trace_id, "032x")
                carrier = {}
                propagate.inject(carrier)
                if case == "sdk_openai_chat":
                    raw = OpenAI(api_key=VKEY, base_url=P + "/v1").chat.completions.with_raw_response.create(
                        model="gpt-nano", max_tokens=16, messages=[{"role": "user", "content": f"Say ok. {m}"}], user=f"enduser-{m}",
                        extra_headers=carrier)
                    resp = raw.http_response; text = raw.parse().choices[0].message.content
                elif case == "sdk_openai_stream":
                    with OpenAI(api_key=VKEY, base_url=P + "/v1").chat.completions.with_streaming_response.create(
                            model="gpt-nano", max_tokens=16, stream=True, messages=[{"role": "user", "content": f"Say ok. {m}"}],
                            user=f"enduser-{m}", extra_headers=carrier) as raw:
                        text = "".join(line for line in raw.iter_lines())[:300]
                        resp = raw.http_response
                else:
                    raw = Anthropic(api_key=VKEY, base_url=P).messages.with_raw_response.create(
                        model="claude-haiku", max_tokens=16, messages=[{"role": "user", "content": f"Say ok. {m}"}],
                        extra_headers=carrier)
                    resp = raw.http_response; text = raw.parse().content[0].text
            sent = {"traceparent": resp.request.headers.get("traceparent"), "baggage": resp.request.headers.get("baggage")}
            out.append(rec(case, m, ct, sent, "POST", resp.request.url.path, resp, body_text=str(text)))
        finally:
            context.detach(tok)
    return out


CASES = {
    "sdk": c_sdk_otel,
    "chat": c_chat,
    "chat_stream": c_chat_stream,
    "messages": lambda: c_messages(False),
    "messages_stream": lambda: c_messages(True),
    "responses": c_responses,
    "embeddings": c_embeddings,
    "models": c_models,
    "chat_no_traceparent": c_chat_no_tp,
    "chat_unsampled": c_chat_unsampled,
    "chat_malformed": c_chat_malformed,
    "chat_401": c_chat_401,
    "chat_bad_model": c_chat_bad_model,
    "langfuse_named": c_langfuse_named,
    "chat_session_header": c_session_header,
    "relays": c_relays,
    "anthropic_builtin": c_anthropic_builtin,
    "plugin": c_plugin,
    "mcp": c_mcps,
    "realtime": c_realtime,
    "burst": c_burst,
}

if __name__ == "__main__":
    for name, fn in CASES.items():
        if ONLY and name not in ONLY:
            continue
        t0 = time.time()
        try:
            try:
                res = fn()
            except httpx.TransportError as first:
                print(f"{name}: retrying after {first!r}", flush=True)
                time.sleep(3)
                res = fn()
        except Exception as e:  # noqa: BLE001
            res = {"case": name, "error": repr(e)[:400]}
            with OUT.open("a") as f:
                f.write(json.dumps({"leg": LEG, **res, "ts": time.time()}) + "\n")
        rs = res if isinstance(res, list) else [res]
        print(f"{name}: {[ (r.get('case'), r.get('status'), r.get('error')) for r in rs][:6]} {time.time()-t0:.1f}s", flush=True)
