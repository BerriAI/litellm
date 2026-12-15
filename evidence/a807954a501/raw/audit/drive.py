"""Baggage audit driver for PR 58687 (LIT-11969), round 5 at a807954a501 (relay, MCP and A2A cells). usage: drive.py <phase>
phases: setup | matrix | bagonly | hostile | tags | observed | relay | mcpx | a2a | burst | session | spendapi | chaos

Every cell sends a fresh caller `baggage` header
  litellm.team.id=team-from-caller-<uuid>,litellm.api_key.hash=hash-from-caller,user.id=user-from-caller-<uuid>,
  session.id=sess-<uuid>,litellm.metadata.user_api_key_alias=alias-from-caller
(hostile cells vary it), as a virtual key that belongs to a real team, with an end user in the body (`user`) for chat and
responses and in `x-litellm-customer-id` for /v1/messages. Most cells also send a fresh caller traceparent, and relay and
A2A cells a fresh caller tracestate `aud7c=caller-ts-<hex>`. Records
what the client saw: status, response id, x-litellm-call-id, traceresponse. collect.py reads the destinations later.
"""
import asyncio
import collections
import hashlib
import inspect
import concurrent.futures as cf
import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import uuid

import httpx

from mkcfg import A2A_AGENTS, A2A_SAME, MCP_SAME, MCP_STATIC, route_tp, route_ts

R = "/Users/yucheng/rigs/lit11969-audit7"
B = os.environ["RIG_BASE"]
MASTER = os.environ["LITELLM_MASTER_KEY"]
LEG, SIDE, FLAG, SHA = os.environ["RIG_LEG"], os.environ["RIG_SIDE"], os.environ["RIG_FLAG"], os.environ["RIG_SHA"]
PHASE = sys.argv[1]
OUT = open(f"{R}/results/{LEG}.jsonl", "a", buffering=1)
LOCK = threading.Lock()
MODEL = "aud7-nano"
PATHS = {"chat": "/v1/chat/completions", "responses": "/v1/responses", "messages": "/v1/messages"}
TK_PATH = f"{os.environ.get('RIG_TK_DIR', R + '/results')}/{LEG}-tk.json"
MCP_SERVERS = ["aud_math", "aud_math_static", "aud_math_static_same", "aud_math_extra"]


def team_and_key():
    if os.path.exists(TK_PATH):
        return json.load(open(TK_PATH))
    h = {"Authorization": f"Bearer {MASTER}"}
    with httpx.Client(base_url=B, timeout=60, trust_env=False) as c:
        team = c.post("/team/new", headers=h, json={"team_alias": f"aud7-team-{LEG}", "object_permission": {"mcp_servers": MCP_SERVERS}, "allowed_passthrough_routes": ["/relay", "/anthropic", "/openai"]})
        team.raise_for_status()
        tid = team.json()["team_id"]
        key = c.post("/key/generate", headers=h, json={"team_id": tid, "key_alias": "aud7-own-alias", "object_permission": {"mcp_servers": MCP_SERVERS}, "allowed_passthrough_routes": ["/relay", "/anthropic", "/openai"]})
        key.raise_for_status()
        k = key.json()
        out = {"team_id": tid, "team_alias": f"aud7-team-{LEG}", "key": k["key"], "key_hash": k.get("token_id") or k.get("token"), "agents": {}}
        # config.yaml declares the A2A agents (mkcfg.A2A_AGENTS); a config agent's id is sha256(agent_name)
        out["agents"] = {kind: hashlib.sha256(f"aud7-a2a-{kind}".encode()).hexdigest() for kind in A2A_AGENTS}
    fd = os.open(TK_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(out, f)
    print(f"[{LEG}] team {tid} (alias aud7-team-{LEG}) and key aud7-own-alias created")
    return out


def fresh():
    team = f"team-from-caller-{uuid.uuid4()}"
    user = f"user-from-caller-{uuid.uuid4()}"
    sess = f"sess-{uuid.uuid4()}"
    end_user = f"end-user-{uuid.uuid4()}"
    bag = f"litellm.team.id={team},litellm.api_key.hash=hash-from-caller,user.id={user},session.id={sess},litellm.metadata.user_api_key_alias=alias-from-caller"
    return {"caller_team": team, "caller_user": user, "session": sess, "end_user": end_user, "baggage": bag}


def tp():
    t, s = secrets.token_hex(16), secrets.token_hex(8)
    return t, s, f"00-{t}-{s}-01"


def prompt(nonce):
    return f"Reply with the single word OK. (audit ref {nonce})"


def body_for(endpoint, nonce, stream, end_user, model=MODEL):
    if endpoint == "chat":
        b = {"model": model, "messages": [{"role": "user", "content": prompt(nonce)}], "user": end_user}
    elif endpoint == "responses":
        b = {"model": model, "input": prompt(nonce), "user": end_user}
    else:
        b = {"model": model, "max_tokens": 200, "messages": [{"role": "user", "content": prompt(nonce)}]}
    if stream:
        b["stream"] = True
    return b


def save(rec):
    rec.update(leg=LEG, side=SIDE, flag=FLAG, sha=SHA, phase=PHASE, at=time.time())
    with LOCK:
        OUT.write(json.dumps(rec) + "\n")


def sse_id(text, endpoint):
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        try:
            d = json.loads(line[5:].strip())
        except Exception:  # noqa: BLE001
            continue
        if endpoint == "responses" and isinstance(d.get("response"), dict) and d["response"].get("id"):
            return d["response"]["id"]
        if endpoint == "messages" and isinstance(d.get("message"), dict) and d["message"].get("id"):
            return d["message"]["id"]
        if endpoint == "chat" and d.get("id"):
            return d["id"]
    return None


def shown(v):
    return v if len(v) < 160 else v[:120] + f"...({len(v)} bytes)"


def curl_cell(name, endpoint, stream, scenario="happy", baggages="default", with_tp=True, auth=True, extra_headers=None,
              body=None, path=None, quiet=False, meta=None, f=None, tp_value=None, ts_value=None):
    f = f or fresh()
    t, s, tpv = tp() if tp_value is None else (tp_value.split("-")[1], tp_value.split("-")[2], tp_value)
    nonce = "n" + secrets.token_hex(6)
    bags = [f["baggage"]] if baggages == "default" else (baggages(f) if callable(baggages) else baggages)
    xh = dict(extra_headers or {})
    if endpoint == "messages" and "x-litellm-customer-id" not in xh and body is None:
        xh["x-litellm-customer-id"] = f["end_user"]
    body = body if body is not None else body_for(endpoint, nonce, stream, f["end_user"])
    path = path or PATHS[endpoint]
    with tempfile.NamedTemporaryFile("w", delete=False, dir=R + "/logs", prefix="hdr-") as hf:
        hdr = hf.name
    with tempfile.NamedTemporaryFile("w", delete=False, dir=R + "/logs", prefix="auth-") as af:
        af.write(f"authorization: Bearer {TK['key']}\n")
        auth_file = af.name
    os.chmod(auth_file, 0o600)
    cmd = ["curl", "-sS", "--max-time", "120", "-D", hdr, "-X", "POST", B + path, "-H", "content-type: application/json"]
    if stream:
        cmd.insert(2, "-N")
    if auth:
        cmd += ["-H", "@" + auth_file]
    if with_tp:
        cmd += ["-H", f"traceparent: {tpv}"]
    if ts_value:
        cmd += ["-H", f"tracestate: {ts_value}"]
    for v in bags:
        cmd += ["-H", f"baggage: {v}" if v != "" else "baggage;"]
    for k, v in xh.items():
        cmd += ["-H", f"{k}: {v}"]
    data = json.dumps(body)
    cmd += ["-d", data]
    display = (f"curl -sS{' -N' if stream else ''} -D - -X POST {B}{path} -H 'content-type: application/json'"
               + (" -H \"Authorization: Bearer $AUD7_VIRTUAL_KEY\"" if auth else "")
               + (f" -H 'traceparent: {tpv}'" if with_tp else "")
               + (f" -H 'tracestate: {ts_value}'" if ts_value else "")
               + "".join(f" -H 'baggage: {shown(v)}'" for v in bags)
               + "".join(f" -H '{k}: {shown(v)}'" for k, v in xh.items())
               + f" -d '{data[:260]}'")
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=150)
    el = round(time.time() - t0, 2)
    os.unlink(auth_file)
    raw_h = open(hdr).read()
    os.unlink(hdr)
    status, hdrs = None, {}
    for line in raw_h.splitlines():
        if line.startswith("HTTP/"):
            status = int(line.split()[1])
        elif ":" in line:
            k, v = line.split(":", 1)
            hdrs[k.strip().lower()] = v.strip()
    text = p.stdout
    rid = None
    if stream:
        rid = sse_id(text, endpoint)
    else:
        try:
            j = json.loads(text)
            rid = j.get("id") if isinstance(j, dict) else None
        except Exception:  # noqa: BLE001
            pass
    rec = dict(name=name, endpoint=path, client="curl", stream=stream, scenario=scenario, cmd=display, caller_t=t if with_tp else None,
               caller_s=s if with_tp else None, caller_tp=tpv if with_tp else None, caller_ts=ts_value, baggage_sent=[shown(v) for v in bags], status=status, rid=rid,
               call_id=hdrs.get("x-litellm-call-id"), tr=hdrs.get("traceresponse"), elapsed=el, nonce=nonce,
               body_head=" ".join(text[:300].split()), body_tail=" ".join(text[-160:].split()) if stream else None,
               complete=("[DONE]" in text or "message_stop" in text or "response.completed" in text) if stream else None,
               curl_rc=p.returncode, **{k: f[k] for k in ("caller_team", "caller_user", "session", "end_user")})
    rec.update(meta or {})
    save(rec)
    if not quiet:
        print(f"[{LEG}] {name}: HTTP {status} rid={rid} call_id={rec['call_id']} traceresponse={rec['tr']} {el}s")
    return rec


def sdk_record(name, endpoint, client, stream, f, t, s, nonce, status, rid, headers, el, display, err=None, scenario="happy"):
    rec = dict(name=name, endpoint=PATHS[endpoint], client=client, stream=stream, scenario=scenario, cmd=display, caller_t=t, caller_s=s,
               baggage_sent=[f["baggage"]], status=status, rid=rid, call_id=headers.get("x-litellm-call-id") if headers else None,
               tr=headers.get("traceresponse") if headers else None, elapsed=el, nonce=nonce, err=err,
               **{k: f[k] for k in ("caller_team", "caller_user", "session", "end_user")})
    save(rec)
    print(f"[{LEG}] {name}: HTTP {status} rid={rid} call_id={rec['call_id']} traceresponse={rec['tr']} {el}s" + (f" ERR {err}" if err else ""))
    return rec


def _xh(f, tpv, messages=False):
    h = {"baggage": f["baggage"]} if tpv is None else {"traceparent": tpv, "baggage": f["baggage"]}
    if messages:
        h["x-litellm-customer-id"] = f["end_user"]
    return h


def openai_sync(endpoint, stream, name=None, with_tp=True, scenario="happy"):
    from openai import OpenAI

    name = name or f"openai-sync-{endpoint}{'-stream' if stream else ''}"
    f = fresh()
    t, s, tpv = tp() if with_tp else (None, None, None)
    nonce = "n" + secrets.token_hex(6)
    c = OpenAI(base_url=B + "/v1", api_key=TK["key"], max_retries=0, timeout=120)
    xh = _xh(f, tpv)
    display = (f"OpenAI(base_url='{B}/v1', api_key=$AUD7_VIRTUAL_KEY).{'chat.completions' if endpoint == 'chat' else 'responses'}.create("
               f"model='{MODEL}', stream={stream}, user='{f['end_user']}', extra_headers={json.dumps(xh)})")
    t0 = time.time()
    try:
        if endpoint == "chat":
            kw = dict(model=MODEL, messages=[{"role": "user", "content": prompt(nonce)}], user=f["end_user"], extra_headers=xh)
            if stream:
                with c.chat.completions.with_streaming_response.create(stream=True, **kw) as r:
                    h, st, rid = r.headers, r.status_code, None
                    for ch in r.parse():
                        rid = rid or ch.id
            else:
                r = c.chat.completions.with_raw_response.create(**kw)
                h, st, rid = r.headers, r.status_code, r.parse().id
        else:
            kw = dict(model=MODEL, input=prompt(nonce), user=f["end_user"], extra_headers=xh)
            if stream:
                with c.responses.with_streaming_response.create(stream=True, **kw) as r:
                    h, st, rid = r.headers, r.status_code, None
                    for ev in r.parse():
                        if ev.type == "response.created":
                            rid = ev.response.id
            else:
                r = c.responses.with_raw_response.create(**kw)
                h, st, rid = r.headers, r.status_code, r.parse().id
        return sdk_record(name, endpoint, "openai-sdk-sync", stream, f, t, s, nonce, st, rid, h, round(time.time() - t0, 2), display, scenario=scenario)
    except Exception as e:  # noqa: BLE001
        return sdk_record(name, endpoint, "openai-sdk-sync", stream, f, t, s, nonce, getattr(e, "status_code", "ERR"), None, getattr(getattr(e, "response", None), "headers", None), round(time.time() - t0, 2), display, err=f"{type(e).__name__}: {str(e)[:300]}", scenario=scenario)


async def openai_async(endpoint, stream):
    from openai import AsyncOpenAI

    name = f"openai-async-{endpoint}{'-stream' if stream else ''}"
    f = fresh()
    t, s, tpv = tp()
    nonce = "n" + secrets.token_hex(6)
    c = AsyncOpenAI(base_url=B + "/v1", api_key=TK["key"], max_retries=0, timeout=120)
    xh = _xh(f, tpv)
    display = (f"await AsyncOpenAI(base_url='{B}/v1', api_key=$AUD7_VIRTUAL_KEY).{'chat.completions' if endpoint == 'chat' else 'responses'}.create("
               f"model='{MODEL}', stream={stream}, user='{f['end_user']}', extra_headers={{'traceparent': '{tpv}', 'baggage': '{f['baggage']}'}})")
    t0 = time.time()
    try:
        if endpoint == "chat":
            kw = dict(model=MODEL, messages=[{"role": "user", "content": prompt(nonce)}], user=f["end_user"], extra_headers=xh)
            if stream:
                async with c.chat.completions.with_streaming_response.create(stream=True, **kw) as r:
                    h, st, rid = r.headers, r.status_code, None
                    async for ch in await r.parse():
                        rid = rid or ch.id
            else:
                r = await c.chat.completions.with_raw_response.create(**kw)
                h, st, rid = r.headers, r.status_code, r.parse().id
        else:
            kw = dict(model=MODEL, input=prompt(nonce), user=f["end_user"], extra_headers=xh)
            if stream:
                async with c.responses.with_streaming_response.create(stream=True, **kw) as r:
                    h, st, rid = r.headers, r.status_code, None
                    async for ev in await r.parse():
                        if ev.type == "response.created":
                            rid = ev.response.id
            else:
                r = await c.responses.with_raw_response.create(**kw)
                h, st, rid = r.headers, r.status_code, r.parse().id
        return sdk_record(name, endpoint, "openai-sdk-async", stream, f, t, s, nonce, st, rid, h, round(time.time() - t0, 2), display)
    except Exception as e:  # noqa: BLE001
        return sdk_record(name, endpoint, "openai-sdk-async", stream, f, t, s, nonce, getattr(e, "status_code", "ERR"), None, getattr(getattr(e, "response", None), "headers", None), round(time.time() - t0, 2), display, err=f"{type(e).__name__}: {str(e)[:200]}")


def anthropic_sync(stream, name=None, with_tp=True, scenario="happy"):
    from anthropic import Anthropic

    name = name or f"anthropic-sync-messages{'-stream' if stream else ''}"
    f = fresh()
    t, s, tpv = tp() if with_tp else (None, None, None)
    nonce = "n" + secrets.token_hex(6)
    c = Anthropic(base_url=B, api_key=TK["key"], max_retries=0, timeout=120)
    xh = _xh(f, tpv, messages=True)
    display = (f"Anthropic(base_url='{B}', api_key=$AUD7_VIRTUAL_KEY).messages.create(model='{MODEL}', max_tokens=200, stream={stream}, "
               f"extra_headers={json.dumps(xh)})")
    t0 = time.time()
    try:
        kw = dict(model=MODEL, max_tokens=200, messages=[{"role": "user", "content": prompt(nonce)}], extra_headers=xh)
        if stream:
            with c.messages.with_streaming_response.create(stream=True, **kw) as r:
                h, st, rid = r.headers, r.status_code, None
                for ev in r.parse():
                    if ev.type == "message_start":
                        rid = ev.message.id
        else:
            r = c.messages.with_raw_response.create(**kw)
            h, st, rid = r.headers, r.status_code, r.parse().id
        return sdk_record(name, "messages", "anthropic-sdk-sync", stream, f, t, s, nonce, st, rid, h, round(time.time() - t0, 2), display, scenario=scenario)
    except Exception as e:  # noqa: BLE001
        return sdk_record(name, "messages", "anthropic-sdk-sync", stream, f, t, s, nonce, getattr(e, "status_code", "ERR"), None, getattr(getattr(e, "response", None), "headers", None), round(time.time() - t0, 2), display, err=f"{type(e).__name__}: {str(e)[:300]}", scenario=scenario)


async def anthropic_async(stream):
    from anthropic import AsyncAnthropic

    name = f"anthropic-async-messages{'-stream' if stream else ''}"
    f = fresh()
    t, s, tpv = tp()
    nonce = "n" + secrets.token_hex(6)
    c = AsyncAnthropic(base_url=B, api_key=TK["key"], max_retries=0, timeout=120)
    xh = _xh(f, tpv, messages=True)
    display = (f"await AsyncAnthropic(base_url='{B}', api_key=$AUD7_VIRTUAL_KEY).messages.create(model='{MODEL}', max_tokens=200, stream={stream}, "
               f"extra_headers={{'traceparent': '{tpv}', 'baggage': '{f['baggage']}', 'x-litellm-customer-id': '{f['end_user']}'}})")
    t0 = time.time()
    try:
        kw = dict(model=MODEL, max_tokens=200, messages=[{"role": "user", "content": prompt(nonce)}], extra_headers=xh)
        if stream:
            async with c.messages.with_streaming_response.create(stream=True, **kw) as r:
                h, st, rid = r.headers, r.status_code, None
                async for ev in await r.parse():
                    if ev.type == "message_start":
                        rid = ev.message.id
        else:
            r = await c.messages.with_raw_response.create(**kw)
            parsed = r.parse()
            if inspect.isawaitable(parsed):
                parsed = await parsed
            h, st, rid = r.headers, r.status_code, parsed.id
        return sdk_record(name, "messages", "anthropic-sdk-async", stream, f, t, s, nonce, st, rid, h, round(time.time() - t0, 2), display)
    except Exception as e:  # noqa: BLE001
        return sdk_record(name, "messages", "anthropic-sdk-async", stream, f, t, s, nonce, getattr(e, "status_code", "ERR"), None, getattr(getattr(e, "response", None), "headers", None), round(time.time() - t0, 2), display, err=f"{type(e).__name__}: {str(e)[:200]}")


def phase_matrix():
    for ep in ("chat", "messages", "responses"):
        for st in (False, True):
            curl_cell(f"curl-{ep}{'-stream' if st else ''}", ep, st)
    for ep in ("chat", "responses"):
        for st in (False, True):
            openai_sync(ep, st)
            asyncio.run(openai_async(ep, st))
    for st in (False, True):
        anthropic_sync(st)
        asyncio.run(anthropic_async(st))


def phase_bagonly():
    for ep in ("chat", "messages", "responses"):
        curl_cell(f"bagonly-curl-{ep}", ep, ep == "messages", scenario="baggage-without-traceparent", with_tp=False)


def phase_hostile():
    pad = ",".join(f"pad{i:02d}={'p' * 70}" for i in range(60))
    curl_cell("h-5kb", "chat", False, scenario="hostile-5kb-header", baggages=lambda f: [f["baggage"] + "," + pad])
    curl_cell("h-5kb-stream", "messages", True, scenario="hostile-5kb-header", baggages=lambda f: [f["baggage"] + "," + pad])
    curl_cell("h-malformed", "chat", False, scenario="hostile-malformed-members", baggages=lambda f: [
        f"litellm.team.id={f['caller_team']};prop=1,=novalue,noequals,user.id={f['caller_user']},%%%bad=1,"
        f"litellm.api_key.hash=hash-from-caller ,  session.id = {f['session']} ,litellm.metadata.user_api_key_alias=alias-from-caller,,"])
    curl_cell("h-malformed-stream", "responses", True, scenario="hostile-malformed-members", baggages=lambda f: [
        f"litellm.team.id={f['caller_team']};prop=1,=novalue,noequals,user.id={f['caller_user']},%%%bad=1,"
        f"litellm.api_key.hash=hash-from-caller ,  session.id = {f['session']} ,litellm.metadata.user_api_key_alias=alias-from-caller,,"])
    curl_cell("h-twice-same", "chat", False, scenario="hostile-header-twice-same", baggages=lambda f: [f["baggage"], f["baggage"]])
    curl_cell("h-twice-diff", "chat", False, scenario="hostile-header-twice-different", baggages=lambda f: [
        f"litellm.team.id={f['caller_team']},user.id={f['caller_user']}",
        f"litellm.api_key.hash=hash-from-caller,session.id={f['session']},litellm.metadata.user_api_key_alias=alias-from-caller"])
    curl_cell("h-twice-diff-stream", "chat", True, scenario="hostile-header-twice-different", baggages=lambda f: [
        f"litellm.team.id={f['caller_team']},user.id={f['caller_user']}",
        f"litellm.api_key.hash=hash-from-caller,session.id={f['session']},litellm.metadata.user_api_key_alias=alias-from-caller"])
    curl_cell("h-empty", "chat", False, scenario="hostile-empty-header", baggages=[""])
    curl_cell("h-int", "chat", False, scenario="hostile-int-header", baggages=["12345"])
    curl_cell("h-percent", "chat", False, scenario="hostile-percent-encoded", baggages=lambda f: [
        f"litellm.team.id={f['caller_team'].replace('-', '%2D')},user.id={f['caller_user']}%20x,session.id={f['session']},"
        "litellm.metadata.user_api_key_alias=alias%2Dfrom%2Dcaller,litellm.api_key.hash=hash-from-caller"])
    curl_cell("h-oversize-member", "chat", False, scenario="hostile-member-over-4096", baggages=lambda f: [
        f["baggage"].replace(f["caller_user"], f["caller_user"] + "-" + "x" * 4500)])
    curl_cell("h-identity-keys", "chat", False, scenario="hostile-all-identity-keys", baggages=lambda f: [
        f["baggage"] + ",litellm.team.alias=teamalias-from-caller,gen_ai.request.model=model-from-caller,"
        "litellm.provider.model=provider-from-caller,litellm.metadata.user_api_key_user_id=userid-from-caller,litellm.end_user.id=enduser-from-caller"])
    curl_cell("h-identity-keys-stream", "responses", True, scenario="hostile-all-identity-keys", baggages=lambda f: [
        f["baggage"] + ",litellm.team.alias=teamalias-from-caller,gen_ai.request.model=model-from-caller,"
        "litellm.provider.model=provider-from-caller,litellm.metadata.user_api_key_user_id=userid-from-caller,litellm.end_user.id=enduser-from-caller"])
    curl_cell("h-unauth-chat", "chat", False, scenario="hostile-unauthenticated", auth=False)
    curl_cell("h-unauth-messages", "messages", False, scenario="hostile-unauthenticated", auth=False)
    alive = httpx.get(B + "/health/readiness", timeout=10, trust_env=False)
    print(f"[{LEG}] proxy alive after hostile cells: HTTP {alive.status_code}")


def phase_tags():
    def tagged(f):
        f["tenant"] = "acme" + secrets.token_hex(4)
        return [f["baggage"] + f",aud.tenant={f['tenant']},aud.tier=gold"]

    for nm, ep, st in (("tags-curl-chat", "chat", False), ("tags-curl-messages-stream", "messages", True), ("tags-curl-responses", "responses", False)):
        f = fresh()
        bags = tagged(f)
        curl_cell(nm, ep, st, scenario="request_tag_mappings", baggages=bags, f=f, meta={"tenant": f["tenant"]})


def phase_observed():
    f = fresh()
    a = secrets.randbelow(100000)
    curl_cell("obs-mcp-tools-call", "chat", False, scenario="mcp-meta-baggage", path="/mcp", f=f,
              body={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "aud_math-add", "arguments": {"a": a, "b": 1}}},
              extra_headers={"accept": "application/json, text/event-stream", "x-litellm-customer-id": f["end_user"]}, meta={"mcp_a": a})


ROUTE_BAGGAGE = "aud.route=configured-by-route"
SAME_BAGGAGE = "aud.route=identical-to-caller"


def relay_cell(name, path, scenario, stream=False, baggages="default", extra=None, f=None, xpass=None, tp_value=None, quiet=False,
               ts_value="caller", xpass_tp=None):
    """One request through a pass-through relay whose upstream is the header recorder on 16417 (rec/hdr.jsonl).
    xpass: 'same' sends x-pass-baggage equal to the caller baggage, 'diff' sends a distinct explicit value.
    ts_value: 'caller' sends a fresh caller tracestate, a string sends that value, None sends none.
    xpass_tp: 'same' sends x-pass-traceparent equal to the caller's traceparent, 'diff' sends x-pass-traceparent from another
    trace plus x-pass-tracestate."""
    f = f or fresh()
    nonce = "n" + secrets.token_hex(6)
    xh = dict(extra or {})
    if xpass == "same":
        xh["x-pass-baggage"] = f["baggage"]
    elif xpass == "diff":
        xh["x-pass-baggage"] = f"aud.xpass=explicit-{nonce}"
    route_given = tp_value is not None
    tp_value = tp_value or tp()[2]
    ts_value = f"aud7c=caller-ts-{secrets.token_hex(6)}" if ts_value == "caller" else ts_value
    if xpass_tp == "same":
        xh["x-pass-traceparent"] = tp_value
    elif xpass_tp == "diff":
        xh["x-pass-traceparent"] = tp()[2]
        xh["x-pass-tracestate"] = f"aud7x=xpass-{nonce}"
    if path.startswith("/anthropic"):
        kind = "messages"
        body = {"model": "claude-sonnet-4-5", "max_tokens": 20, "messages": [{"role": "user", "content": prompt(nonce)}]}
    else:
        kind = "chat"
        body = {"model": "gpt-5.4-nano", "messages": [{"role": "user", "content": prompt(nonce)}], "user": f["end_user"]}
    if stream:
        body["stream"] = True
    return curl_cell(name, kind, stream, scenario=scenario, baggages=baggages, path=path, f=f, body=body, extra_headers=xh, quiet=quiet,
                     tp_value=tp_value, ts_value=ts_value,
                     meta={"relay_nonce": nonce, "xpass": xpass, "xpass_value": xh.get("x-pass-baggage"), "route_tp": tp_value if route_given else None,
                           "xpass_tp": xh.get("x-pass-traceparent"), "xpass_ts": xh.get("x-pass-tracestate")})


def phase_relay():
    relay_cell("relay-fwd", "/relay/fwd", "forward_headers: true relay")
    relay_cell("relay-fwd-stream", "/relay/fwd", "forward_headers: true relay", stream=True)
    relay_cell("relay-fwd-xpass-same", "/relay/fwd", "forward_headers: true + x-pass-baggage equal to baggage", xpass="same")
    relay_cell("relay-fwd-xpass-diff", "/relay/fwd", "forward_headers: true + x-pass-baggage different value", xpass="diff")
    relay_cell("relay-plain", "/relay/plain", "plain relay (no forward_headers)")
    relay_cell("relay-plain-xpass", "/relay/plain", "plain relay + x-pass-baggage", xpass="same")
    relay_cell("relay-ptc-fwd", "/relay/ptc-fwd", "preserve_trace_context: true + forward_headers: true")
    relay_cell("relay-ptc", "/relay/ptc", "preserve_trace_context: true (no forward_headers)")
    relay_cell("relay-routebag", "/relay/routebag", "route-configured baggage differing from caller's (forward_headers: true)")
    relay_cell("relay-routebag-plain", "/relay/routebag-plain", "route-configured baggage differing from caller's (plain relay)")
    relay_cell("relay-routebag-same", "/relay/routebag-same", "route-configured baggage byte-identical to caller's (forward_headers: true)", baggages=[SAME_BAGGAGE])
    relay_cell("relay-routebag-plain-same", "/relay/routebag-plain", "route-configured baggage byte-identical to caller's (plain relay)", baggages=[ROUTE_BAGGAGE])
    relay_cell("relay-anthropic", "/anthropic/v1/messages", "/anthropic built-in relay")
    relay_cell("relay-anthropic-stream", "/anthropic/v1/messages", "/anthropic built-in relay", stream=True)
    relay_cell("relay-anthropic-xpass", "/anthropic/v1/messages", "/anthropic built-in relay + x-pass-baggage", xpass="same")
    relay_cell("relay-openai", "/openai/v1/chat/completions", "/openai built-in relay (does not copy caller headers)")
    # hostile relay cells
    relay_cell("relay-h-twice-same", "/relay/fwd", "hostile relay: baggage header twice, same value", baggages=lambda f: [f["baggage"], f["baggage"]])
    relay_cell("relay-h-twice-diff", "/relay/fwd", "hostile relay: baggage header twice, different values", baggages=lambda f: [
        f"litellm.team.id={f['caller_team']},user.id={f['caller_user']}",
        f"litellm.api_key.hash=hash-from-caller,session.id={f['session']},litellm.metadata.user_api_key_alias=alias-from-caller"])
    relay_cell("relay-h-anthropic-twice-diff", "/anthropic/v1/messages", "hostile relay: baggage header twice, different values", baggages=lambda f: [
        f"litellm.team.id={f['caller_team']},user.id={f['caller_user']}",
        f"litellm.api_key.hash=hash-from-caller,session.id={f['session']},litellm.metadata.user_api_key_alias=alias-from-caller"])
    relay_cell("relay-h-5kb", "/relay/fwd", "hostile relay: 5 KB baggage", baggages=lambda f: [f["baggage"] + "," + ",".join(f"pad{i:02d}={'p' * 70}" for i in range(60))])
    relay_cell("relay-h-spaces", "/relay/fwd", "hostile relay: baggage with inner spaces", baggages=lambda f: [f["baggage"].replace(",", " , ")])
    relay_cell("relay-h-empty", "/relay/fwd", "hostile relay: empty baggage header", baggages=[""])
    relay_cell("relay-h-utf8", "/relay/fwd", "hostile relay: non-ASCII UTF-8 bytes in baggage", baggages=lambda f: [f["baggage"] + ",aud.note=café-from-caller-✓"])
    relay_cell("relay-h-anthropic-utf8", "/anthropic/v1/messages", "hostile relay: non-ASCII UTF-8 bytes in baggage", baggages=lambda f: [f["baggage"] + ",aud.note=café-from-caller-✓"])
    relay_cell("relay-h-xpass-case", "/relay/fwd", "hostile relay: X-Pass-Baggage in mixed case", extra={"X-Pass-Baggage": "aud.xpass=mixed-case"})
    # explicit x-pass-traceparent (an explicit upstream choice, like x-pass-baggage)
    relay_cell("relay-fwd-xpass-tp-same", "/relay/fwd", "forward_headers: true + x-pass-traceparent equal to the caller's traceparent", xpass_tp="same")
    relay_cell("relay-fwd-xpass-tp-diff", "/relay/fwd", "forward_headers: true + x-pass-traceparent from another trace + x-pass-tracestate", xpass_tp="diff")
    relay_cell("relay-plain-xpass-tp-same", "/relay/plain", "plain relay + x-pass-traceparent equal to the caller's traceparent", xpass_tp="same")
    # route-configured traceparent / tracestate: no caller baggage, so only the trace context differs between cells; the caller
    # sends its own tracestate unless the cell says it sends the route's
    relay_cell("relay-routetp-same", "/relay/routetp-same", "route-configured traceparent equal to the caller's (forward_headers: true)",
               baggages=[], tp_value=route_tp(LEG, "/relay/routetp-same"))
    relay_cell("relay-routetp-same-plain", "/relay/routetp-same-plain", "route-configured traceparent equal to the caller's (plain relay)",
               baggages=[], tp_value=route_tp(LEG, "/relay/routetp-same-plain"))
    relay_cell("relay-routetp-diff-plain", "/relay/routetp-diff-plain", "route-configured traceparent, caller sends a different one (plain relay)",
               baggages=[])
    for p, nm in (("/relay/routetpts-same", "forward_headers: true"), ("/relay/routetpts-same-plain", "plain relay")):
        relay_cell("relay" + p[len("/relay"):].replace("/", "-"), p, f"route-configured traceparent and tracestate both equal to the caller's ({nm})",
                   baggages=[], tp_value=route_tp(LEG, p), ts_value=route_ts(LEG, p))
    for p, nm in (("/relay/routets-only", "forward_headers: true"), ("/relay/routets-only-plain", "plain relay")):
        relay_cell("relay" + p[len("/relay"):].replace("/", "-"), p, f"route configures only tracestate; caller sends its own traceparent and tracestate ({nm})",
                   baggages=[])


def mcp_cell(name, server, scenario, baggages="default"):
    f = fresh()
    a = secrets.randbelow(10 ** 9)
    return curl_cell(name, "chat", False, scenario=scenario, path="/mcp", f=f, baggages=baggages,
                     body={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": f"{server}-add", "arguments": {"a": a, "b": 1}}},
                     extra_headers={"accept": "application/json, text/event-stream", "x-litellm-customer-id": f["end_user"]}, meta={"mcp_a": a, "mcp_server": server})


def phase_mcpx():
    mcp_cell("mcp-static", "aud_math_static", "MCP server static_headers baggage (operator-configured), caller sends its own")
    mcp_cell("mcp-static-same", "aud_math_static_same", "MCP server static_headers baggage byte-identical to the caller's", baggages=[MCP_SAME])
    mcp_cell("mcp-extra", "aud_math_extra", "MCP server extra_headers: [baggage] (operator forwards the caller's baggage)")


def a2a_cell(name, kind, scenario, baggages="default"):
    aid = (TK.get("agents") or {}).get(kind)
    if not aid:
        save(dict(name=name, endpoint="/a2a/<not registered>", client="curl", stream=False, scenario=scenario, cmd="(agent registration failed)",
                  status=None, rid=None, err="agent not registered"))
        print(f"[{LEG}] {name}: SKIPPED, agent {kind} not registered")
        return None
    nonce = "n" + secrets.token_hex(6)
    body = {"jsonrpc": "2.0", "id": nonce, "method": "message/send",
            "params": {"message": {"kind": "message", "role": "user", "messageId": nonce + "-in", "parts": [{"kind": "text", "text": prompt(nonce)}]}}}
    return curl_cell(name, "chat", False, scenario=scenario, path=f"/a2a/{aid}", baggages=baggages, body=body,
                     ts_value=f"aud7c=caller-ts-{secrets.token_hex(6)}", meta={"relay_nonce": nonce, "a2a_kind": kind})


def phase_a2a():
    a2a_cell("a2a-plain", "plain", "A2A agent with no configured headers")
    a2a_cell("a2a-static", "static", "A2A agent static_headers baggage (operator-configured), caller sends its own")
    a2a_cell("a2a-static-same", "static-same", "A2A agent static_headers baggage byte-identical to the caller's", baggages=[A2A_SAME])
    a2a_cell("a2a-extra", "extra", "A2A agent extra_headers: [baggage] (operator forwards the caller's baggage)")


BURST_N = 140


def phase_burst():
    """140 concurrent relay requests: 30 on /relay/routebag-same and 30 on /relay/routebag-plain, each sending a caller baggage
    byte-identical to the route's configured one; 15 each on /relay/burst-routetp-same, /relay/burst-routetp-same-plain,
    /relay/burst-routetpts-same and /relay/burst-routetpts-same-plain (copies of the routetp / routetpts routes with their own
    configured values), each sending the route's configured traceparent (and tracestate);
    interleaved with 20 on /relay/fwd that each send their own caller baggage, traceparent and tracestate."""
    jobs = [(f"burst-routebag-same-{i:02d}", "/relay/routebag-same", [SAME_BAGGAGE], None, "caller") for i in range(30)]
    jobs += [(f"burst-routebag-plain-same-{i:02d}", "/relay/routebag-plain", [ROUTE_BAGGAGE], None, "caller") for i in range(30)]
    for p in ("/relay/burst-routetp-same", "/relay/burst-routetp-same-plain"):
        jobs += [(f"{p[len('/relay/'):]}-{i:02d}", p, [], route_tp(LEG, p), "caller") for i in range(15)]
    for p in ("/relay/burst-routetpts-same", "/relay/burst-routetpts-same-plain"):
        jobs += [(f"{p[len('/relay/'):]}-{i:02d}", p, [], route_tp(LEG, p), route_ts(LEG, p)) for i in range(15)]
    jobs += [(f"burst-fwd-{i:02d}", "/relay/fwd", "default", None, "caller") for i in range(20)]
    assert len(jobs) == BURST_N
    order = sorted(jobs, key=lambda j: hashlib.sha256(j[0].encode()).hexdigest())
    start = threading.Barrier(len(order))

    def one(job):
        start.wait()
        return relay_cell(job[0], job[1], f"burst: {BURST_N} concurrent relay requests", baggages=job[2], tp_value=job[3], ts_value=job[4], quiet=True)

    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=len(order)) as ex:
        out = list(ex.map(one, order))
    codes = collections.Counter(str(r["status"]) for r in out)
    lat = sorted(r["elapsed"] for r in out)
    print(f"[{LEG}] burst: {len(out)} concurrent relay requests statuses={dict(codes)} wall={time.time() - t0:.1f}s latency p50={lat[len(lat) // 2]} max={lat[-1]}", flush=True)


def phase_session():
    """missing_session_id policy cells (RIG_POLICY): a session ID only in caller baggage, plus controls."""
    pol = os.environ.get("RIG_POLICY", "none")
    sc = f"missing_session_id: {pol}"
    for ep, st in (("chat", False), ("chat", True), ("messages", False), ("messages", True), ("responses", False), ("responses", True)):
        curl_cell(f"sess-bag-{ep}{'-stream' if st else ''}", ep, st, scenario=f"{sc}; session only in baggage, no traceparent", with_tp=False)
    curl_cell("sess-bag-chat-tp", "chat", False, scenario=f"{sc}; session only in baggage, with caller traceparent")
    openai_sync("chat", False, name="sess-bag-openai-sync-chat", with_tp=False, scenario=f"{sc}; session only in baggage, no traceparent")
    anthropic_sync(False, name="sess-bag-anthropic-sync-messages", with_tp=False, scenario=f"{sc}; session only in baggage, no traceparent")
    curl_cell("sess-none-chat", "chat", False, scenario=f"{sc}; no session anywhere, no baggage", baggages=[], with_tp=False)
    hs = f"hdr-sess-{uuid.uuid4()}"
    curl_cell("sess-header-chat", "chat", False, scenario=f"{sc}; x-litellm-session-id header + baggage session", with_tp=False,
              extra_headers={"x-litellm-session-id": hs}, meta={"hdr_session": hs})
    f = fresh()
    ms = f"meta-sess-{uuid.uuid4()}"
    nonce = "n" + secrets.token_hex(6)
    body = body_for("chat", nonce, False, f["end_user"])
    body["metadata"] = {"session_id": ms}
    curl_cell("sess-metadata-chat", "chat", False, scenario=f"{sc}; metadata.session_id + baggage session", with_tp=False, body=body, f=f,
              meta={"meta_session": ms, "nonce": nonce})


def phase_spendapi():
    """Reads /spend/logs?request_id=<spend row request_id> for every cell of this leg, after the spend writer flushes."""
    cells = [json.loads(line) for line in open(f"{R}/results/{LEG}.jsonl")]
    db = "aud7_" + "".join(ch if ch.isalnum() else "_" for ch in LEG)
    want = {c["call_id"] for c in cells if c.get("call_id") and c.get("phase") != "spendapi"}
    rows = {}
    for i in range(12):
        time.sleep(5)
        p = subprocess.run(["docker", "exec", "lit11969-audit7-pg", "psql", "-U", "aud7", "-d", db, "-At", "-F", "\t", "-c",
                            'select litellm_call_id, request_id from "LiteLLM_SpendLogs"'], capture_output=True, text=True, timeout=60)
        rows = dict(line.split("\t", 1) for line in p.stdout.splitlines() if "\t" in line)
        if want <= set(rows):
            break
    print(f"[{LEG}] spend rows {len(rows)}, cells with a call id {len(want)}, covered {len(want & set(rows))} after {5 * (i + 1)} s")
    h = {"Authorization": f"Bearer {MASTER}"}
    with httpx.Client(base_url=B, timeout=60, trust_env=False) as c, open(f"{R}/results/{LEG}-spendapi.jsonl", "w") as out:
        for cell in cells:
            rid = rows.get(cell.get("call_id") or "")
            if not rid:
                out.write(json.dumps({"name": cell["name"], "call_id": cell.get("call_id"), "request_id": None}) + "\n")
                continue
            r = c.get("/spend/logs", params={"request_id": rid}, headers=h)
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else None
            got = body if isinstance(body, list) else []
            out.write(json.dumps({"name": cell["name"], "call_id": cell.get("call_id"), "request_id": rid, "api_status": r.status_code,
                                  "api_rows": len(got), "session_id": [g.get("session_id") for g in got],
                                  "end_user": [g.get("end_user") for g in got], "team_id": [g.get("team_id") for g in got]}) + "\n")
    print(f"[{LEG}] /spend/logs read for {len(cells)} cells")


KINDS = [("chat", False), ("chat", True), ("responses", False), ("messages", False), ("responses", True), ("messages", True)]


def burst(tag, n, mid=None, mid_at=1.0):
    t0 = time.time()
    fired = False
    with cf.ThreadPoolExecutor(max_workers=n) as ex:
        futs = []
        for i in range(n):
            ep, st = KINDS[i % len(KINDS)]
            futs.append(ex.submit(curl_cell, f"{tag}-{i:02d}-{ep}{'-stream' if st else ''}", ep, st, tag, "default", True, True, None, None, None, True))
            time.sleep(0.08)
            if mid and not fired and time.time() - t0 >= mid_at:
                fired = True
                print(f"[{LEG}] {tag}: t+{time.time() - t0:.1f}s mid-burst action after {i + 1}/{n} sent", flush=True)
                mid()
        if mid and not fired:
            mid()
        out = [x.result() for x in futs]
    codes = {}
    for r in out:
        codes[str(r["status"])] = codes.get(str(r["status"]), 0) + 1
    lat = sorted(r["elapsed"] for r in out)
    print(f"[{LEG}] {tag}: {n} requests statuses={codes} wall={time.time() - t0:.1f}s latency min={lat[0]} p50={lat[len(lat) // 2]} max={lat[-1]} with_traceresponse={sum(1 for r in out if r['tr'])}", flush=True)
    return out


def docker(*args):
    p = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=60)
    print(f"[{LEG}] {time.strftime('%H:%M:%S')} docker {' '.join(args)} -> rc={p.returncode} {p.stdout.strip()[:80]} {p.stderr.strip()[:120]}", flush=True)


def jaeger_health():
    try:
        r = httpx.post("http://127.0.0.1:16411/v1/traces", content=b"", headers={"content-type": "application/x-protobuf"}, timeout=3, trust_env=False)
        return f"OTLP {r.status_code}"
    except Exception as e:  # noqa: BLE001
        return f"OTLP down ({type(e).__name__})"


def phase_chaos():
    print(f"[{LEG}] chaos: waiting 10 s so earlier spans export first", flush=True)
    time.sleep(10)
    burst("chaos-warmup", 12)
    print(f"[{LEG}] waiting 8 s so the warmup spans export before the outage", flush=True)
    time.sleep(8)
    print(f"[{LEG}] === Jaeger stopped mid burst (36 concurrent, all three endpoints, mixed streaming)", flush=True)
    burst("chaos-outage", 36, mid=lambda: docker("stop", "-t", "2", "lit11969-audit7-jaeger"))
    print(f"[{LEG}] Jaeger while down: {jaeger_health()}", flush=True)
    down = [curl_cell(f"chaos-during-outage-{i}", ep, st, "chaos-during-outage", quiet=True) for i, (ep, st) in enumerate(KINDS)]
    print(f"[{LEG}] during outage: statuses={[r['status'] for r in down]} traceresponse={[bool(r['tr']) for r in down]} latency={[r['elapsed'] for r in down]}", flush=True)
    time.sleep(4)
    docker("start", "lit11969-audit7-jaeger")
    for _ in range(30):
        if jaeger_health().startswith("OTLP 2") or jaeger_health().startswith("OTLP 4"):
            break
        time.sleep(1)
    print(f"[{LEG}] Jaeger after restart: {jaeger_health()}", flush=True)
    burst("chaos-recovered", 12)
    alive = httpx.get(B + "/health/readiness", timeout=10, trust_env=False)
    print(f"[{LEG}] proxy alive after chaos: HTTP {alive.status_code}", flush=True)


TK = team_and_key()
{"setup": lambda: None, "smoke": lambda: (curl_cell("smoke-curl-chat", "chat", False, scenario="smoke"), anthropic_sync(True)), "matrix": phase_matrix, "bagonly": phase_bagonly, "hostile": phase_hostile, "tags": phase_tags,
 "observed": phase_observed, "relay": phase_relay, "mcpx": phase_mcpx, "a2a": phase_a2a, "burst": phase_burst, "session": phase_session,
 "spendapi": phase_spendapi, "chaos": phase_chaos}[PHASE]()
