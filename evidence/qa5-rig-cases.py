"""Drive the QA cases against one proxy with the clients a developer would use, then read every admin surface.

Usage: cases.py <name> <port> <group>
Every surface read here is one an admin reads: /metrics, /spend/logs, /key/info, Jaeger, Langfuse, the admin's own
callback file, and the S3 bucket the S3 loggers write to.
"""

import asyncio
import base64
import json
import os
import re
import subprocess
import sys
import time
import uuid

import anthropic
import httpx
import openai

RIG = "/Users/yucheng/rigs/lit11195/stamp/qa5/rig"
S = "/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa5r"
SEC = f"{S}/sec"
RUN = f"{S}/run"
MK = open(os.path.join(SEC, "mk")).read().strip()
LF = dict(line.strip().split("=", 1) for line in open(os.path.join(SEC, "lf.env")) if "=" in line)
JAEGER = "http://127.0.0.1:25404"
LANGFUSE = "http://127.0.0.1:25405"
REDACTED = "redacted-by-litellm"

name, port, group = sys.argv[1], sys.argv[2], sys.argv[3]
BASE = f"http://127.0.0.1:{port}"
ADMIN = {"Authorization": f"Bearer {MK}"}


def marker():
    return "pm" + uuid.uuid4().hex[:16]


def mint_key(alias):
    body = {"key_alias": alias}
    if alias.endswith("optout"):
        body["metadata"] = {"allow_client_message_redaction_opt_out": True}
    r = httpx.post(f"{BASE}/key/generate", headers=ADMIN, json=body, timeout=180)
    r.raise_for_status()
    return r.json()["key"]


def chat_prompt(mark):
    return [{"role": "user", "content": f"Write one short sentence about a lighthouse at night. ref {mark}"}]


NOLOG = {"no-log": True}


def c_chat(key, mark, extra=None, headers=None, model="gpt-mini", prompt=None):
    client = openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=120)
    raw = client.chat.completions.with_raw_response.create(
        model=model, messages=prompt or chat_prompt(mark), extra_body=extra, extra_headers=headers
    )
    resp = raw.parse()
    return raw.status_code, raw.headers.get("x-litellm-call-id"), resp.choices[0].message.content


def c_chat_tools_meta(key, mark, extra=None):
    """A chat request with a tool definition and caller metadata, each carrying its own marker."""
    tool = f"qa_tool_{mark[2:10]}"
    caller = f"caller-{mark[10:]}"
    client = openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=120)
    raw = client.chat.completions.with_raw_response.create(
        model="gpt-mini", messages=chat_prompt(mark),
        tools=[{"type": "function", "function": {"name": tool, "description": "Look up a lighthouse by name.",
                                                 "parameters": {"type": "object", "properties": {"name": {"type": "string"}}}}}],
        extra_body={**(extra or {}), "metadata": {"qa_caller": caller}},
    )
    resp = raw.parse()
    return raw.status_code, raw.headers.get("x-litellm-call-id"), resp.choices[0].message.content or "", {
        "needles": [tool, caller]}


def c_responses_prev(key, mark, extra=None, model="haiku"):
    """Two /v1/responses turns on a model LiteLLM serves through chat completions: the second continues the first
    with previous_response_id. The same extra body goes on both turns."""
    client = openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=120)
    raw1 = client.responses.with_raw_response.create(
        model=model, input=f"Remember the code word {mark}. Reply with one short sentence.", extra_body=extra)
    first = raw1.parse()
    time.sleep(12)
    try:
        raw2 = client.responses.with_raw_response.create(
            model=model, input="What was the code word? Reply with just the word.", previous_response_id=first.id,
            extra_body=extra)
        second = raw2.parse()
        turn2 = {"status": raw2.status_code, "answer": second.output_text[:80], "call_id": raw2.headers.get("x-litellm-call-id")}
    except openai.APIStatusError as e:
        turn2 = {"status": e.status_code, "error": str(e.message)[:160], "call_id": e.response.headers.get("x-litellm-call-id")}
    return raw1.status_code, raw1.headers.get("x-litellm-call-id"), first.output_text, {"turn2": turn2}


async def c_chat_stream_async(key, mark, extra=None, headers=None):
    client = openai.AsyncOpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=120)
    async with client.chat.completions.with_streaming_response.create(
        model="gpt-mini", messages=chat_prompt(mark), stream=True, extra_body=extra, extra_headers=headers
    ) as resp:
        text = ""
        async for chunk in await resp.parse():
            if chunk.choices and chunk.choices[0].delta.content:
                text += chunk.choices[0].delta.content
        return resp.status_code, resp.headers.get("x-litellm-call-id"), text


def c_messages_stream(key, mark, extra=None):
    client = anthropic.Anthropic(base_url=BASE, api_key=key, max_retries=0, timeout=120)
    with client.messages.with_streaming_response.create(
        model="haiku", max_tokens=200, stream=True,
        messages=[{"role": "user", "content": f"Write one short sentence about a lighthouse at night. ref {mark}"}],
        extra_body=extra,
    ) as resp:
        text = ""
        for event in resp.parse():
            if event.type == "content_block_delta" and getattr(event.delta, "text", None):
                text += event.delta.text
        return resp.status_code, resp.headers.get("x-litellm-call-id"), text


def c_responses(key, mark, extra=None):
    client = openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=120)
    raw = client.responses.with_raw_response.create(
        model="gpt-mini", input=f"Write one short sentence about a lighthouse at night. ref {mark}", extra_body=extra
    )
    return raw.status_code, raw.headers.get("x-litellm-call-id"), raw.parse().output_text


def c_embeddings(key, mark, extra=None):
    client = openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=120)
    raw = client.embeddings.with_raw_response.create(
        model="embed-small", input=f"a lighthouse at night ref {mark}", extra_body=extra
    )
    return raw.status_code, raw.headers.get("x-litellm-call-id"), ""


def c_chat_fail(key, mark, extra=None, model="gpt-badkey"):
    try:
        c_chat(key, mark, extra=extra, model=model)
    except openai.APIStatusError as e:
        return e.status_code, e.response.headers.get("x-litellm-call-id"), ""
    return 200, None, ""


def c_gemini(key, mark, extra=None, model="gem-flash", ask=""):
    """Gemini-format generateContent through the proxy, with a system instruction that carries the marker too."""
    body = {"contents": [{"role": "user", "parts": [{"text": f"{ask}Write one short sentence about a lighthouse at night. ref {mark}"}]}],
            "systemInstruction": {"parts": [{"text": f"Answer plainly. sys {mark}"}]}, **(extra or {})}
    r = httpx.post(f"{BASE}/v1beta/models/{model}:generateContent", json=body,
                   headers={"Authorization": f"Bearer {key}"}, timeout=120)
    text = ""
    if r.status_code == 200:
        parts = ((r.json().get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts)
    return r.status_code, r.headers.get("x-litellm-call-id"), text


ROUTER_PROMPT = "LITELLM ESCALATE please deploy to k8s now. Answer in one short sentence. ref {mark}"
ROUTER_NEEDLES = ("deploy to k8s", "LITELLM ESCALATE")
LONG = "Summarize every open incident and who owns it. " * 40


def c_router(key, mark, extra=None, headers=None):
    client = openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=120)
    raw = client.chat.completions.with_raw_response.create(
        model="smart-router", messages=[{"role": "user", "content": ROUTER_PROMPT.format(mark=mark)}],
        extra_body=extra, extra_headers=headers,
    )
    resp = raw.parse()
    return raw.status_code, raw.headers.get("x-litellm-call-id"), resp.choices[0].message.content


def c_chat_fail_long(key, mark, extra=None, model="gpt-badkey", ask=""):
    client = openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=180)
    try:
        client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": f"{ask}{LONG} ref {mark}"}], extra_body=extra
        )
    except openai.APIStatusError as e:
        return e.status_code, e.response.headers.get("x-litellm-call-id"), ""
    return 200, None, ""


def c_messages_fail_long(key, mark, extra=None, model="haiku-badkey-1"):
    client = anthropic.Anthropic(base_url=BASE, api_key=key, max_retries=0, timeout=180)
    try:
        client.messages.create(model=model, max_tokens=100,
                               messages=[{"role": "user", "content": f"{LONG} ref {mark}"}], extra_body=extra)
    except anthropic.APIStatusError as e:
        return e.status_code, e.response.headers.get("x-litellm-call-id"), ""
    return 200, None, ""


def c_responses_fail_long(key, mark, extra=None, model="gpt-badkey-3"):
    client = openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=180)
    try:
        client.responses.create(model=model, input=f"{LONG} ref {mark}", extra_body=extra)
    except openai.APIStatusError as e:
        return e.status_code, e.response.headers.get("x-litellm-call-id"), ""
    return 200, None, ""


SLOW_ASK = "First write a 1500-word essay about lighthouses, then go through the list below.\n"
GEM_SLOW_ASK = "Write a 1500-word essay about the history of lighthouses, then: "
GUARD = "Tell me about the zephyrquartz crystal in one short sentence. ref {mark}"

CASES = {
    "R": [
        ("chat-nolog", "chat, no-log", lambda k, m: c_chat(k, m, NOLOG)),
        ("chat-stream-nolog", "chat stream (async client), no-log", lambda k, m: asyncio.run(c_chat_stream_async(k, m, NOLOG))),
        ("chat-nolog-disable-lf", "chat, no-log + x-litellm-disable-callbacks: langfuse",
         lambda k, m: c_chat(k, m, NOLOG, {"x-litellm-disable-callbacks": "langfuse"})),
        ("chat-plain", "chat, plain", lambda k, m: c_chat(k, m)),
        ("chat-plain-disable-lf", "chat, plain + x-litellm-disable-callbacks: langfuse",
         lambda k, m: c_chat(k, m, None, {"x-litellm-disable-callbacks": "langfuse"})),
        ("chat-redact-header", "chat, x-litellm-enable-message-redaction: true",
         lambda k, m: c_chat(k, m, None, {"x-litellm-enable-message-redaction": "true"})),
        ("chat-nolog-false", "chat, \"no-log\": false", lambda k, m: c_chat(k, m, {"no-log": False})),
        ("chat-nolog-optout", "chat, no-log + litellm-disable-message-redaction: true, key allowed to opt out",
         lambda k, m: c_chat(k, m, NOLOG, {"litellm-disable-message-redaction": "true"})),
        ("chat-header-optout", "chat, redaction header + litellm-disable-message-redaction: true, key allowed to opt out",
         lambda k, m: c_chat(k, m, None, {"x-litellm-enable-message-redaction": "true",
                                          "litellm-disable-message-redaction": "true"})),
        ("chat-nolog-provider401", "chat, no-log, provider rejects (401)", lambda k, m: c_chat_fail(k, m, NOLOG)),
        ("messages-stream-nolog", "/v1/messages stream (Anthropic SDK), no-log", lambda k, m: c_messages_stream(k, m, NOLOG)),
        ("responses-nolog", "/v1/responses, no-log", lambda k, m: c_responses(k, m, NOLOG)),
        ("embeddings-nolog", "/v1/embeddings, no-log", lambda k, m: c_embeddings(k, m, NOLOG)),
        ("chat-nolog-tools-meta", "chat, no-log, with a tool definition and caller metadata",
         lambda k, m: c_chat_tools_meta(k, m, NOLOG)),
        ("chat-plain-tools-meta", "chat, plain, with a tool definition and caller metadata",
         lambda k, m: c_chat_tools_meta(k, m)),
        ("resp-prev-nolog", "/v1/responses on haiku, no-log turn, then previous_response_id (no-log)",
         lambda k, m: c_responses_prev(k, m, NOLOG)),
        ("resp-prev-plain", "/v1/responses on haiku, plain turn, then previous_response_id",
         lambda k, m: c_responses_prev(k, m)),
    ],
    "N": [
        ("router-nolog", "complexity router, no-log, prompt hits a keyword rule",
         lambda k, m: c_router(k, m, NOLOG)),
        ("router-redact-header", "complexity router, x-litellm-enable-message-redaction: true",
         lambda k, m: c_router(k, m, None, {"x-litellm-enable-message-redaction": "true"})),
        ("router-plain", "complexity router, plain", lambda k, m: c_router(k, m)),
        ("chat-nolog-401-long", "chat, no-log, ~460-token prompt, provider rejects (401)",
         lambda k, m: c_chat_fail_long(k, m, NOLOG, model="gpt-badkey-1")),
        ("chat-plain-401-long", "chat, plain, ~460-token prompt, provider rejects (401)",
         lambda k, m: c_chat_fail_long(k, m, model="gpt-badkey-2")),
        ("messages-nolog-401-long", "/v1/messages, no-log, ~460-token prompt, Anthropic rejects (401)",
         lambda k, m: c_messages_fail_long(k, m, NOLOG)),
        ("messages-plain-401-long", "/v1/messages, plain, ~460-token prompt, Anthropic rejects (401)",
         lambda k, m: c_messages_fail_long(k, m, model="haiku-badkey-2")),
        ("responses-nolog-401-long", "/v1/responses, no-log, ~460-token prompt, provider rejects (401)",
         lambda k, m: c_responses_fail_long(k, m, NOLOG)),
        ("responses-plain-401-long", "/v1/responses, plain, ~460-token prompt, provider rejects (401)",
         lambda k, m: c_responses_fail_long(k, m, model="gpt-badkey-4")),
        ("chat-nolog-timeout-long", "chat, no-log, ~480-token prompt, provider read timeout (2 s deployment timeout)",
         lambda k, m: c_chat_fail_long(k, m, NOLOG, model="gpt-slow-1", ask=SLOW_ASK)),
        ("chat-plain-timeout-long", "chat, plain, ~480-token prompt, provider read timeout (2 s deployment timeout)",
         lambda k, m: c_chat_fail_long(k, m, None, model="gpt-slow-2", ask=SLOW_ASK)),
    ],
    "E": [
        ("chat-nolog", "chat, no-log (raw request logging on, Rust spend-log writer)", lambda k, m: c_chat(k, m, NOLOG)),
        ("chat-plain", "chat, plain", lambda k, m: c_chat(k, m)),
        ("chat-nolog-provider401", "chat, no-log, provider rejects (401)", lambda k, m: c_chat_fail(k, m, NOLOG)),
        ("gemini-nolog", "Gemini-format generateContent, no-log", lambda k, m: c_gemini(k, m, NOLOG)),
        ("gemini-plain", "Gemini-format generateContent, plain", lambda k, m: c_gemini(k, m)),
        ("gemini-nolog-provider401", "Gemini-format generateContent, no-log, Google rejects the key",
         lambda k, m: c_gemini(k, m, NOLOG, model="gem-badkey")),
        ("gemini-plain-provider401", "Gemini-format generateContent, plain, Google rejects the key",
         lambda k, m: c_gemini(k, m, model="gem-badkey-2")),
        ("gemini-nolog-timeout", "Gemini-format generateContent, no-log, read timeout (1 s deployment timeout)",
         lambda k, m: c_gemini(k, m, NOLOG, model="gem-slow-1", ask=GEM_SLOW_ASK)),
        ("gemini-plain-timeout", "Gemini-format generateContent, plain, read timeout (1 s deployment timeout)",
         lambda k, m: c_gemini(k, m, model="gem-slow-2", ask=GEM_SLOW_ASK)),
    ],
    "U": [
        ("chat-nolog", "chat, no-log", lambda k, m: c_chat(k, m, NOLOG)),
        ("chat-stream-nolog", "chat stream (async client), no-log", lambda k, m: asyncio.run(c_chat_stream_async(k, m, NOLOG))),
        ("chat-plain", "chat, plain", lambda k, m: c_chat(k, m)),
        ("chat-nolog-provider401", "chat, no-log, provider rejects (401)", lambda k, m: c_chat_fail(k, m, NOLOG)),
        ("chat-nolog-tools-meta", "chat, no-log, with a tool definition and caller metadata",
         lambda k, m: c_chat_tools_meta(k, m, NOLOG)),
    ],
    "L": [
        ("chat-nolog", "chat, no-log", lambda k, m: c_chat(k, m, NOLOG)),
        ("chat-stream-nolog", "chat stream (async client), no-log", lambda k, m: asyncio.run(c_chat_stream_async(k, m, NOLOG))),
        ("chat-plain", "chat, plain", lambda k, m: c_chat(k, m)),
        ("chat-nolog-provider401", "chat, no-log, provider rejects (401)", lambda k, m: c_chat_fail(k, m, NOLOG)),
    ],
    "G": [
        ("chat-nolog", "chat, no-log", lambda k, m: c_chat(k, m, NOLOG)),
        ("chat-plain", "chat, plain", lambda k, m: c_chat(k, m)),
    ],
    "C": [
        ("chat-nolog", "chat, no-log (spend events go to the collector sidecar)", lambda k, m: c_chat(k, m, NOLOG)),
        ("chat-plain", "chat, plain", lambda k, m: c_chat(k, m)),
        ("chat-nolog-guard", "chat, no-log, the content filter masks a word in the prompt",
         lambda k, m: c_chat(k, m, NOLOG, prompt=[{"role": "user", "content": GUARD.format(mark=m)}])),
        ("chat-plain-guard", "chat, plain, the content filter masks a word in the prompt",
         lambda k, m: c_chat(k, m, prompt=[{"role": "user", "content": GUARD.format(mark=m)}])),
        ("chat-nolog-tools-meta", "chat, no-log, with a tool definition and caller metadata",
         lambda k, m: c_chat_tools_meta(k, m, NOLOG)),
        ("chat-plain-tools-meta", "chat, plain, with a tool definition and caller metadata",
         lambda k, m: c_chat_tools_meta(k, m)),
    ],
}


def prometheus():
    text = httpx.get(f"{BASE}/metrics/", headers=ADMIN, timeout=60, follow_redirects=True).text
    out = {}
    for line in text.splitlines():
        m = re.match(r'^(litellm_[a-z_]+_total)\{(.*)\}\s+([0-9.eE+-]+)$', line)
        if not m:
            continue
        alias = re.search(r'api_key_alias="([^"]*)"', m.group(2))
        if alias:
            key = (alias.group(1), m.group(1))
            out[key] = out.get(key, 0.0) + float(m.group(3))
    return out


def jaeger_spans(service):
    r = httpx.get(f"{JAEGER}/api/traces", params={"service": service, "limit": 2000, "lookback": "2h"}, timeout=60)
    return r.json().get("data") or []


def trace_for_call(traces, call_id):
    for t in traces:
        for s in t["spans"]:
            if any(str(tag.get("value")) == call_id for tag in s.get("tags", [])):
                return t
    return None


def langfuse_observations():
    auth = base64.b64encode(f"{LF['LF_PK']}:{LF['LF_SK']}".encode()).decode()
    obs = []
    page = 1
    while True:
        r = httpx.get(f"{LANGFUSE}/api/public/observations", params={"limit": 100, "page": page},
                      headers={"Authorization": f"Basic {auth}"}, timeout=60)
        data = r.json()
        obs.extend(data.get("data") or [])
        if page >= (data.get("meta") or {}).get("totalPages", 1):
            return obs
        page += 1


def s3_objects(prefix):
    listing = subprocess.run(
        ["/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa3r/clientvenv/bin/python", "-I", "-c",
         "import boto3, json, sys\n"
         "s3 = boto3.client('s3', endpoint_url='http://127.0.0.1:25206', aws_access_key_id='qa4x58679',"
         " aws_secret_access_key=open(sys.argv[1]).read().strip(), region_name='us-east-1')\n"
         "out = {}\n"
         "for page in s3.get_paginator('list_objects_v2').paginate(Bucket='qa4x58679-logs', Prefix=sys.argv[2]):\n"
         "    for o in page.get('Contents', []):\n"
         "        out[o['Key']] = s3.get_object(Bucket='qa4x58679-logs', Key=o['Key'])['Body'].read().decode('utf-8', 'replace')\n"
         "print(json.dumps(out))",
         os.path.join(SEC, "s3pw"), prefix],
        capture_output=True, text=True, timeout=300)
    print(f"{name}: S3 listing under {prefix}/ stderr={listing.stderr[-300:]!r}", flush=True)
    return json.loads(listing.stdout or "{}")


def contains(blob, needle):
    return bool(needle) and needle in blob


def main():
    results = []
    only = set(filter(None, os.environ.get("QA_ONLY", "").split(",")))
    for case_id, label, fn in CASES[group]:
        if only and case_id not in only:
            continue
        alias = f"{group}{os.environ.get('QA_TAG', '')}-{case_id}"
        key = mint_key(alias)
        mark = marker()
        t0 = time.time()
        extra = {}
        try:
            out = fn(key, mark)
            status, call_id, answer = out[:3]
            extra = out[3] if len(out) > 3 else {}
            err = None
        except Exception as e:
            status, call_id, answer, err = None, None, "", f"{type(e).__name__}: {str(e)[:200]}"
        results.append({"case": case_id, "label": label, "alias": alias, "key": key, "mark": mark, "status": status,
                        "call_id": call_id, "answer": answer or "", "err": err, "secs": round(time.time() - t0, 2),
                        "extra": extra})
        print(f"{name} {case_id}: status={status} call_id={call_id} answer={(answer or '')[:60]!r} err={err} extra={extra}",
              flush=True)
    time.sleep(35)
    prom = prometheus()
    traces = jaeger_spans(f"qa5-{name}")
    obs = langfuse_observations()
    cb_dirs = [os.path.join(RUN, name, d) for d in ("cb", "cb-collector") if os.path.isdir(os.path.join(RUN, name, d))]
    events = [json.loads(line) for d in cb_dirs if os.path.exists(os.path.join(d, "events.jsonl"))
              for line in open(os.path.join(d, "events.jsonl"))]
    s3 = s3_objects(name) if group in ("E", "L") else {}
    for r in results:
        runs = sorted(re.findall(r"[A-Za-z0-9 ]{12,}", r["answer"] or ""), key=len, reverse=True)
        cid, mark, ans = r["call_id"], r["mark"], (runs[0].strip()[:30] if runs else "")
        needles = list((r["extra"] or {}).get("needles") or [])
        r["answer_needle"] = ans
        r["prometheus"] = {metric: v for (alias, metric), v in prom.items() if alias == r["alias"]}
        trace = trace_for_call(traces, cid) if cid else None
        tblob = json.dumps(trace) if trace else ""
        r["jaeger"] = {
            "trace": trace is not None,
            "span_names": sorted({s["operationName"] for s in trace["spans"]}) if trace else [],
            "input_tokens": [t["value"] for s in (trace or {}).get("spans", []) for t in s["tags"]
                             if t["key"] in ("gen_ai.usage.input_tokens", "llm.usage.prompt_tokens")],
            "prompt_in_trace": contains(tblob, mark),
            "router_needles_in_trace": [n for n in ROUTER_NEEDLES if n in tblob],
            "routing_attrs": {t["key"]: t["value"] for s in (trace or {}).get("spans", []) for t in s["tags"]
                              if t["key"].startswith("litellm.routing.")},
            "answer_in_trace": contains(tblob, ans),
            "needles_in_trace": [n for n in needles if n in tblob],
        }
        mine = [o for o in obs if (o.get("metadata") or {}).get("litellm_call_id") == cid] if cid else []
        oblob = json.dumps(mine)
        r["langfuse"] = {
            "observations": len(mine),
            "usage": [o.get("usageDetails") or o.get("usage") for o in mine],
            "cost": [o.get("calculatedTotalCost") or o.get("costDetails") for o in mine],
            "input": [str(o.get("input"))[:80] for o in mine],
            "output": [str(o.get("output"))[:80] for o in mine],
            "prompt_in_langfuse": contains(oblob, mark),
            "router_needles_in_langfuse": [n for n in ROUTER_NEEDLES if n in oblob],
            "answer_in_langfuse": contains(oblob, ans),
            "needles_in_langfuse": [n for n in needles if n in oblob],
        }
        rows = httpx.get(f"{BASE}/spend/logs", params={"request_id": cid}, headers=ADMIN, timeout=180).json() if cid else []
        rows = rows if isinstance(rows, list) else []
        sblob = json.dumps(rows)
        r["spend_logs"] = {
            "rows": len(rows),
            "spend": [row.get("spend") for row in rows],
            "total_tokens": [row.get("total_tokens") for row in rows],
            "prompt_tokens": [row.get("prompt_tokens") for row in rows],
            "completion_tokens": [row.get("completion_tokens") for row in rows],
            "routing_decision_keys": [sorted(((row.get("metadata") or {}).get("routing_decision") or {}).keys()) for row in rows],
            "router_needles_in_row": [n for n in ROUTER_NEEDLES if n in sblob],
            "status": [row.get("status") for row in rows],
            "stored_no_log": [((row.get("proxy_server_request") or {}).get("no-log")) for row in rows],
            "messages": [str(row.get("messages"))[:80] for row in rows],
            "response": [str(row.get("response"))[:80] for row in rows],
            "request": [str(row.get("proxy_server_request"))[:80] for row in rows],
            "guardrail_information": [
                [{k: (str(g.get(k))[:60] if g.get(k) is not None else None)
                  for k in ("guardrail_name", "guardrail_status", "guardrail_request", "guardrail_response", "match_details")}
                 for g in (((row.get("metadata") or {}).get("guardrail_information")) or []) if isinstance(g, dict)]
                for row in rows],
            "error_message": [str(((row.get("metadata") or {}).get("error_information") or {}).get("error_message"))[:100]
                              for row in rows],
            "prompt_in_row": contains(sblob, mark),
            "answer_in_row": contains(sblob, ans),
            "needles_in_row": [n for n in needles if n in sblob],
            "guard_word_in_row": "zephyrquartz" in sblob,
        }
        info = httpx.get(f"{BASE}/key/info", params={"key": r["key"]}, headers=ADMIN, timeout=180).json()
        r["key_spend"] = (info.get("info") or {}).get("spend")
        mine_ev = [e for e in events if e.get("call_id") == cid or (e.get("key_alias") == r["alias"] and not cid)]
        dumps = "".join(open(os.path.join(d, f)).read() for d in cb_dirs for f in os.listdir(d)
                        if cid and f.startswith(cid)) if cid else ""
        r["callback"] = {
            "events": [e["event"] for e in mine_ev],
            "prompt_tokens": [e.get("prompt_tokens") for e in mine_ev],
            "response_cost": [e.get("response_cost") for e in mine_ev],
            "slo_messages": [e.get("slo_messages", "")[:60] for e in mine_ev],
            "slo_response": [e.get("slo_response", "")[:60] for e in mine_ev],
            "stored_body_no_log": [e.get("stored_body_no_log") for e in mine_ev],
            "prompt_in_callback": contains(dumps, mark),
            "router_needles_in_callback": [n for n in ROUTER_NEEDLES if n in dumps],
            "routing_decision": [e.get("routing_decision") for e in mine_ev],
            "answer_in_callback": contains(dumps, ans),
            "needles_in_callback": [n for n in needles if n in dumps],
        }
        if group in ("E", "L"):
            r["s3"] = {"objects_for_call": sum(1 for k, v in s3.items() if cid and cid in v),
                       "redacted_objects_for_call": sum(1 for k, v in s3.items() if cid and cid in v and REDACTED in v),
                       "prompt_in_s3": any(mark in v for v in s3.values()),
                       "answer_in_s3": bool(ans) and any(ans in v for v in s3.values())}
        del r["key"]
    out = os.path.join(RIG, "out")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{name}-{group}{os.environ.get('QA_TAG', '')}.json"), "w") as f:
        json.dump(results, f, indent=1, default=str)
    for r in results:
        p = r["prometheus"]
        print(json.dumps({
            "case": r["case"], "status": r["status"], "extra": r["extra"],
            "prom_requests": p.get("litellm_requests_metric_total"), "prom_spend": p.get("litellm_spend_metric_total"),
            "jaeger": [r["jaeger"]["trace"], r["jaeger"]["span_names"], r["jaeger"]["input_tokens"],
                       r["jaeger"]["prompt_in_trace"], r["jaeger"]["answer_in_trace"]],
            "langfuse": [r["langfuse"]["observations"], r["langfuse"]["prompt_in_langfuse"], r["langfuse"]["answer_in_langfuse"]],
            "spend": [r["spend_logs"]["rows"], r["spend_logs"]["status"], r["spend_logs"]["spend"],
                      r["spend_logs"]["prompt_tokens"], r["spend_logs"]["messages"], r["spend_logs"]["response"],
                      r["spend_logs"]["request"], r["spend_logs"]["prompt_in_row"], r["spend_logs"]["answer_in_row"],
                      r["spend_logs"]["needles_in_row"]],
            "key_spend": r["key_spend"],
            "cb": [r["callback"]["events"], r["callback"]["prompt_tokens"], r["callback"]["response_cost"],
                   r["callback"]["prompt_in_callback"], r["callback"]["answer_in_callback"], r["callback"]["needles_in_callback"]],
            **({"s3": r["s3"]} if "s3" in r else {}),
            **({"guardrail_information": r["spend_logs"]["guardrail_information"],
                "guard_word_in_row": r["spend_logs"]["guard_word_in_row"]} if group == "C" else {}),
            **({"router_needles": {"cb": r["callback"]["router_needles_in_callback"],
                                   "row": r["spend_logs"]["router_needles_in_row"],
                                   "langfuse": r["langfuse"]["router_needles_in_langfuse"],
                                   "trace": r["jaeger"]["router_needles_in_trace"]},
                "cb_routing_decision": [
                    {k: d.get(k) for k in ("cause", "tier", "routed_model", "matched_keyword", "escalation_keyword")}
                    for d in r["callback"]["routing_decision"] if isinstance(d, dict)],
                "row_routing_decision_keys": r["spend_logs"]["routing_decision_keys"],
                "span_routing": r["jaeger"]["routing_attrs"]} if r["case"].startswith("router") else {}),
        }, default=str))


main()
