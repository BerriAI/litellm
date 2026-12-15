"""QA cases for no_log_mode: drive one live proxy the way a client developer does (OpenAI and Anthropic SDKs),
then read what the proxy admin sees: their logging callback, Prometheus, the tracing backend, the spend logs API,
and the team API. usage: cases.py <port> <label> <out.json>"""
import json, os, random, string, sys, time, uuid

import anthropic, httpx, openai

PORT, LABEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
BASE = f"http://127.0.0.1:{PORT}"
ADMIN = {"Authorization": "Bearer sk-<rig master key>"}
SINK = f"/tmp/lit11195-qa-{LABEL}/sink.jsonl"
NL = {"no-log": True}
admin = httpx.Client(base_url=BASE, headers=ADMIN, timeout=120)
REDACTED = "redacted-by-litellm"


def new_key(name, **fields):
    alias = f"qa-{LABEL}-{name}-{uuid.uuid4().hex[:6]}"
    r = admin.post("/key/generate", json={"key_alias": alias, **fields})
    r.raise_for_status()
    return alias, r.json()["key"]


def code():
    return "RQ" + "".join(random.choice(string.ascii_uppercase) for _ in range(12))


def prompt(p, u):
    return f"ref {p}. Reply with only this code written in lowercase letters: {u}"


runs = []


def record(case, alias, key, p, u, **client):
    run = {"case": case, "alias": alias, "key": key, "prompt_marker": p, "answer_marker": u.lower() if u else None, **client}
    runs.append(run)
    print(f"[{case}] {json.dumps({k: v for k, v in client.items() if k != 'headers'})[:400]}", flush=True)
    return run


def oai(key):
    return openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=120)


def chat_once(case, key_alias_key, p, u, extra, stream=False):
    alias, key = key_alias_key
    c = oai(key)
    msgs = [{"role": "user", "content": prompt(p, u)}]
    if stream:
        s = c.chat.completions.create(model="gpt-mini", messages=msgs, stream=True, stream_options={"include_usage": True}, extra_body=extra)
        text = "".join((ch.choices[0].delta.content or "") for ch in s if ch.choices)
        return record(case, alias, key, p, u, status=200, answer=text)
    raw = c.chat.completions.with_raw_response.create(model="gpt-mini", messages=msgs, extra_body=extra)
    resp = raw.parse()
    return record(case, alias, key, p, u, status=raw.status_code, answer=resp.choices[0].message.content, response_id=resp.id,
                  call_id=raw.headers.get("x-litellm-call-id"), cache_key=raw.headers.get("x-litellm-cache-key"),
                  litellm_headers=sorted(h for h in raw.headers if h.startswith("x-litellm")))


# 1. Headline: chat completion with no-log (OpenAI SDK, extra_body)
p, u = "pm" + uuid.uuid4().hex, code()
chat_once("chat_nolog", new_key("chat_nolog"), p, u, NL)

# 2. Chat completion streaming with no-log
p, u = "pm" + uuid.uuid4().hex, code()
chat_once("chat_nolog_stream", new_key("chat_nolog_stream"), p, u, NL, stream=True)

# 3. /v1/responses streaming with no-log
p, u = "pm" + uuid.uuid4().hex, code()
alias, key = new_key("responses_nolog_stream")
events, text, rid = [], "", None
for ev in oai(key).responses.create(model="gpt-mini", input=prompt(p, u), stream=True, extra_body=NL):
    events.append(ev.type)
    if ev.type == "response.output_text.delta":
        text += ev.delta
    if ev.type == "response.completed":
        rid = ev.response.id
record("responses_nolog_stream", alias, key, p, u, status=200, answer=text, response_id=rid, event_types=sorted(set(events)))

# 4. /v1/messages streaming with no-log (Anthropic SDK)
p, u = "pm" + uuid.uuid4().hex, code()
alias, key = new_key("messages_nolog_stream")
ac = anthropic.Anthropic(base_url=BASE, api_key=key, max_retries=0, timeout=120)
with ac.messages.stream(model="gpt-mini", max_tokens=600, messages=[{"role": "user", "content": prompt(p, u)}], extra_body=NL) as s:
    text = "".join(s.text_stream)
    final = s.get_final_message()
record("messages_nolog_stream", alias, key, p, u, status=200, answer=text, stop_reason=final.stop_reason, usage=final.usage.model_dump())

# 5. Tool call with no-log, and 6. the same tool call redacted by main's header instead
TOOLDESC = "td" + uuid.uuid4().hex
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": f"Weather lookup {TOOLDESC}",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
for case, extra, headers in (("tool_call_nolog", NL, {}), ("tool_call_redaction_header", {}, {"x-litellm-enable-message-redaction": "true"})):
    p, u = "pm" + uuid.uuid4().hex, code()
    alias, key = new_key(case)
    raw = oai(key).chat.completions.with_raw_response.create(
        model="gpt-mini", tools=TOOLS, tool_choice="required", extra_headers=headers, extra_body=extra,
        messages=[{"role": "user", "content": f"ref {p}. Get the weather for the city named {u} written in lowercase letters."}])
    msg = raw.parse().choices[0].message
    record(case, alias, key, p, u, status=raw.status_code, tool_calls=[(t.function.name, t.function.arguments) for t in (msg.tool_calls or [])],
           answer=json.dumps([t.function.arguments for t in (msg.tool_calls or [])]), call_id=raw.headers.get("x-litellm-call-id"), tool_desc_marker=TOOLDESC)

# 7. Team key with no-log
team_alias = f"qa-{LABEL}-team-{uuid.uuid4().hex[:6]}"
team = admin.post("/team/new", json={"team_alias": team_alias}).json()
team_id = team["team_id"]
p, u = "pm" + uuid.uuid4().hex, code()
run = chat_once("team_key_nolog", new_key("team_key_nolog", team_id=team_id), p, u, NL)
run["team_id"], run["team_alias"] = team_id, team_alias

# 8. Cached responses (Redis cache): a no-log miss, then the same body as a no-log hit and as a plain hit;
#    and a plain miss followed by a no-log hit
p, u = "pm" + uuid.uuid4().hex, code()
chat_once("cache_nolog_miss", new_key("cache_nolog_miss"), p, u, NL)
time.sleep(3)
chat_once("cache_nolog_hit_after_nolog", new_key("cache_nolog_hit_after_nolog"), p, u, NL)
chat_once("cache_plain_hit_after_nolog", new_key("cache_plain_hit_after_nolog"), p, u, {})
p, u = "pm" + uuid.uuid4().hex, code()
chat_once("cache_plain_miss", new_key("cache_plain_miss"), p, u, {})
time.sleep(3)
chat_once("cache_nolog_hit_after_plain", new_key("cache_nolog_hit_after_plain"), p, u, NL)


# 9. previous_response_id follow-up after a no-log turn: OpenAI's own Responses API (gpt-mini),
#    and the chat-translated Responses route (gpt-mini-chat, custom_openai), both turns sent with no-log
def responses_turn(c, model, text, prev, extra):
    try:
        r = c.responses.create(model=model, input=text, previous_response_id=prev, extra_body=extra) if prev else c.responses.create(model=model, input=text, extra_body=extra)
        return 200, r.id, r.output_text, None
    except openai.APIStatusError as e:
        return e.status_code, None, None, str(e)[:300]


for case, model, extra in (("followup_native_nolog", "gpt-mini", NL), ("followup_chat_route_nolog", "gpt-mini-chat", NL),
                           ("followup_chat_route_plain", "gpt-mini-chat", {})):
    p, u = "pm" + uuid.uuid4().hex, code()
    alias, key = new_key(case)
    c = oai(key)
    s1, id1, a1, e1 = responses_turn(c, model, f"ref {p}. Remember this code: {u}. Reply with only the word ok.", None, extra)
    time.sleep(8)
    s2, id2, a2, e2 = responses_turn(c, model, "What code did I give you? Reply with only the code written in lowercase letters.", id1, extra)
    record(case, alias, key, p, u, status=[s1, s2], answer=a2, turn1_answer=a1, turn2_error=e2, turn1_error=e1,
           turn2_recalled=bool(a2 and u.lower() in a2.lower()))

# Admin side
time.sleep(30)
lines = open(SINK).read().splitlines() if os.path.exists(SINK) else []
events = [e for line in lines for b in [json.loads(line)["body"]] if b.startswith("[") for e in json.loads(b)]
metrics = admin.get("/metrics/").text
traces = [json.dumps(t) for t in httpx.get("http://127.0.0.1:21196/api/traces", params={"service": f"lit11195-qa-{LABEL}", "limit": 1000, "lookback": "1h"}, timeout=60).json().get("data") or []]
for run in runs:
    mine = [e for e in events if run["alias"] in json.dumps(e)]
    blob = json.dumps(mine)
    run["sink_events"] = len(mine)
    run["sink_status"] = sorted({str(e.get("status")) for e in mine})
    run["sink_prompt"] = run["prompt_marker"] in blob
    run["sink_answer"] = bool(run["answer_marker"]) and run["answer_marker"] in blob
    run["sink_redacted"] = REDACTED in blob
    run["sink_cache_hit"] = sorted({str(e.get("cache_hit")) for e in mine})
    run["sink_tokens"] = [e.get("total_tokens") for e in mine]
    run["sink_cost"] = [round(e.get("response_cost") or 0, 8) for e in mine]
    if "tool_desc_marker" in run:
        run["sink_tool_desc"] = run["tool_desc_marker"] in blob
    series = [l for l in metrics.splitlines() if run["alias"] in l and not l.startswith("#")]
    run["prom_requests"] = sum(float(l.rsplit(" ", 1)[1]) for l in series if l.startswith("litellm_requests_metric_total"))
    run["prom_spend"] = round(sum(float(l.rsplit(" ", 1)[1]) for l in series if l.startswith("litellm_spend_metric_total")), 8)
    jaeger = "".join(t for t in traces if run["alias"] in t)
    run["trace_alias"] = bool(jaeger)
    run["trace_prompt"] = run["prompt_marker"] in jaeger
    run["trace_answer"] = bool(run["answer_marker"]) and run["answer_marker"] in jaeger
    rows = admin.get("/spend/logs", params={"api_key": run["key"]}).json()
    rows = rows if isinstance(rows, list) else []
    rblob = json.dumps(rows)
    run["spend_rows"] = len(rows)
    run["spend"] = round(sum(float(r.get("spend") or 0) for r in rows), 8)
    run["spend_prompt"] = run["prompt_marker"] in rblob
    run["spend_answer"] = bool(run["answer_marker"]) and run["answer_marker"] in rblob
    run["spend_redacted"] = REDACTED in rblob
    run["spend_no_log"] = sorted({str((r.get("proxy_server_request") or {}).get("no-log")) for r in rows if isinstance(r.get("proxy_server_request"), dict)})
    run["spend_request_ids"] = [r.get("request_id") for r in rows]
    if "team_id" in run:
        run["team_spend"] = admin.get("/team/info", params={"team_id": run["team_id"]}).json().get("team_info", {}).get("spend")
    run["client_answer_ok"] = run["answer_marker"] is not None and run.get("answer") is not None and run["answer_marker"] in str(run.get("answer")).lower() and REDACTED not in str(run.get("answer"))
json.dump(runs, open(OUT, "w"), indent=1)
cols = ["case", "status", "client_answer_ok", "sink_events", "sink_status", "sink_prompt", "sink_answer", "sink_redacted", "sink_cache_hit",
        "prom_requests", "prom_spend", "trace_alias", "trace_prompt", "trace_answer", "spend_rows", "spend_prompt", "spend_answer", "spend_redacted", "spend_no_log"]
print(" | ".join(cols))
for run in runs:
    print(" | ".join(str(run.get(col)) for col in cols))
for run in runs:
    extra = {k: run[k] for k in ("cache_key", "response_id", "turn2_recalled", "turn2_error", "sink_tool_desc", "team_spend", "spend", "call_id", "spend_request_ids") if k in run}
    print(run["case"], json.dumps(extra)[:600])
