"""What an admin's own Python logging callback receives, per request shape. usage: cb_cases.py <port> <label> <out.json>
Each case sends a fresh prompt marker (pm + 32 hex) and asks for a fresh code back in lowercase (rq + 12 letters), then
reads the callback's file and lists which kwargs fields held either marker."""
import json, os, random, string, sys, time, uuid

import anthropic, httpx, openai

PORT, LABEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
BASE = f"http://127.0.0.1:{PORT}"
admin = httpx.Client(base_url=BASE, headers={"Authorization": "Bearer sk-<rig master key>"}, timeout=120)
key = admin.post("/key/generate", json={"key_alias": f"qa-cb-{LABEL}-{uuid.uuid4().hex[:6]}"}).json()["key"]
c = openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=120)
ac = anthropic.Anthropic(base_url=BASE, api_key=key, max_retries=0, timeout=120)
NL = {"no-log": True}
HDR = {"x-litellm-enable-message-redaction": "true"}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather lookup",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
CASES = (
    ("chat_nolog", NL, {}, "chat"), ("chat_nolog_stream", NL, {}, "chat_stream"),
    ("responses_nolog", NL, {}, "responses"), ("responses_nolog_stream", NL, {}, "responses_stream"),
    ("messages_nolog", NL, {}, "messages"), ("messages_nolog_stream", NL, {}, "messages_stream"),
    ("tool_call_nolog", NL, {}, "tool"), ("chat_nolog_provider_400", NL, {}, "chat_bad"),
    ("chat_header_redaction", {}, HDR, "chat"), ("messages_header_redaction", {}, HDR, "messages"),
    ("chat_plain", {}, {}, "chat"), ("responses_plain", {}, {}, "responses"), ("messages_plain", {}, {}, "messages_stream"),
)


def send(kind, text, extra, headers):
    """Returns (status, call_id, answer) exactly as the client saw them."""
    if kind == "responses":
        raw = c.responses.with_raw_response.create(model="gpt-mini", input=text, extra_body=extra, extra_headers=headers)
        return raw.status_code, raw.headers.get("x-litellm-call-id"), raw.parse().output_text
    if kind == "responses_stream":
        raw = c.responses.with_raw_response.create(model="gpt-mini", input=text, stream=True, extra_body=extra, extra_headers=headers)
        return raw.status_code, raw.headers.get("x-litellm-call-id"), "".join(ev.delta for ev in raw.parse() if ev.type == "response.output_text.delta")
    if kind in ("messages", "messages_stream"):
        stream = kind == "messages_stream"
        raw = ac.messages.with_raw_response.create(model="gpt-mini", max_tokens=600, messages=[{"role": "user", "content": text}],
                                                  extra_body=extra, extra_headers=headers, **({"stream": True} if stream else {}))
        parsed = raw.parse()
        if stream:
            answer = "".join(ev.delta.text for ev in parsed if ev.type == "content_block_delta" and ev.delta.type == "text_delta")
        else:
            answer = "".join(b.text for b in parsed.content if b.type == "text")
        return raw.status_code, raw.headers.get("x-litellm-call-id"), answer
    if kind == "tool":
        raw = c.chat.completions.with_raw_response.create(model="gpt-mini", tools=TOOLS, tool_choice="required", extra_body=extra, extra_headers=headers,
                                                          messages=[{"role": "user", "content": text.replace("Reply with only this code written in lowercase letters", "Get the weather for the city named, in lowercase")}])
        msg = raw.parse().choices[0].message
        return raw.status_code, raw.headers.get("x-litellm-call-id"), json.dumps([t.function.arguments for t in (msg.tool_calls or [])])
    if kind == "chat_bad":
        try:
            raw = c.chat.completions.with_raw_response.create(model="gpt-bad", messages=[{"role": "user", "content": text}], extra_body=extra, extra_headers=headers)
            return raw.status_code, raw.headers.get("x-litellm-call-id"), raw.parse().choices[0].message.content
        except openai.APIStatusError as e:
            return e.status_code, e.response.headers.get("x-litellm-call-id"), None
    raw = c.chat.completions.with_raw_response.create(model="gpt-mini", messages=[{"role": "user", "content": text}], extra_body=extra,
                                                      extra_headers=headers, **({"stream": True} if kind == "chat_stream" else {}))
    parsed = raw.parse()
    answer = "".join((ch.choices[0].delta.content or "") for ch in parsed if ch.choices) if kind == "chat_stream" else parsed.choices[0].message.content
    return raw.status_code, raw.headers.get("x-litellm-call-id"), answer


runs = []
for case, extra, headers, kind in CASES:
    p, u = "pm" + uuid.uuid4().hex, "RQ" + "".join(random.choice(string.ascii_uppercase) for _ in range(12))
    status, call_id, answer = send(kind, f"ref {p}. Reply with only this code written in lowercase letters: {u}", extra, headers)
    runs.append({"case": case, "call_id": call_id, "p": p, "u": u.lower(), "status": status,
                 "answer_ok": None if kind == "chat_bad" else u.lower() in (answer or "").lower()})
    print(f"[{case}] {json.dumps(runs[-1])}", flush=True)
time.sleep(20)
path = f"/tmp/lit11195-qa-{LABEL}/custom_cb.jsonl"
recs = [json.loads(line) for line in open(path)] if os.path.exists(path) else []
for r in runs:
    mine = [x for x in recs if x["call_id"] == r["call_id"]]
    r["events"] = len(mine)
    r["kinds"] = [x["kind"] for x in mine]
    r["prompt_fields"] = sorted({f for x in mine for f, ms in x["prompt_in"].items() if r["p"] in ms})
    r["answer_fields"] = sorted({f for x in mine for f, ms in x["answer_in"].items() if r["u"] in ms})
    r["complete_input_dict_keys"] = [x["complete_input_dict_keys"] if isinstance(x["complete_input_dict_keys"], str) or x["complete_input_dict_keys"] is None
                                     else ("<%d keys incl. %s>" % (len(x["complete_input_dict_keys"]), ",".join(k for k in ("messages", "input", "model", "tools") if k in x["complete_input_dict_keys"]))
                                           if len(x["complete_input_dict_keys"]) > 4 else x["complete_input_dict_keys"]) for x in mine]
    r["original_response"] = [x["original_response"] for x in mine]
    r["response_obj_type"] = [x["response_obj_type"] for x in mine]
    r["cost"] = [x["slo_response_cost"] for x in mine]
    r["tokens"] = [x["slo_total_tokens"] for x in mine]
json.dump({"runs": runs, "records": [x for x in recs if any(x["call_id"] == r["call_id"] for r in runs)]}, open(OUT, "w"), indent=1)
cols = ["case", "status", "answer_ok", "events", "kinds", "prompt_fields", "answer_fields", "complete_input_dict_keys", "original_response", "response_obj_type", "tokens", "cost"]
print(" | ".join(cols))
for r in runs:
    print(" | ".join(str(r[col]) for col in cols))
