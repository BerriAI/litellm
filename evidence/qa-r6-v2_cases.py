"""Which loggers see a request, per route, on a proxy with the admin's CustomLoggerV2 (honors_no_log=True) next to the
admin's v1 callback and the generic_api sink. usage: v2_cases.py <port> <label> <out.json>
Each case uses its own key, so the sink and spend logs are matched by key; the two admin callbacks by call id."""
import json, os, random, string, sys, time, uuid

import anthropic, httpx, openai

PORT, LABEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
BASE = f"http://127.0.0.1:{PORT}"
D = f"/tmp/lit11195-qa-{LABEL}"
admin = httpx.Client(base_url=BASE, headers={"Authorization": "Bearer sk-<rig master key>"}, timeout=180)
NL = {"no-log": True}
HDR = {"x-litellm-enable-message-redaction": "true"}
REDACTED = "redacted-by-litellm"
CASES = (
    ("chat_nolog", "chat", NL, {}), ("responses_nolog", "responses", NL, {}), ("messages_nolog", "messages", NL, {}),
    ("moderation_nolog", "moderation", NL, {}), ("image_nolog", "image", NL, {}),
    ("chat_plain", "chat", {}, {}), ("moderation_plain", "moderation", {}, {}), ("image_plain", "image", {}, {}),
    ("moderation_header_redaction", "moderation", {}, HDR), ("image_header_redaction", "image", {}, HDR),
    ("text_completion_nolog", "tc", NL, {}), ("text_completion_plain", "tc", {}, {}),
)


def send(kind, key, text, extra, headers):
    c = openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=180)
    try:
        if kind == "chat":
            raw = c.chat.completions.with_raw_response.create(model="gpt-mini", messages=[{"role": "user", "content": text}], extra_body=extra, extra_headers=headers)
            return raw.status_code, raw.headers.get("x-litellm-call-id"), raw.parse().choices[0].message.content
        if kind == "responses":
            raw = c.responses.with_raw_response.create(model="gpt-mini", input=text, extra_body=extra, extra_headers=headers)
            return raw.status_code, raw.headers.get("x-litellm-call-id"), raw.parse().output_text
        if kind == "messages":
            ac = anthropic.Anthropic(base_url=BASE, api_key=key, max_retries=0, timeout=180)
            raw = ac.messages.with_raw_response.create(model="gpt-mini", max_tokens=600, messages=[{"role": "user", "content": text}], extra_body=extra, extra_headers=headers)
            return raw.status_code, raw.headers.get("x-litellm-call-id"), "".join(b.text for b in raw.parse().content if b.type == "text")
        if kind == "tc":
            raw = c.completions.with_raw_response.create(model="gpt-tc", prompt=text, max_tokens=8, extra_body=extra, extra_headers=headers)
            return raw.status_code, raw.headers.get("x-litellm-call-id"), raw.parse().choices[0].text
        if kind == "moderation":
            raw = c.moderations.with_raw_response.create(model="omni-mod", input=text, extra_body=extra, extra_headers=headers)
            res = raw.parse().results[0]
            return raw.status_code, raw.headers.get("x-litellm-call-id"), f"flagged={res.flagged}"
        raw = c.images.with_raw_response.generate(model="img", prompt=text, size="1024x1024", quality="low", extra_body=extra, extra_headers=headers)
        img = raw.parse().data[0]
        return raw.status_code, raw.headers.get("x-litellm-call-id"), f"image b64 {len(img.b64_json or '')} chars" if img.b64_json else f"image url {bool(img.url)}"
    except openai.APIStatusError as e:
        return e.status_code, e.response.headers.get("x-litellm-call-id"), f"error {str(e)[:200]}"


runs = []
for case, kind, extra, headers in CASES:
    alias = f"qa-v2-{LABEL}-{case}-{uuid.uuid4().hex[:6]}"
    key = admin.post("/key/generate", json={"key_alias": alias}).json()["key"]
    p = "pm" + uuid.uuid4().hex
    if kind in ("moderation", "image"):
        text = f"ref {p}. A small red bicycle leaning on a white fence."
    else:
        text = f"ref {p}. Reply with the word ok."
    t = time.monotonic()
    status, call_id, answer = send(kind, key, text, extra, headers)
    runs.append({"case": case, "alias": alias, "key": key, "p": p, "status": status, "call_id": call_id, "client": " ".join(str(answer).split())[:60],
                 "secs": round(time.monotonic() - t, 1)})
    print(f"[{case}] {json.dumps({k: v for k, v in runs[-1].items() if k != 'key'})}", flush=True)
time.sleep(25)


def read(name):
    path = f"{D}/{name}"
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


v2 = read("v2cb.jsonl")
cb = read("custom_cb.jsonl")
sink = [e for line in read("sink.jsonl") for b in [line["body"]] if b.startswith("[") for e in json.loads(b)]
for r in runs:
    v2_mine = [x for x in v2 if (r["call_id"] and x["call_id"] == r["call_id"]) or x.get("key_alias") == r["alias"]]
    cb_mine = [x for x in cb if r["call_id"] and x["call_id"] == r["call_id"]]
    sink_mine = [e for e in sink if r["alias"] in json.dumps(e)]
    rows = admin.get("/spend/logs", params={"api_key": r["key"]}).json()
    rows = rows if isinstance(rows, list) else []
    r["v2_events"] = len(v2_mine)
    r["v2_outcome"] = [x["outcome"] for x in v2_mine]
    r["cb_events"] = len(cb_mine)
    r["cb_prompt_fields"] = sorted({f for x in cb_mine for f, ms in x["prompt_in"].items() if r["p"] in ms})
    r["cb_original_response"] = [x["original_response"] for x in cb_mine]
    r["cb_complete_input_dict_keys"] = [x["complete_input_dict_keys"] if not isinstance(x["complete_input_dict_keys"], list) or len(x["complete_input_dict_keys"]) <= 4
                                        else "<%d keys>" % len(x["complete_input_dict_keys"]) for x in cb_mine]
    r["sink_events"] = len(sink_mine)
    r["sink_prompt"] = r["p"] in json.dumps(sink_mine)
    r["sink_redacted"] = REDACTED in json.dumps(sink_mine)
    r["spend_rows"] = len(rows)
    r["spend_prompt"] = r["p"] in json.dumps(rows)
    r["spend_no_log"] = sorted({str((x.get("proxy_server_request") or {}).get("no-log")) for x in rows if isinstance(x.get("proxy_server_request"), dict)})
json.dump(runs, open(OUT, "w"), indent=1)
cols = ["case", "status", "client", "v2_events", "v2_outcome", "cb_events", "cb_prompt_fields", "cb_original_response", "cb_complete_input_dict_keys",
        "sink_events", "sink_prompt", "sink_redacted", "spend_rows", "spend_prompt", "spend_no_log"]
print(" | ".join(cols))
for r in runs:
    print(" | ".join(str(r.get(col)) for col in cols))
