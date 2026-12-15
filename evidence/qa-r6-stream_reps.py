"""Repeats the streamed callback cases to see how often the admin's callback receives the streamed answer in
served_output_texts, for no-log, header-redacted, and plain requests. usage: stream_reps.py <port> <label> <out.json>
Same prompt and answer markers as cb_cases.py. Four rounds of each case, interleaved."""
import json, os, random, string, sys, time, uuid

import anthropic, httpx, openai

PORT, LABEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
REPS = 4
BASE = f"http://127.0.0.1:{PORT}"
admin = httpx.Client(base_url=BASE, headers={"Authorization": "Bearer sk-<rig master key>"}, timeout=120)
key = admin.post("/key/generate", json={"key_alias": f"qa-reps-{LABEL}-{uuid.uuid4().hex[:6]}"}).json()["key"]
c = openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=120)
ac = anthropic.Anthropic(base_url=BASE, api_key=key, max_retries=0, timeout=120)
NL = {"no-log": True}
HDR = {"x-litellm-enable-message-redaction": "true"}
CASES = (
    ("chat_nolog_stream", NL, {}, "chat"), ("messages_nolog_stream", NL, {}, "messages"), ("responses_nolog_stream", NL, {}, "responses"),
    ("chat_header_redaction_stream", {}, HDR, "chat"), ("messages_header_redaction_stream", {}, HDR, "messages"),
    ("chat_plain_stream", {}, {}, "chat"), ("messages_plain_stream", {}, {}, "messages"),
)


def send(kind, text, extra, headers):
    if kind == "responses":
        raw = c.responses.with_raw_response.create(model="gpt-mini", input=text, stream=True, extra_body=extra, extra_headers=headers)
        return raw.status_code, raw.headers.get("x-litellm-call-id"), "".join(ev.delta for ev in raw.parse() if ev.type == "response.output_text.delta")
    if kind == "messages":
        raw = ac.messages.with_raw_response.create(model="gpt-mini", max_tokens=600, messages=[{"role": "user", "content": text}],
                                                  extra_body=extra, extra_headers=headers, stream=True)
        return raw.status_code, raw.headers.get("x-litellm-call-id"), "".join(
            ev.delta.text for ev in raw.parse() if ev.type == "content_block_delta" and ev.delta.type == "text_delta")
    raw = c.chat.completions.with_raw_response.create(model="gpt-mini", messages=[{"role": "user", "content": text}], extra_body=extra,
                                                      extra_headers=headers, stream=True)
    return raw.status_code, raw.headers.get("x-litellm-call-id"), "".join((ch.choices[0].delta.content or "") for ch in raw.parse() if ch.choices)


runs = []
for rep in range(REPS):
    for case, extra, headers, kind in CASES:
        p, u = "pm" + uuid.uuid4().hex, "RQ" + "".join(random.choice(string.ascii_uppercase) for _ in range(12))
        status, call_id, answer = send(kind, f"ref {p}. Reply with only this code written in lowercase letters: {u}", extra, headers)
        runs.append({"case": case, "rep": rep, "call_id": call_id, "p": p, "u": u.lower(), "status": status, "answer_exact": u.lower() in (answer or "")})
time.sleep(20)
path = f"/tmp/lit11195-qa-{LABEL}/custom_cb.jsonl"
recs = [json.loads(line) for line in open(path)] if os.path.exists(path) else []
for r in runs:
    mine = [x for x in recs if r["call_id"] and x["call_id"] == r["call_id"]]
    r["events"] = len(mine)
    r["prompt_fields"] = sorted({f for x in mine for f, ms in x["prompt_in"].items() if r["p"] in ms})
    r["answer_fields"] = sorted({f for x in mine for f, ms in x["answer_in"].items() if r["u"] in ms})
    r["served_output_texts"] = [x["served_output_texts"] for x in mine]
json.dump(runs, open(OUT, "w"), indent=1)
print("case | requests | 200s | answer exactly as asked | callback events | served_output_texts present | served_output_texts holds the answer | requests with the prompt in any field | requests with the answer in any other field")
for case, *_ in CASES:
    g = [r for r in runs if r["case"] == case]
    print(" | ".join(str(v) for v in (
        case, len(g), sum(r["status"] == 200 for r in g), sum(r["answer_exact"] for r in g), sum(r["events"] for r in g),
        sum(any(s is not None for s in r["served_output_texts"]) for r in g),
        sum("served_output_texts" in r["answer_fields"] for r in g),
        sum(bool(r["prompt_fields"]) for r in g),
        sum(bool(set(r["answer_fields"]) - {"served_output_texts"}) for r in g))))
