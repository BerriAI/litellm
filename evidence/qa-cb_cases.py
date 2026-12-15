"""What an admin's own Python logging callback receives for no-log requests. usage: cb_cases.py <port> <label>"""
import json, os, random, string, sys, time, uuid

import httpx, openai

PORT, LABEL = sys.argv[1], sys.argv[2]
BASE = f"http://127.0.0.1:{PORT}"
admin = httpx.Client(base_url=BASE, headers={"Authorization": "Bearer <redacted>"}, timeout=120)
key = admin.post("/key/generate", json={"key_alias": f"qa-cb-{LABEL}-{uuid.uuid4().hex[:6]}"}).json()["key"]
c = openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=120)
NL = {"no-log": True}
HDR = {"x-litellm-enable-message-redaction": "true"}
runs = []
for case, extra, headers, kind in (("chat_nolog", NL, {}, "chat"), ("chat_nolog_stream", NL, {}, "stream"), ("responses_nolog", NL, {}, "responses"),
                                   ("chat_header_redaction", {}, HDR, "chat"), ("chat_plain", {}, {}, "chat")):
    p, u = "pm" + uuid.uuid4().hex, "RQ" + "".join(random.choice(string.ascii_uppercase) for _ in range(12))
    text = f"ref {p}. Reply with only this code written in lowercase letters: {u}"
    if kind == "responses":
        raw = c.responses.with_raw_response.create(model="gpt-mini", input=text, extra_body=extra, extra_headers=headers)
        answer = raw.parse().output_text
    else:
        raw = c.chat.completions.with_raw_response.create(model="gpt-mini", messages=[{"role": "user", "content": text}], extra_body=extra,
                                                          extra_headers=headers, **({"stream": True} if kind == "stream" else {}))
        parsed = raw.parse()
        answer = "".join((ch.choices[0].delta.content or "") for ch in parsed if ch.choices) if kind == "stream" else parsed.choices[0].message.content
    runs.append({"case": case, "call_id": raw.headers.get("x-litellm-call-id"), "p": p, "u": u.lower(), "status": raw.status_code, "answer_ok": u.lower() in (answer or "").lower()})
time.sleep(15)
recs = [json.loads(l) for l in open(f"/tmp/lit11195-qa-{LABEL}/custom_cb.jsonl")] if os.path.exists(f"/tmp/lit11195-qa-{LABEL}/custom_cb.jsonl") else []
fields = ["kwargs_messages", "kwargs_input", "complete_input_dict", "original_response", "response_obj", "slo_messages", "slo_response"]
print("case | status | answer_ok | callback events | fields holding the prompt | fields holding the answer")
for r in runs:
    mine = [x for x in recs if x["call_id"] == r["call_id"]]
    print(" | ".join(str(v) for v in (r["case"], r["status"], r["answer_ok"], len(mine),
          sorted({f for x in mine for f in fields if r["p"] in x[f]}), sorted({f for x in mine for f in fields if r["u"] in x[f]}))))
