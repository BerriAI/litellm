"""QA cases, part 2: cached responses within one key's cache partition, and a chat-route Responses follow-up after a
turn redacted by main's x-litellm-enable-message-redaction header. usage: cases2.py <port> <label> <out.json>"""
import json, os, random, string, sys, time, uuid

import httpx, openai

PORT, LABEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
BASE = f"http://127.0.0.1:{PORT}"
ADMIN = {"Authorization": "Bearer sk-<rig master key>"}
SINK = f"/tmp/lit11195-qa-{LABEL}/sink.jsonl"
NL = {"no-log": True}
REDACTED = "redacted-by-litellm"
admin = httpx.Client(base_url=BASE, headers=ADMIN, timeout=120)


def new_key(name):
    alias = f"qa2-{LABEL}-{name}-{uuid.uuid4().hex[:6]}"
    r = admin.post("/key/generate", json={"key_alias": alias})
    r.raise_for_status()
    return alias, r.json()["key"]


def code():
    return "RQ" + "".join(random.choice(string.ascii_uppercase) for _ in range(12))


runs = []


def chat(case, alias, key, p, u, extra):
    raw = openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=120).chat.completions.with_raw_response.create(
        model="gpt-mini", messages=[{"role": "user", "content": f"ref {p}. Reply with only this code written in lowercase letters: {u}"}], extra_body=extra)
    resp = raw.parse()
    run = {"case": case, "alias": alias, "key": key, "prompt_marker": p, "answer_marker": u.lower(), "status": raw.status_code,
           "answer": resp.choices[0].message.content, "response_id": resp.id, "call_id": raw.headers.get("x-litellm-call-id"),
           "cache_key_header": raw.headers.get("x-litellm-cache-key") is not None}
    runs.append(run)
    print(f"[{case}] {json.dumps(run)[:300]}", flush=True)
    time.sleep(3)


# Cached responses. Exact-cache entries are partitioned per key, so each sequence uses one key.
alias, key = new_key("cache_seq_a")
p, u = "pm" + uuid.uuid4().hex, code()
chat("cache_a1_nolog_miss", alias, key, p, u, NL)
chat("cache_a2_nolog_hit", alias, key, p, u, NL)
chat("cache_a3_plain_hit", alias, key, p, u, {})
alias, key = new_key("cache_seq_b")
p, u = "pm" + uuid.uuid4().hex, code()
chat("cache_b1_plain_miss", alias, key, p, u, {})
chat("cache_b2_nolog_hit", alias, key, p, u, NL)

# Chat-route Responses follow-up after a turn redacted by main's header (both turns send the header)
alias, key = new_key("followup_chat_route_header")
p, u = "pm" + uuid.uuid4().hex, code()
c = openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=120, default_headers={"x-litellm-enable-message-redaction": "true"})
r1 = c.responses.create(model="gpt-mini-chat", input=f"ref {p}. Remember this code: {u}. Reply with only the word ok.")
time.sleep(8)
try:
    r2 = c.responses.create(model="gpt-mini-chat", previous_response_id=r1.id, input="What code did I give you? Reply with only the code written in lowercase letters.")
    s2, a2, e2 = 200, r2.output_text, None
except openai.APIStatusError as e:
    s2, a2, e2 = e.status_code, None, str(e)[:200]
runs.append({"case": "followup_chat_route_header", "alias": alias, "key": key, "prompt_marker": p, "answer_marker": u.lower(), "status": [200, s2],
             "answer": a2, "turn2_error": e2, "turn2_recalled": bool(a2 and u.lower() in a2.lower())})
print(f"[followup_chat_route_header] {json.dumps(runs[-1])[:400]}", flush=True)

time.sleep(30)
lines = open(SINK).read().splitlines() if os.path.exists(SINK) else []
events = [e for line in lines for b in [json.loads(line)["body"]] if b.startswith("[") for e in json.loads(b)]
spend_cache = {}
for run in runs:
    mine = [e for e in events if (run.get("call_id") and e.get("litellm_call_id") == run["call_id"]) or (not run.get("call_id") and run["alias"] in json.dumps(e))]
    blob = json.dumps(mine)
    run["sink_events"] = len(mine)
    run["sink_prompt"] = run["prompt_marker"] in blob
    run["sink_answer"] = run["answer_marker"] in blob
    run["sink_redacted"] = REDACTED in blob
    run["sink_cache_hit"] = [e.get("cache_hit") for e in mine]
    run["client_answer_ok"] = bool(run.get("answer")) and run["answer_marker"] in run["answer"].lower() and REDACTED not in run["answer"]
    if run["key"] not in spend_cache:
        spend_cache[run["key"]] = admin.get("/spend/logs", params={"api_key": run["key"]}).json()
    rows = spend_cache[run["key"]] if isinstance(spend_cache[run["key"]], list) else []
    run["spend_rows_for_key"] = [
        {"request_id": r.get("request_id"), "cache_hit": r.get("cache_hit"), "prompt": run["prompt_marker"] in json.dumps(r),
         "answer": run["answer_marker"] in json.dumps(r), "redacted": REDACTED in json.dumps(r),
         "no_log": (r.get("proxy_server_request") or {}).get("no-log") if isinstance(r.get("proxy_server_request"), dict) else None}
        for r in sorted(rows, key=lambda r: str(r.get("startTime")))]
json.dump(runs, open(OUT, "w"), indent=1)
cols = ["case", "status", "client_answer_ok", "response_id", "cache_key_header", "sink_events", "sink_prompt", "sink_answer", "sink_redacted", "sink_cache_hit"]
print(" | ".join(cols))
for run in runs:
    print(" | ".join(str(run.get(col)) for col in cols))
for k in dict.fromkeys(r["key"] for r in runs):
    run = next(r for r in runs if r["key"] == k)
    print("spend rows for", run["alias"], json.dumps(run["spend_rows_for_key"]))
print("followup_chat_route_header turn2:", runs[-1]["status"], runs[-1]["turn2_recalled"], runs[-1]["turn2_error"])
