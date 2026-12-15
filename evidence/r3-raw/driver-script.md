```python
"""Drive the no-log matrix against one live proxy and record what each destination saw."""
import json, os, subprocess, sys, time, uuid
import httpx
PORT, LABEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
BASE = f"http://127.0.0.1:{PORT}"; MK = os.environ["LITELLM_MASTER_KEY"]
ADMIN = {"Authorization": f"Bearer {MK}"}
c = httpx.Client(base_url=BASE, timeout=120)
def key(alias, fields):
    r = c.post("/key/generate", headers=ADMIN, json={"key_alias": alias, **fields}); r.raise_for_status(); return r.json()["key"]
KEY_REDACTS = {"metadata": {"logging": [{"callback_name": "langfuse", "callback_type": "success_and_failure", "callback_vars": {"turn_off_message_logging": True}}]}}
KEY_MAY_OPT_OUT = {"metadata": {"allow_client_message_redaction_opt_out": True}}
def chat(marker, extra, stream=False, model="gpt-mini"):
    return "POST", "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": f"Reply with the word ok. ref {marker}"}], "max_completion_tokens": 200, **({"stream": True, "stream_options": {"include_usage": True}} if stream else {}), **extra}
def messages(marker, extra, stream=False):
    return "POST", "/v1/messages", {"model": "gpt-mini", "max_tokens": 200, "messages": [{"role": "user", "content": f"Reply with the word ok. ref {marker}"}], **({"stream": True} if stream else {}), **extra}
def responses(marker, extra):
    return "POST", "/v1/responses", {"model": "gpt-mini", "input": f"Reply with the word ok. ref {marker}", **extra}
def embeddings(marker, extra):
    return "POST", "/v1/embeddings", {"model": "embed-small", "input": f"embedding text {marker}", **extra}
NL = {"no-log": True}
CASES = [
 ("chat_plain", lambda m: chat(m, {}), {}),
 ("chat_nolog", lambda m: chat(m, NL), {}),
 ("chat_nolog_stream", lambda m: chat(m, NL, stream=True), {}),
 ("messages_nolog", lambda m: messages(m, NL), {}),
 ("messages_nolog_stream", lambda m: messages(m, NL, stream=True), {}),
 ("responses_nolog", lambda m: responses(m, NL), {}),
 ("embeddings_nolog", lambda m: embeddings(m, NL), {}),
 ("chat_nolog_false", lambda m: chat(m, {"no-log": False}), {}),
 ("chat_nolog_redaction_optout_header", lambda m: chat(m, NL), {"litellm-disable-message-redaction": "true"}),
 ("chat_nolog_disable_sink", lambda m: chat(m, NL), {"x-litellm-disable-callbacks": "generic_api"}),
 ("chat_plain_disable_sink", lambda m: chat(m, {}), {"x-litellm-disable-callbacks": "generic_api"}),
 ("chat_nolog_upstream_400", lambda m: chat(m, NL, model="gpt-bad"), {}),
 ("chat_redaction_header", lambda m: chat(m, {}), {"x-litellm-enable-message-redaction": "true"}),
 ("chat_redaction_header_upstream_400", lambda m: chat(m, {}, model="gpt-bad"), {"x-litellm-enable-message-redaction": "true"}),
 ("chat_plain_upstream_400", lambda m: chat(m, {}, model="gpt-bad"), {}),
 ("chat_nolog_optout_allowed_key", lambda m: chat(m, NL), {"litellm-disable-message-redaction": "true"}, KEY_MAY_OPT_OUT),
 ("chat_redaction_header_optout_allowed_key", lambda m: chat(m, {}), {"x-litellm-enable-message-redaction": "true", "litellm-disable-message-redaction": "true"}, KEY_MAY_OPT_OUT),
 ("chat_key_redaction", lambda m: chat(m, {}), {}, KEY_REDACTS),
 ("chat_key_redaction_upstream_400", lambda m: chat(m, {}, model="gpt-bad"), {}, KEY_REDACTS),
 ("chat_nolog_stream_upstream_400", lambda m: chat(m, NL, stream=True, model="gpt-bad"), {}),
 ("chat_nolog_model_denied", lambda m: chat(m, NL), {}, {"models": ["embed-small"]}),
 ("chat_plain_model_denied", lambda m: chat(m, {}), {}, {"models": ["embed-small"]}),
 ("chat_nolog_rate_limited", lambda m: chat(m, NL), {}, {"rpm_limit": 1}, True),
 ("chat_plain_rate_limited", lambda m: chat(m, {}), {}, {"rpm_limit": 1}, True),
 ("chat_client_body_redaction_upstream_400", lambda m: chat(m, {"turn_off_message_logging": True}, model="gpt-bad"), {}),
]
runs = []
for name, build, headers, *key_fields in CASES:
    marker = "mk" + uuid.uuid4().hex; alias = f"lit11195-{LABEL}-{name}-{uuid.uuid4().hex[:8]}"
    k = key(alias, key_fields[0] if key_fields else {}); method, path, body = build(marker)
    warm = "warm" + uuid.uuid4().hex
    if len(key_fields) > 1:
        c.request(*chat(warm, {})[:2], headers={"Authorization": f"Bearer {k}"}, json=chat(warm, {})[2])
    r = c.request(method, path, headers={"Authorization": f"Bearer {k}", **headers}, json=body)
    runs.append({"case": name, "alias": alias, "marker": marker, "warm": warm, "key": k, "status": r.status_code, "call_id": r.headers.get("x-litellm-call-id"), "response_has_text": len(r.text) > 0, "resp_head": r.text[:160]})
time.sleep(25)
sink = open(os.environ["SINK_FILE"]).read() if os.path.exists(os.environ["SINK_FILE"]) else ""
events = [e for line in sink.splitlines() for e in (json.loads(json.loads(line)["body"]) if json.loads(line)["body"].startswith("[") else [])]
metrics = c.get("/metrics/", headers=ADMIN).text
jaeger = httpx.get(f"http://127.0.0.1:21196/api/traces", params={"service": f"lit11195-{LABEL}", "limit": 500, "lookback": "1h"}, timeout=60).text
def psql(q):
    return subprocess.run(["docker", "exec", "lit11195-pg", "psql", "-U", "lt", "-d", os.environ["DBNAME"], "-At", "-c", q], capture_output=True, text=True).stdout.strip()
for run in runs:
    mine = [e for e in events if run["alias"] in json.dumps(e) and run["warm"] not in json.dumps(e)]
    run["sink_events"] = len(mine); run["sink_status"] = sorted({e.get("status") for e in mine}); run["sink_has_prompt"] = run["marker"] in json.dumps(mine)
    run["sink_cost"] = [round(e.get("response_cost") or 0, 8) for e in mine]; run["sink_tokens"] = [e.get("total_tokens") for e in mine]
    series = [l for l in metrics.splitlines() if run["alias"] in l and not l.startswith("#")]
    run["prom_series"] = len(series)
    run["prom_requests"] = sum(float(l.rsplit(" ", 1)[1]) for l in series if l.startswith("litellm_requests_metric_total"))
    run["prom_spend"] = round(sum(float(l.rsplit(" ", 1)[1]) for l in series if l.startswith("litellm_spend_metric_total")), 8)
    run["prom_failures"] = sum(float(l.rsplit(" ", 1)[1]) for l in series if l.startswith("litellm_proxy_failed_requests_metric_total"))
    run["otel_has_call"] = bool(run["call_id"]) and run["call_id"] in jaeger; run["otel_has_alias"] = run["alias"] in jaeger; run["otel_has_prompt"] = run["marker"] in jaeger
    row = psql(f"""SELECT count(*), coalesce(sum(s.spend),0), bool_or(position('{run["marker"]}' in row_to_json(s)::text) > 0) FROM "LiteLLM_SpendLogs" s JOIN "LiteLLM_VerificationToken" k ON k.token = s.api_key WHERE k.key_alias='{run["alias"]}'""")
    run["spend_rows"], run["spend_sum"], run["spend_has_prompt"] = (row.split("|") + ["", "", ""])[:3]
    api = c.get("/spend/logs", params={"api_key": run["key"]}, headers=ADMIN)
    api_rows = [r for r in (api.json() if api.status_code == 200 and isinstance(api.json(), list) else []) if run["warm"] not in json.dumps(r)]
    run["api_status"] = api.status_code; run["api_rows"] = len(api_rows); run["api_has_prompt"] = run["marker"] in json.dumps(api_rows)
    run["api_spend"] = round(sum(float(r.get("spend") or 0) for r in api_rows), 8)
    run["api_stored_no_log"] = sorted({str((r.get("proxy_server_request") or {}).get("no-log")) if isinstance(r.get("proxy_server_request"), dict) else "n/a" for r in api_rows})
    run["key_spend"] = psql(f"""SELECT spend FROM "LiteLLM_VerificationToken" WHERE key_alias='{run["alias"]}'""")
json.dump(runs, open(OUT, "w"), indent=1)
cols = ["case", "status", "sink_events", "sink_status", "sink_has_prompt", "prom_requests", "prom_failures", "prom_spend", "otel_has_alias", "otel_has_prompt", "spend_rows", "spend_has_prompt", "api_rows", "api_has_prompt", "api_spend", "api_stored_no_log", "key_spend"]
print(" | ".join(cols))
for run in runs: print(" | ".join(str(run[col]) for col in cols))
```
