"""Text completions (/v1/completions) through a text-completion-openai/ deployment, the path whose handler keeps the raw
provider response in hidden_params, sent the way a client developer does with the OpenAI Python SDK, then read what the
proxy admin sees: their own logging callback (success event and async_logging_hook), the generic_api sink, the spend
logs API (/spend/logs?request_id=), the tracing backend, and Prometheus. usage: tc_cases.py <port> <label> <out.json>

Each case has its own key, prompt marker (pm + 32 hex), and answer code. The prompt shows two codes in upper case next
to their lower-case form and ends with a third code in upper case, so the model answers with that code in lower case
(rq + 12 letters), which never appears in the prompt. The two cache pairs reuse one key and one prompt."""
import json, os, random, string, sys, time, uuid

import httpx, openai

PORT, LABEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
BASE = f"http://127.0.0.1:{PORT}"
D = f"/tmp/lit11195-qa-{LABEL}"
admin = httpx.Client(base_url=BASE, headers={"Authorization": "Bearer <redacted>"}, timeout=120)
NL = {"no-log": True}
HDR = {"x-litellm-enable-message-redaction": "true"}
REDACTED = "redacted-by-litellm"
CASES = (
    ("tc_nolog", "gpt-tc", NL, {}, False, None), ("tc_nolog_stream", "gpt-tc", NL, {}, True, None),
    ("tc_plain", "gpt-tc", {}, {}, False, None), ("tc_plain_stream", "gpt-tc", {}, {}, True, None),
    ("tc_header_redaction", "gpt-tc", {}, HDR, False, None), ("tc_header_redaction_stream", "gpt-tc", {}, HDR, True, None),
    ("tc_cache_nolog_miss", "gpt-tc", NL, {}, False, "a"), ("tc_cache_nolog_hit_after_nolog", "gpt-tc", NL, {}, False, "a"),
    ("tc_cache_plain_miss", "gpt-tc", {}, {}, False, "b"), ("tc_cache_nolog_hit_after_plain", "gpt-tc", NL, {}, False, "b"),
    ("tc_chat_model_nolog", "gpt-mini", NL, {}, False, None),
)


import re as _re

_UUID = _re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _shape_paths(obj, prefix="", out=None):
    """Every key path of a JSON value with the value's type, lists read through their first item."""
    out = set() if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            _shape_paths(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(obj, list):
        out.add(f"{prefix}:list")
        if obj:
            _shape_paths(obj[0], f"{prefix}[0]", out)
    else:
        out.add(f"{prefix}:{type(obj).__name__}")
    return out


def _norm(text, subs):
    """A client-facing value with the case's own markers, ids, and every number replaced, so base and head compare."""
    for old, new in subs:
        if old:
            text = text.replace(old, new)
    text = _re.sub(r'"(id|system_fingerprint|created)": ?("[^"]*"|\d+)', r'"\1": "<v>"', text)
    text = _UUID.sub("<uuid>", text)
    return _re.sub(r"\d+(\.\d+)?(e-?\d+)?", "N", text)


def client_record(status, headers, bodies, subs):
    """What the client saw: status, the x-litellm-* headers (values normalized), and the body's key paths and text."""
    parsed = []
    for b in bodies:
        try:
            parsed.append(json.loads(b))
        except ValueError:
            parsed.append(b)
    shape = set()
    for p in parsed:
        _shape_paths(p, "", shape)
    return {"status": status,
            "headers": {k.lower(): _norm(v, subs) for k, v in sorted(headers.items()) if k.lower().startswith("x-litellm")},
            "body_shape": sorted(shape),
            "body_norm": _norm("\n".join(bodies), subs)[:4000]}


def code():
    return "RQ" + "".join(random.choice(string.ascii_uppercase) for _ in range(12))


def prompt(p, u):
    return (f"ref {p}. Lowercase each code.\nInput: RQHBWKZTMPLDQA\nOutput: rqhbwkztmpldqa\n"
            f"Input: RQXCVNJRTEWOPS\nOutput: rqxcvnjrtewops\nInput: {u}\nOutput:")


CLIENT = {}


def send(key, model, text, extra, headers, stream, subs=()):
    c = openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=120)
    try:
        raw = c.completions.with_raw_response.create(model=model, prompt=text, max_tokens=16, temperature=0, extra_body=extra, extra_headers=headers,
                                                     **({"stop": ["\n"]} if model == "gpt-tc" else {}), **({"stream": True} if stream else {}))
        parsed = raw.parse()
        if not stream:
            CLIENT["last"] = client_record(raw.status_code, dict(raw.headers), [raw.http_response.text], subs)
            return raw.status_code, raw.headers.get("x-litellm-call-id"), parsed.choices[0].text, raw.headers.get("x-litellm-cache-key") is not None, None
        all_chunks = list(parsed)
        CLIENT["last"] = client_record(raw.status_code, dict(raw.headers), [ch.model_dump_json() for ch in all_chunks], subs)
        chunks = [ch for ch in all_chunks if ch.choices]
        answer = "".join(ch.choices[0].text or "" for ch in chunks)
        null_text = f"{sum(ch.choices[0].text is None for ch in chunks)} of {len(chunks)} chunks"
        return raw.status_code, raw.headers.get("x-litellm-call-id"), answer, raw.headers.get("x-litellm-cache-key") is not None, null_text
    except openai.APIStatusError as e:
        CLIENT["last"] = client_record(e.status_code, dict(e.response.headers), [e.response.text], subs)
        return e.status_code, e.response.headers.get("x-litellm-call-id"), f"error {str(e)[:200]}", None, None


runs, pairs = [], {}
for rep, (case, model, extra, headers, stream, pair) in [(rep, c) for rep in (1, 2) for c in CASES]:
    case, pair = f"{case}_r{rep}", pair and f"{pair}{rep}"
    if pair and pair in pairs:
        alias, key, p, u = pairs[pair]
    else:
        alias = f"qa-tc-{LABEL}-{case}-{uuid.uuid4().hex[:6]}"
        key = admin.post("/key/generate", json={"key_alias": alias}).json()["key"]
        p, u = "pm" + uuid.uuid4().hex, code()
        if pair:
            pairs[pair] = (alias, key, p, u)
    CLIENT.clear()
    status, call_id, answer, cache_key, null_text = send(key, model, prompt(p, u), extra, headers, stream, ((p, "<p>"), (u, "<u>"), (u.lower(), "<u>")))
    got = (answer or "").strip() if status == 200 else ""
    runs.append({"client": CLIENT.get("last"), "case": case, "model": model, "alias": alias, "key": key, "p": p, "u": u.lower(), "got": got if len(got) >= 10 else None, "status": status, "call_id": call_id,
                 "answer": answer, "answer_ok": u.lower() in (answer or "") and REDACTED not in (answer or ""), "cache_key_header": cache_key,
                 "stream_chunks_with_null_text": null_text})
    print(f"[{case}] {json.dumps({k: v for k, v in runs[-1].items() if k not in ('key', 'client')})}", flush=True)
    if pair:
        time.sleep(3)
time.sleep(30)


def read(name):
    path = f"{D}/{name}"
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


cb, hook = read("custom_cb.jsonl"), read("hook_cb.jsonl")
sink = [e for line in read("sink.jsonl") for b in [line["body"]] if b.startswith("[") for e in json.loads(b)]
metrics = admin.get("/metrics/").text
traces = [json.dumps(t) for t in httpx.get("http://127.0.0.1:21196/api/traces", params={"service": f"lit11195-qa-{LABEL}", "limit": 1000, "lookback": "1h"}, timeout=60).json().get("data") or []]


def has_answer(r, text):
    """The answer asked for, or the code the client actually got when the model wrote another one, appears in text."""
    return r["u"] in text or bool(r["got"] and json.dumps(r["got"])[1:-1] in text)


def hidden_original_response(psr, u):
    """The raw response copy inside a spend row's stored request body, by shape."""
    v = (((psr or {}).get("metadata") or {}).get("hidden_params") or {}).get("original_response") if isinstance(psr, dict) else None
    if v is None or v == REDACTED:
        return v
    return f"<{type(v).__name__}, answer {'in' if isinstance(v, str) and u in v else 'not in'} it>"


for r in runs:
    cb_mine = [x for x in cb if r["call_id"] and x["call_id"] == r["call_id"]]
    hook_mine = [x for x in hook if r["call_id"] and x["call_id"] == r["call_id"]]
    sink_mine = [e for e in sink if r["call_id"] and e.get("litellm_call_id") == r["call_id"]]
    r["events"] = len(cb_mine)
    r["kinds"] = [x["kind"] for x in cb_mine]
    r["prompt_fields"] = sorted({f for x in cb_mine for f, ms in x["prompt_in"].items() if r["p"] in ms})
    r["answer_fields"] = sorted({f for x in cb_mine for f, ms in x["answer_in"].items() if r["u"] in ms or (r["got"] and r["got"] in ms)})
    r["answer_paths"] = sorted({path for x in cb_mine for path in x["answer_paths"]})
    r["prompt_paths"] = sorted({path for x in cb_mine for path in x["prompt_paths"]})
    r["original_response"] = [x["original_response"] for x in cb_mine]
    r["md_hidden_original_response"] = [x["md_hidden_original_response"] for x in cb_mine]
    r["psr_hidden_original_response"] = [x["psr_hidden_original_response"] for x in cb_mine]
    r["lmd_hidden_original_response"] = [x["lmd_hidden_original_response"] for x in cb_mine]
    r["md_hidden_params_keys"] = [x["md_hidden_params_keys"] for x in cb_mine]
    r["tokens"] = [x["slo_total_tokens"] for x in cb_mine]
    r["cost"] = [x["slo_response_cost"] for x in cb_mine]
    r["hook_events"] = len(hook_mine)
    r["hook_answer_paths"] = sorted({path for x in hook_mine for path in x["answer_paths"]})
    r["hook_prompt_paths"] = sorted({path for x in hook_mine for path in x["prompt_paths"]})
    r["hook_md_hidden_original_response"] = [x["md_hidden_original_response"] for x in hook_mine]
    for src, mine in (("cb", cb_mine), ("hook", hook_mine)):
        r[f"{src}_resp_hp_raw"] = [x.get("resp_hp_raw") for x in mine]
        r[f"{src}_resp_hp_redacted_keys"] = [x.get("resp_hp_redacted_keys") for x in mine]
        r[f"{src}_resp_hp_content_keys"] = [x.get("resp_hp_content_keys") for x in mine]
        r[f"{src}_resp_hp_readable"] = [{"provider_response_model": x.get("resp_hp_provider_response_model"), "model_id": bool(x.get("resp_hp_model_id")),
                                         "response_cost": x.get("resp_hp_response_cost"), "additional_headers": x.get("resp_hp_additional_headers")} for x in mine]
        r[f"{src}_resp_hp_keys"] = [x.get("resp_hp_keys") for x in mine]
    sblob = json.dumps(sink_mine)
    r["sink_events"] = len(sink_mine)
    r["sink_prompt"] = r["p"] in sblob
    r["sink_answer"] = has_answer(r, sblob)
    rows = admin.get("/spend/logs", params={"request_id": r["call_id"]}).json() if r["call_id"] else []
    rows = rows if isinstance(rows, list) else [rows] if isinstance(rows, dict) and rows.get("request_id") else []
    rblob = json.dumps(rows)
    r["spend_rows"] = len(rows)
    r["spend_prompt"] = r["p"] in rblob
    r["spend_answer"] = has_answer(r, rblob)
    r["spend_answer_columns"] = sorted({col for row in rows for col, v in row.items() if has_answer(r, json.dumps(v, default=str))})
    r["spend_prompt_columns"] = sorted({col for row in rows for col, v in row.items() if r["p"] in json.dumps(v, default=str)})
    r["spend_psr_hidden_original_response"] = [hidden_original_response(row.get("proxy_server_request"), r["u"]) for row in rows]
    r["spend_no_log"] = sorted({str((row.get("proxy_server_request") or {}).get("no-log")) for row in rows if isinstance(row.get("proxy_server_request"), dict)})
    r["spend_cache_hit"] = [row.get("cache_hit") for row in rows]
    r["spend"] = [row.get("spend") for row in rows]
    jaeger = "".join(t for t in traces if r["call_id"] and r["call_id"] in t)
    r["trace"] = bool(jaeger)
    r["trace_prompt"] = r["p"] in jaeger
    r["trace_answer"] = has_answer(r, jaeger)
    series = [l for l in metrics.splitlines() if r["alias"] in l and not l.startswith("#")]
    r["prom_requests_for_key"] = sum(float(l.rsplit(" ", 1)[1]) for l in series if l.startswith("litellm_requests_metric_total"))
json.dump({"runs": runs, "records": [x for x in cb + hook if any(x["call_id"] == r["call_id"] for r in runs)]}, open(OUT, "w"), indent=1, default=str)
for title, cols in (
    ("Admin callback", ["case", "status", "answer_ok", "events", "kinds", "prompt_fields", "answer_fields", "answer_paths",
                        "original_response", "md_hidden_original_response", "psr_hidden_original_response", "lmd_hidden_original_response", "tokens", "cost"]),
    ("Admin callback async_logging_hook", ["case", "hook_events", "hook_prompt_paths", "hook_answer_paths", "hook_md_hidden_original_response"]),
    ("Admin callback response_obj._hidden_params", ["case", "cb_resp_hp_raw", "cb_resp_hp_redacted_keys", "cb_resp_hp_content_keys", "cb_resp_hp_readable"]),
    ("async_logging_hook result._hidden_params", ["case", "hook_resp_hp_raw", "hook_resp_hp_redacted_keys", "hook_resp_hp_content_keys"]),
    ("Other admin surfaces", ["case", "sink_events", "sink_prompt", "sink_answer", "spend_rows", "spend_prompt", "spend_answer", "spend_prompt_columns",
                              "spend_answer_columns", "spend_psr_hidden_original_response", "spend_no_log", "spend_cache_hit", "trace", "trace_prompt",
                              "trace_answer", "prom_requests_for_key"]),
):
    print(f"## {title}")
    print(" | ".join(cols))
    for r in runs:
        print(" | ".join(str(r.get(c)) for c in cols))
