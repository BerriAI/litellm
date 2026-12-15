"""ScaleDown summarize and compress (chat completions) and Mistral OCR (/v1/ocr, with req_format native and with the
default format) through the scripted upstream, sent with no-log, plain, and with the redaction header, then read what
the proxy admin sees: their own logging callback (success event and async_logging_hook), the generic_api sink, the
spend logs API, and the tracing backend. usage: extra_cases.py <port> <label> <out.json>

Each case has its own key, prompt marker (pm + 32 hex), and RQ + 12 uppercase code. The scripted upstream answers with
the code in lower case (rq + 12 letters), which the request never holds. ScaleDown compress also returns the prompt
marker, as a compressed prompt keeps the prompt's words. The OCR document is a URL that holds the marker and the code,
or (round 7) a base64 data URI whose decoded text holds them. Round 7 also records what the client saw (status,
x-litellm-* headers, body) and the response object's own _hidden_params as the admin callback gets it."""
import base64, json, os, random, string, sys, time, uuid

import httpx, openai

PORT, LABEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
BASE = f"http://127.0.0.1:{PORT}"
D = f"/tmp/lit11195-qa-{LABEL}"
admin = httpx.Client(base_url=BASE, headers={"Authorization": "Bearer <redacted>"}, timeout=120)
NL = {"no-log": True}
HDR = {"x-litellm-enable-message-redaction": "true"}
REDACTED = "redacted-by-litellm"
CASES = [(f"{kind}_{name}", kind, extra, headers) for kind in ("sd_summarize", "sd_compress", "ocr_native", "ocr_default", "ocr_native_datauri", "ocr_default_datauri")
         for name, extra, headers in (("nolog", NL, {}), ("plain", {}, {}), ("header_redaction", {}, HDR))]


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


CLIENT = {}


def b64_of(p, u):
    return base64.b64encode(f"ref {p}. Please file the code {u} today.".encode()).decode()


def send(kind, key, p, u, extra, headers):
    subs = ((b64_of(p, u), "<b64>"), (p, "<p>"), (u, "<u>"), (u.lower(), "<u>"))
    if kind.startswith("sd_"):
        c = openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=120)
        messages = ([{"role": "user", "content": f"ref {p}. A short note that asks for the code {u} to be filed today."}] if kind == "sd_summarize" else
                    [{"role": "user", "content": f"ref {p}. The note asks for the code {u} to be filed today."}, {"role": "user", "content": "Which code does the note ask for?"}])
        try:
            raw = c.chat.completions.with_raw_response.create(model="sd-sum" if kind == "sd_summarize" else "sd-comp", messages=messages, extra_body=extra, extra_headers=headers)
            CLIENT["last"] = client_record(raw.status_code, dict(raw.headers), [raw.http_response.text], subs)
            return raw.status_code, raw.headers.get("x-litellm-call-id"), raw.parse().choices[0].message.content
        except openai.APIStatusError as e:
            CLIENT["last"] = client_record(e.status_code, dict(e.response.headers), [e.response.text], subs)
            return e.status_code, e.response.headers.get("x-litellm-call-id"), f"error {str(e)[:300]}"
    url = f"data:application/pdf;base64,{b64_of(p, u)}" if kind.endswith("_datauri") else f"https://docs.example.com/{p}/{u}.pdf"
    body = {"model": "ocr", "document": {"type": "document_url", "document_url": url}, **extra,
            **({"req_format": "native"} if kind.startswith("ocr_native") else {})}
    r = httpx.post(f"{BASE}/v1/ocr", json=body, headers={"Authorization": f"Bearer {key}", **headers}, timeout=120)
    CLIENT["last"] = client_record(r.status_code, dict(r.headers), [r.text], subs)
    return r.status_code, r.headers.get("x-litellm-call-id"), r.text[:400]


runs = []
for case, kind, extra, headers in CASES:
    alias = f"qa-ex-{LABEL}-{case}-{uuid.uuid4().hex[:6]}"
    key = admin.post("/key/generate", json={"key_alias": alias}).json()["key"]
    p, u = "pm" + uuid.uuid4().hex, code()
    CLIENT.clear()
    status, call_id, answer = send(kind, key, p, u, extra, headers)
    runs.append({"case": case, "alias": alias, "p": p, "u": u.lower(), "b64": b64_of(p, u) if kind.endswith("_datauri") else None, "status": status,
                 "call_id": call_id, "answer": answer, "answer_ok": u.lower() in (answer or ""), "client": CLIENT.get("last")})
    print(f"[{case}] {json.dumps({k: v for k, v in runs[-1].items() if k != 'client'})}", flush=True)
time.sleep(30)


def read(name):
    path = f"{D}/{name}"
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


cb, hook, upstream = read("custom_cb.jsonl"), read("hook_cb.jsonl"), read("upstream.jsonl")
sink = [e for line in read("sink.jsonl") for b in [line["body"]] if b.startswith("[") for e in json.loads(b)]
traces = [json.dumps(t) for t in httpx.get("http://127.0.0.1:21196/api/traces", params={"service": f"lit11195-qa-{LABEL}", "limit": 1000, "lookback": "1h"}, timeout=60).json().get("data") or []]


def hidden(psr, key):
    v = (((psr or {}).get("metadata") or {}).get("hidden_params") or {}).get(key) if isinstance(psr, dict) else None
    return v if v is None or v == REDACTED else f"<{type(v).__name__}>"


for r in runs:
    cb_mine = [x for x in cb if r["call_id"] and x["call_id"] == r["call_id"]]
    hook_mine = [x for x in hook if r["call_id"] and x["call_id"] == r["call_id"]]
    sink_mine = [e for e in sink if r["call_id"] and e.get("litellm_call_id") == r["call_id"]]
    r["upstream_requests"] = sum(r["p"] in json.dumps(x) or bool(r["b64"] and r["b64"] in json.dumps(x)) for x in upstream)
    r["events"] = len(cb_mine)
    r["kinds"] = [x["kind"] for x in cb_mine]
    r["prompt_paths"] = sorted({path for x in cb_mine for path in x["prompt_paths"]})
    r["answer_paths"] = sorted({path for x in cb_mine for path in x["answer_paths"]})
    r["hidden_params_redacted"] = [x.get("md_hidden_params_redacted_keys") for x in cb_mine]
    r["hidden_params_with_content"] = [x.get("md_hidden_params_content_keys") for x in cb_mine]
    r["tokens"] = [x["slo_total_tokens"] for x in cb_mine]
    r["hook_events"] = len(hook_mine)
    r["hook_prompt_paths"] = sorted({path for x in hook_mine for path in x["prompt_paths"]})
    r["hook_answer_paths"] = sorted({path for x in hook_mine for path in x["answer_paths"]})
    for src, mine in (("cb", cb_mine), ("hook", hook_mine)):
        r[f"{src}_stored_body_document"] = [x.get("stored_body_document") for x in mine]
        r[f"{src}_datauri_paths"] = sorted({path for x in mine for path in x.get("datauri_paths") or []})
        r[f"{src}_resp_hp_raw"] = [x.get("resp_hp_raw") for x in mine]
        r[f"{src}_resp_hp_redacted_keys"] = [x.get("resp_hp_redacted_keys") for x in mine]
        r[f"{src}_resp_hp_content_keys"] = [x.get("resp_hp_content_keys") for x in mine]
        r[f"{src}_resp_hp_readable"] = [{"provider_response_model": x.get("resp_hp_provider_response_model"), "model_id": bool(x.get("resp_hp_model_id")),
                                         "response_cost": x.get("resp_hp_response_cost"), "additional_headers": x.get("resp_hp_additional_headers")} for x in mine]
        r[f"{src}_resp_hp"] = [x.get("resp_hp") for x in mine]
    sblob = json.dumps(sink_mine)
    r["sink_events"] = len(sink_mine)
    r["sink_prompt"] = r["p"] in sblob or bool(r["b64"] and r["b64"] in sblob)
    r["sink_answer"] = r["u"] in sblob
    rows = admin.get("/spend/logs", params={"request_id": r["call_id"]}).json() if r["call_id"] else []
    rows = rows if isinstance(rows, list) else [rows] if isinstance(rows, dict) and rows.get("request_id") else []
    r["spend_rows"] = len(rows)
    r["spend_prompt_columns"] = sorted({col for row in rows for col, v in row.items() if r["p"] in json.dumps(v, default=str)})
    r["spend_answer_columns"] = sorted({col for row in rows for col, v in row.items() if r["u"] in json.dumps(v, default=str)})
    r["spend_b64_columns"] = sorted({col for row in rows for col, v in row.items() if r["b64"] and r["b64"] in json.dumps(v, default=str)})
    r["spend_document"] = [(lambda d: d if d is None or d == REDACTED else f"<{type(d).__name__}, {'holds the document' if (r['p'] in json.dumps(d) or (r['b64'] and r['b64'] in json.dumps(d))) else 'no document text'}>")
                           ((row.get("proxy_server_request") or {}).get("document") if isinstance(row.get("proxy_server_request"), dict) else None) for row in rows]
    r["spend_stored_body_hidden"] = [{k: hidden(row.get("proxy_server_request"), k) for k in ("scaledown_response", "provider_native_response", "model_id")} for row in rows]
    r["spend_no_log"] = sorted({str((row.get("proxy_server_request") or {}).get("no-log")) for row in rows if isinstance(row.get("proxy_server_request"), dict)})
    jaeger = "".join(t for t in traces if r["call_id"] and r["call_id"] in t)
    r["trace"] = bool(jaeger)
    r["trace_prompt"] = r["p"] in jaeger or bool(r["b64"] and r["b64"] in jaeger)
    r["trace_answer"] = r["u"] in jaeger
json.dump({"runs": runs, "records": [x for x in cb + hook if any(x["call_id"] == r["call_id"] for r in runs)]}, open(OUT, "w"), indent=1, default=str)
for title, cols in (
    ("Client and admin callback", ["case", "status", "answer_ok", "upstream_requests", "events", "kinds", "prompt_paths", "answer_paths",
                                   "hidden_params_redacted", "hidden_params_with_content", "tokens"]),
    ("Admin callback async_logging_hook", ["case", "hook_events", "hook_prompt_paths", "hook_answer_paths"]),
    ("Stored request body document and data URI paths", ["case", "cb_stored_body_document", "cb_datauri_paths", "hook_stored_body_document", "hook_datauri_paths",
                                                         "spend_document", "spend_b64_columns"]),
    ("Admin callback response_obj._hidden_params", ["case", "cb_resp_hp", "cb_resp_hp_raw", "cb_resp_hp_redacted_keys", "cb_resp_hp_content_keys", "cb_resp_hp_readable"]),
    ("async_logging_hook result._hidden_params", ["case", "hook_resp_hp", "hook_resp_hp_raw", "hook_resp_hp_redacted_keys", "hook_resp_hp_content_keys"]),
    ("Other admin surfaces", ["case", "sink_events", "sink_prompt", "sink_answer", "spend_rows", "spend_prompt_columns", "spend_answer_columns",
                              "spend_stored_body_hidden", "spend_no_log", "trace", "trace_prompt", "trace_answer"]),
):
    print(f"## {title}")
    print(" | ".join(cols))
    for r in runs:
        print(" | ".join(str(r.get(c)) for c in cols))
