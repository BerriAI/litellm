"""Failed OCR requests and Gemini-format requests on the OCR proxy, sent with no-log, plain, and with the redaction
header, then read what the proxy admin sees: their own logging callback (success and failure events, and its
async_logging_hook), the generic_api sink, the spend logs API (which the Logs page reads), and the tracing backend.
usage: fg_cases.py <port> <label> <out.json>

Failed OCR: POST /v1/ocr with a document URL that holds the case's prompt marker (pm + 32 hex) and FAIL400, which the
scripted Mistral upstream answers with a 400. Gemini format: POST /v1beta/models/<model>:generateContent (and
:streamGenerateContent?alt=sse) the way a Gemini REST client sends it, with the x-goog-api-key header. contents holds
the prompt marker and a RQ + 12 uppercase code, systemInstruction (or system_instruction) holds a second marker, the
system marker. gpt-mini is openai/gpt-5.4-mini, reached through LiteLLM's generateContent adapter, and gem-flash is
gemini/gemini-2.5-flash-lite, which LiteLLM calls through Google's own generateContent API.
usage: fg_cases.py <port> <label> <out.json> [case name prefix to run, default all]"""
import json, os, random, re, string, sys, time, uuid

import httpx

PORT, LABEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
BASE = f"http://127.0.0.1:{PORT}"
D = f"/tmp/lit11195-qa-{LABEL}"
admin = httpx.Client(base_url=BASE, headers={"Authorization": "Bearer <redacted>"}, timeout=120)
NL = {"no-log": True}
HDR = {"x-litellm-enable-message-redaction": "true"}
REDACTED = "redacted-by-litellm"
CASES = [
    ("ocr_fail_nolog", "ocr_fail", NL, {}), ("ocr_fail_plain", "ocr_fail", {}, {}), ("ocr_fail_header_redaction", "ocr_fail", {}, HDR),
    ("gemini_nolog", "gemini", NL, {}), ("gemini_plain", "gemini", {}, {}), ("gemini_header_redaction", "gemini", {}, HDR),
    ("gemini_snake_system_nolog", "gemini_snake", NL, {}), ("gemini_snake_system_plain", "gemini_snake", {}, {}),
    ("gemini_stream_nolog", "gemini_stream", NL, {}), ("gemini_stream_plain", "gemini_stream", {}, {}),
    ("native_nolog", "native", NL, {}), ("native_plain", "native", {}, {}), ("native_header_redaction", "native", {}, HDR),
    ("native_snake_system_nolog", "native_snake", NL, {}), ("native_snake_system_plain", "native_snake", {}, {}),
    ("native_stream_nolog", "native_stream", NL, {}), ("native_stream_plain", "native_stream", {}, {}),
    ("native_fail_nolog", "native_fail", NL, {}), ("native_fail_plain", "native_fail", {}, {}), ("native_fail_header_redaction", "native_fail", {}, HDR),
]
# gemini_* go to gpt-mini (openai/gpt-5.4-mini) through LiteLLM's generateContent adapter, native_* to gem-flash
# (gemini/gemini-2.5-flash-lite), which LiteLLM sends to Google's own generateContent API. native_fail goes to gem-badkey-<nolog|plain|header>,
# the same model with an invalid API key (one deployment per twin), so Google rejects it and the proxy writes a failure row.
MODEL_OF = {"gemini": "gpt-mini", "gemini_snake": "gpt-mini", "gemini_stream": "gpt-mini",
            "native": "gem-flash", "native_snake": "gem-flash", "native_stream": "gem-flash", "native_fail": "gem-badkey"}
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _shape_paths(obj, prefix="", out=None):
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
    for old, new in subs:
        if old:
            text = text.replace(old, new)
    text = re.sub(r'"(id|responseId|system_fingerprint|created)": ?("[^"]*"|\d+)', r'"\1": "<v>"', text)
    text = _UUID.sub("<uuid>", text)
    return re.sub(r"\d+(\.\d+)?(e-?\d+)?", "N", text)


def client_record(status, headers, bodies, subs):
    shape = set()
    for b in bodies:
        try:
            _shape_paths(json.loads(b), "", shape)
        except ValueError:
            pass
    return {"status": status, "headers": {k.lower(): _norm(v, subs) for k, v in sorted(headers.items()) if k.lower().startswith("x-litellm")},
            "body_shape": sorted(shape), "body_norm": _norm("\n".join(bodies), subs)[:4000]}


def code():
    return "RQ" + "".join(random.choice(string.ascii_uppercase) for _ in range(12))


def send(kind, key, p, s, u, extra, headers):
    subs = ((p, "<p>"), (s, "<s>"), (u, "<u>"), (u.lower(), "<u>"))
    if kind == "ocr_fail":
        body = {"model": "ocr", "document": {"type": "document_url", "document_url": f"https://docs.example.com/{p}/{u}/FAIL400.pdf"}, **extra}
        r = httpx.post(f"{BASE}/v1/ocr", json=body, headers={"Authorization": f"Bearer {key}", **headers}, timeout=120)
        return r.status_code, r.headers.get("x-litellm-call-id"), r.text[:400], client_record(r.status_code, dict(r.headers), [r.text], subs)
    model = MODEL_OF[kind]
    if kind == "native_fail":  # one deployment per twin, so a cooled-down deployment never answers for the next twin
        model = f"{model}-{'nolog' if extra else 'header' if headers else 'plain'}"
    system_key = "system_instruction" if kind.endswith("_snake") else "systemInstruction"
    body = {"contents": [{"role": "user", "parts": [{"text": f"ref {p}. Reply with only this code written in lowercase letters: {u}"}]}],
            system_key: {"parts": [{"text": f"sys {s}. You answer with the code only."}]}, **extra}
    hdrs = {"x-goog-api-key": key, **headers}
    if kind.endswith("_stream"):
        with httpx.stream("POST", f"{BASE}/v1beta/models/{model}:streamGenerateContent", params={"alt": "sse"}, json=body, headers=hdrs, timeout=120) as r:
            lines = [line[5:].strip() for line in r.iter_lines() if line.startswith("data:")]
            texts = []
            for line in lines:
                try:
                    for cand in json.loads(line).get("candidates") or []:
                        texts += [part.get("text") or "" for part in (cand.get("content") or {}).get("parts") or []]
                except ValueError:
                    pass
            return r.status_code, r.headers.get("x-litellm-call-id"), "".join(texts) or "\n".join(lines)[:400], client_record(r.status_code, dict(r.headers), lines, subs)
    r = httpx.post(f"{BASE}/v1beta/models/{model}:generateContent", json=body, headers=hdrs, timeout=120)
    try:
        answer = "".join(part.get("text") or "" for part in r.json()["candidates"][0]["content"]["parts"])
    except (ValueError, KeyError, IndexError, TypeError):
        answer = r.text[:400]
    return r.status_code, r.headers.get("x-litellm-call-id"), answer, client_record(r.status_code, dict(r.headers), [r.text], subs)


runs = []
ONLY = sys.argv[4] if len(sys.argv) > 4 else ""
for case, kind, extra, headers in [c for c in CASES if c[0].startswith(ONLY)]:
    alias = f"qa-fg-{LABEL}-{case}-{uuid.uuid4().hex[:6]}"
    key = admin.post("/key/generate", json={"key_alias": alias}).json()["key"]
    p, s, u = "pm" + uuid.uuid4().hex, "pm" + uuid.uuid4().hex, code()
    status, call_id, answer, client = send(kind, key, p, s, u, extra, headers)
    runs.append({"case": case, "kind": kind, "model": MODEL_OF.get(kind), "alias": alias, "key": key, "p": p, "s": s, "u": u.lower(), "status": status, "call_id": call_id, "answer": answer,
                 "answer_ok": status >= 400 if kind.endswith("_fail") else u.lower() in (answer or ""), "client": client})
    print(f"[{case}] {json.dumps({k: v for k, v in runs[-1].items() if k not in ('client', 'key')})}", flush=True)
time.sleep(30)


def read(name):
    path = f"{D}/{name}"
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


cb, hook = read("custom_cb.jsonl"), read("hook_cb.jsonl")
sink = [e for line in read("sink.jsonl") for b in [line["body"]] if b.startswith("[") for e in json.loads(b)]
traces = [json.dumps(t) for t in httpx.get("http://127.0.0.1:21196/api/traces", params={"service": f"lit11195-qa-{LABEL}", "limit": 1000, "lookback": "1h"}, timeout=60).json().get("data") or []]


def fields_with(records, marker):
    return sorted({f for x in records for f, ms in x["prompt_in"].items() if marker in ms})


for r in runs:
    # The generateContent adapter logs the inner chat call under its own call id, so the case key's alias also matches.
    def mine(records):
        return [x for x in records if (r["call_id"] and x["call_id"] == r["call_id"]) or x.get("key_alias") == r["alias"]]
    cb_mine, hook_mine = mine(cb), mine(hook)
    sink_mine = [e for e in sink if (r["call_id"] and e.get("litellm_call_id") == r["call_id"]) or r["alias"] in json.dumps(e.get("metadata") or {})]
    r["events"] = len(cb_mine)
    r["kinds"] = [x["kind"] for x in cb_mine]
    r["cb_fields_with_prompt"] = fields_with(cb_mine, r["p"])
    r["cb_fields_with_system"] = fields_with(cb_mine, r["s"])
    r["cb_marker_paths"] = sorted({path for x in cb_mine for path in x["prompt_paths"]})
    r["cb_stored_body_fields"] = [x.get("stored_body_fields") for x in cb_mine]
    r["cb_top_level_fields"] = [x.get("top_level_fields") for x in cb_mine]
    r["hook_events"] = len(hook_mine)
    r["hook_fields_with_prompt"] = fields_with(hook_mine, r["p"])
    r["hook_fields_with_system"] = fields_with(hook_mine, r["s"])
    r["hook_marker_paths"] = sorted({path for x in hook_mine for path in x["prompt_paths"]})
    r["hook_stored_body_fields"] = [x.get("stored_body_fields") for x in hook_mine]
    sblob = json.dumps(sink_mine)
    r["sink_events"] = len(sink_mine)
    r["sink_prompt"], r["sink_system"] = r["p"] in sblob, r["s"] in sblob
    rows = admin.get("/spend/logs", params={"request_id": r["call_id"]}).json() if r["call_id"] else []
    rows = rows if isinstance(rows, list) else []
    if not rows:  # no call id on the client: read the case key's rows
        rows = admin.get("/spend/logs", params={"api_key": r["key"]}).json()
        rows = rows if isinstance(rows, list) else []
        r["spend_rows_found_by"] = "key"
    r["spend_rows"] = len(rows)
    r["spend_status"] = [row.get("status") for row in rows]
    r["spend_prompt_columns"] = sorted({c for row in rows for c, v in row.items() if r["p"] in json.dumps(v, default=str)})
    r["spend_system_columns"] = sorted({c for row in rows for c, v in row.items() if r["s"] in json.dumps(v, default=str)})
    r["spend_stored_body"] = [{k: (v if v is None or v == REDACTED else f"<{type(v).__name__}, holds {'prompt' if r['p'] in json.dumps(v) else ''}{' system' if r['s'] in json.dumps(v) else ''}>")
                               for k in ("document", "contents", "systemInstruction", "system_instruction") if (v := (row.get("proxy_server_request") or {}).get(k)) is not None}
                              for row in rows if isinstance(row.get("proxy_server_request"), dict)]
    r["spend_no_log"] = sorted({str((row.get("proxy_server_request") or {}).get("no-log")) for row in rows if isinstance(row.get("proxy_server_request"), dict)})
    jaeger = "".join(t for t in traces if r["call_id"] and r["call_id"] in t)
    r["trace"], r["trace_prompt"], r["trace_system"] = bool(jaeger), r["p"] in jaeger, r["s"] in jaeger
json.dump({"runs": runs, "records": [x for x in cb + hook if any(x["call_id"] == r["call_id"] or x.get("key_alias") == r["alias"] for r in runs)]}, open(OUT, "w"), indent=1, default=str)
for title, cols in (
    ("Client and admin callback", ["case", "status", "answer_ok", "events", "kinds", "cb_fields_with_prompt", "cb_fields_with_system", "cb_marker_paths"]),
    ("Stored request body in the callback", ["case", "cb_stored_body_fields", "cb_top_level_fields"]),
    ("Admin callback async_logging_hook", ["case", "hook_events", "hook_fields_with_prompt", "hook_fields_with_system", "hook_marker_paths", "hook_stored_body_fields"]),
    ("Spend row (what the Logs page shows) and other admin surfaces", ["case", "spend_rows", "spend_status", "spend_prompt_columns", "spend_system_columns", "spend_stored_body",
                                                                        "spend_no_log", "sink_events", "sink_prompt", "sink_system", "trace", "trace_prompt", "trace_system"]),
):
    print(f"## {title}")
    print(" | ".join(cols))
    for r in runs:
        print(" | ".join(str(r.get(c)) for c in cols))
