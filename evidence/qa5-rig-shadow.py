"""Silent model shadow cases: a developer's /v1/responses and /v1/messages requests to a model group that has a
`silent_model`, then every admin surface for both the primary call and its shadow.

Usage: shadow.py <name> <port> [case ...]
Each case mints its own key, so /spend/logs?api_key=<key> returns the primary's row and the shadow's row. Surfaces
read: /spend/logs, /metrics, /key/info, Jaeger, Langfuse, the admin's own callback file, and (legacy proxy) the S3
bucket the legacy s3 callback writes to.
"""

import base64
import json
import os
import re
import subprocess
import sys
import time
import uuid

import anthropic
import httpx
import openai

S = "/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa5r"
RIG = "/Users/yucheng/rigs/lit11195/stamp/qa5/rig"
SEC = f"{S}/sec"
RUN = f"{S}/run"
MK = open(os.path.join(SEC, "mk")).read().strip()
LF = dict(line.strip().split("=", 1) for line in open(os.path.join(SEC, "lf.env")) if "=" in line)
JAEGER = "http://127.0.0.1:25404"
LANGFUSE = "http://127.0.0.1:25405"
REDACTED = "redacted-by-litellm"
CLIENT_PY = "/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa3r/clientvenv/bin/python"

name, port = sys.argv[1], sys.argv[2]
only = set(sys.argv[3:])
BASE = f"http://127.0.0.1:{port}"
ADMIN = {"Authorization": f"Bearer {MK}"}
NOLOG = {"no-log": True}
HEADER = {"x-litellm-enable-message-redaction": "true"}


def marker():
    return "pm" + uuid.uuid4().hex[:16]


def mint_key(alias):
    r = httpx.post(f"{BASE}/key/generate", headers=ADMIN, json={"key_alias": alias}, timeout=180)
    r.raise_for_status()
    return r.json()["key"]


def resp_tool(tool):
    return {"type": "function", "name": tool, "description": "Look up a lighthouse by name.",
            "parameters": {"type": "object", "properties": {"name": {"type": "string"}}}}


def msg_tool(tool):
    return {"name": tool, "description": "Look up a lighthouse by name.",
            "input_schema": {"type": "object", "properties": {"name": {"type": "string"}}}}


def responses(key, m, extra=None, headers=None, stream=False, model="resp-primary"):
    client = openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=120)
    kw = dict(model=model, instructions=f"Answer plainly in one sentence. ins {m['ins']}",
              input=f"Write one short sentence about a lighthouse at night. ref {m['prompt']}",
              tools=[resp_tool(m["tool"])], extra_body=extra, extra_headers=headers)
    if not stream:
        raw = client.responses.with_raw_response.create(**kw)
        return raw.status_code, raw.headers.get("x-litellm-call-id"), raw.parse().output_text
    with client.responses.with_streaming_response.create(stream=True, **kw) as resp:
        text = ""
        for event in resp.parse():
            if event.type == "response.output_text.delta":
                text += event.delta
        return resp.status_code, resp.headers.get("x-litellm-call-id"), text


def messages(key, m, extra=None, headers=None, stream=False, model="msg-primary"):
    client = anthropic.Anthropic(base_url=BASE, api_key=key, max_retries=0, timeout=120)
    kw = dict(model=model, max_tokens=200, system=f"Answer plainly in one sentence. sys {m['ins']}",
              messages=[{"role": "user", "content": f"Write one short sentence about a lighthouse at night. ref {m['prompt']}"}],
              tools=[msg_tool(m["tool"])], extra_body=extra, extra_headers=headers)
    if not stream:
        raw = client.messages.with_raw_response.create(**kw)
        msg = raw.parse()
        return raw.status_code, raw.headers.get("x-litellm-call-id"), "".join(
            b.text for b in msg.content if getattr(b, "type", "") == "text")
    with client.messages.with_streaming_response.create(stream=True, **kw) as resp:
        text = ""
        for event in resp.parse():
            if event.type == "content_block_delta" and getattr(event.delta, "text", None):
                text += event.delta.text
        return resp.status_code, resp.headers.get("x-litellm-call-id"), text


CASES = [
    ("resp-nolog", "/v1/responses, no-log, shadow on resp-shadow", lambda k, m: responses(k, m, NOLOG)),
    ("resp-plain", "/v1/responses, plain", lambda k, m: responses(k, m)),
    ("resp-header", "/v1/responses, x-litellm-enable-message-redaction: true", lambda k, m: responses(k, m, None, HEADER)),
    ("resp-stream-nolog", "/v1/responses streamed, no-log", lambda k, m: responses(k, m, NOLOG, stream=True)),
    ("msg-nolog", "/v1/messages, no-log, shadow on msg-shadow", lambda k, m: messages(k, m, NOLOG)),
    ("msg-plain", "/v1/messages, plain", lambda k, m: messages(k, m)),
    ("msg-header", "/v1/messages, x-litellm-enable-message-redaction: true", lambda k, m: messages(k, m, None, HEADER)),
    ("msg-stream-nolog", "/v1/messages streamed (Anthropic SDK), no-log", lambda k, m: messages(k, m, NOLOG, stream=True)),
    ("msg-xshadow-nolog", "/v1/messages on Anthropic, no-log, shadow on an OpenAI model",
     lambda k, m: messages(k, m, NOLOG, model="msg-xprimary")),
    ("resp-badshadow-nolog", "/v1/responses, no-log, the shadow's provider rejects its key (401)",
     lambda k, m: responses(k, m, NOLOG, model="resp-badshadow")),
]


def prometheus():
    text = httpx.get(f"{BASE}/metrics/", headers=ADMIN, timeout=60, follow_redirects=True).text
    out = {}
    for line in text.splitlines():
        mm = re.match(r'^(litellm_[a-z_]+_total)\{(.*)\}\s+([0-9.eE+-]+)$', line)
        if not mm:
            continue
        alias = re.search(r'api_key_alias="([^"]*)"', mm.group(2))
        model = re.search(r'requested_model="([^"]*)"', mm.group(2)) or re.search(r'model_group="([^"]*)"', mm.group(2))
        if alias:
            k = (alias.group(1), model.group(1) if model else "", mm.group(1))
            out[k] = out.get(k, 0.0) + float(mm.group(3))
    return out


def jaeger_traces(service):
    r = httpx.get(f"{JAEGER}/api/traces", params={"service": service, "limit": 3000, "lookback": "2h"}, timeout=120)
    return r.json().get("data") or []


def langfuse_observations():
    auth = base64.b64encode(f"{LF['LF_PK']}:{LF['LF_SK']}".encode()).decode()
    obs, page = [], 1
    while True:
        r = httpx.get(f"{LANGFUSE}/api/public/observations", params={"limit": 100, "page": page},
                      headers={"Authorization": f"Basic {auth}"}, timeout=60)
        data = r.json()
        obs.extend(data.get("data") or [])
        if page >= (data.get("meta") or {}).get("totalPages", 1):
            return obs
        page += 1


def s3_objects(prefix):
    listing = subprocess.run(
        [CLIENT_PY, "-I", "-c",
         "import boto3, json, sys\n"
         "s3 = boto3.client('s3', endpoint_url='http://127.0.0.1:25206', aws_access_key_id='qa4x58679',"
         " aws_secret_access_key=open(sys.argv[1]).read().strip(), region_name='us-east-1')\n"
         "out = {}\n"
         "for page in s3.get_paginator('list_objects_v2').paginate(Bucket='qa4x58679-logs', Prefix=sys.argv[2]):\n"
         "    for o in page.get('Contents', []):\n"
         "        out[o['Key']] = s3.get_object(Bucket='qa4x58679-logs', Key=o['Key'])['Body'].read().decode('utf-8', 'replace')\n"
         "print(json.dumps(out))",
         os.path.join(SEC, "s3pw"), prefix],
        capture_output=True, text=True, timeout=300)
    return json.loads(listing.stdout or "{}")


def needles_in(blob, m, answer):
    return {"prompt": m["prompt"] in blob, "ins": m["ins"] in blob, "tool": m["tool"] in blob,
            "answer": bool(answer) and answer in blob}


def main():
    results = []
    for case_id, label, fn in CASES:
        if only and case_id not in only:
            continue
        alias = f"S{os.environ.get('QA_TAG', '')}-{case_id}"
        key = mint_key(alias)
        m = {"prompt": marker(), "ins": marker(), "tool": f"qa_tool_{uuid.uuid4().hex[:8]}"}
        t0 = time.time()
        try:
            status, call_id, answer = fn(key, m)
            err = None
        except Exception as e:  # noqa: BLE001
            status, call_id, answer, err = getattr(e, "status_code", None), None, "", f"{type(e).__name__}: {str(e)[:200]}"
        results.append({"case": case_id, "label": label, "alias": alias, "key": key, "marks": m, "status": status,
                        "call_id": call_id, "answer": answer or "", "err": err, "secs": round(time.time() - t0, 2)})
        print(f"{name} {case_id}: status={status} call_id={call_id} answer={(answer or '')[:60]!r} err={err}", flush=True)
    time.sleep(45)
    prom = prometheus()
    traces = jaeger_traces(f"qa5-{name}")
    obs = langfuse_observations()
    cbdir = os.path.join(RUN, name, "cb")
    events = [json.loads(line) for line in open(os.path.join(cbdir, "events.jsonl"))] if os.path.exists(
        os.path.join(cbdir, "events.jsonl")) else []
    s3 = s3_objects(name) if name.startswith(("l-", "v-")) else {}
    all_traces_blob = json.dumps(traces)
    all_obs_blob = json.dumps(obs)
    for r in results:
        m = r["marks"]
        runs = sorted(re.findall(r"[A-Za-z0-9 ]{12,}", r["answer"] or ""), key=len, reverse=True)
        ans = runs[0].strip()[:30] if runs else ""
        rows = httpx.get(f"{BASE}/spend/logs", params={"api_key": r["key"]}, headers=ADMIN, timeout=180).json()
        rows = rows if isinstance(rows, list) else []
        by_role = {}
        for row in rows:
            md = row.get("metadata") or {}
            role = "shadow" if md.get("is_silent_experiment") else "primary"
            by_role.setdefault(role, []).append(row)
        r["spend_rows"] = {
            role: [{
                "request_id": row.get("request_id"),
                "model_group": row.get("model_group"),
                "is_silent_experiment": (row.get("metadata") or {}).get("is_silent_experiment"),
                "status": row.get("status"),
                "spend": row.get("spend"),
                "prompt_tokens": row.get("prompt_tokens"),
                "completion_tokens": row.get("completion_tokens"),
                "messages": str(row.get("messages"))[:90],
                "response": str(row.get("response"))[:90],
                "proxy_server_request": str(row.get("proxy_server_request"))[:90],
                "needles": needles_in(json.dumps(row), m, ans),
                "redacted_marker_in_row": REDACTED in json.dumps(row),
            } for row in rs] for role, rs in by_role.items()}
        call_ids = ({row.get("request_id") for row in rows} | ({r["call_id"]} if r["call_id"] else set())
                    | {e.get("call_id") for e in events if e.get("key_alias") == r["alias"]})
        call_ids.discard(None)
        r["call_ids"] = sorted(call_ids)
        mine_traces = [t for t in traces if any(str(tag.get("value")) in call_ids for s in t["spans"]
                                                for tag in s.get("tags", []))]
        r["jaeger"] = [{
            "span_names": sorted({s["operationName"] for s in t["spans"]}),
            "usage": sorted({f"{tag['key']}={tag['value']}" for s in t["spans"] for tag in s["tags"]
                             if tag["key"] in ("gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens",
                                               "llm.usage.prompt_tokens", "llm.usage.completion_tokens")}),
            "model_groups": sorted({str(tag["value"]) for s in t["spans"] for tag in s["tags"]
                                    if tag["key"] in ("litellm.model_group", "metadata.model_group", "gen_ai.request.model")}),
            "needles": needles_in(json.dumps(t), m, ans),
        } for t in mine_traces]
        r["jaeger_service_needles"] = needles_in(all_traces_blob, m, ans)
        # One Langfuse project serves every leg and the legs reuse key aliases, so match by this leg's call ids.
        mine_obs = [o for o in obs if (o.get("metadata") or {}).get("litellm_call_id") in call_ids]
        r["langfuse"] = [{
            "name": o.get("name"),
            "call_id": (o.get("metadata") or {}).get("litellm_call_id"),
            "model": o.get("model"),
            "input": str(o.get("input"))[:100],
            "output": str(o.get("output"))[:100],
            "usage": o.get("usageDetails"),
            "cost": o.get("calculatedTotalCost"),
            "level": o.get("level"),
            "needles": needles_in(json.dumps(o), m, ans),
        } for o in mine_obs]
        r["langfuse_project_needles"] = {**needles_in(all_obs_blob, m, ""), "answer": None}
        r["prometheus"] = {f"{model}|{metric}": v for (alias, model, metric), v in prom.items()
                           if alias == r["alias"] and metric in (
                               "litellm_requests_metric_total", "litellm_spend_metric_total",
                               "litellm_total_tokens_metric_total", "litellm_llm_api_failed_requests_metric_total",
                               "litellm_proxy_total_requests_metric_total")}
        mine_ev = [e for e in events if e.get("key_alias") == r["alias"] or e.get("call_id") in call_ids]
        dumps = "".join(open(os.path.join(cbdir, f)).read() for f in os.listdir(cbdir)
                        if any(f.startswith(c) for c in call_ids)) if os.path.isdir(cbdir) else ""
        r["callback"] = {
            "events": [{"event": e["event"], "model_group": e.get("model_group"),
                        "is_silent": e.get("is_silent_experiment"), "prompt_tokens": e.get("prompt_tokens"),
                        "cost": e.get("response_cost"), "slo_messages": (e.get("slo_messages") or "")[:70],
                        "slo_response": (e.get("slo_response") or "")[:70], "prompt_marks": e.get("prompt_marks")}
                       for e in mine_ev],
            "needles": needles_in(dumps, m, ans),
        }
        key_info = httpx.get(f"{BASE}/key/info", params={"key": r["key"]}, headers=ADMIN, timeout=180).json()
        r["key_spend"] = (key_info.get("info") or {}).get("spend")
        if s3:
            r["s3"] = {"objects": sum(1 for v in s3.values() if any(c in v for c in call_ids)),
                       "redacted_objects": sum(1 for v in s3.values() if any(c in v for c in call_ids) and REDACTED in v),
                       "needles": needles_in("".join(v for v in s3.values() if any(c in v for c in call_ids)), m, ans)}
        r["answer_needle"] = ans
        del r["key"]
    os.makedirs(os.path.join(RIG, "out"), exist_ok=True)
    with open(os.path.join(RIG, "out", f"{name}-S{os.environ.get('QA_TAG', '')}.json"), "w") as f:
        json.dump(results, f, indent=1, default=str)
    for r in results:
        print(json.dumps({k: r[k] for k in ("case", "status", "err", "call_ids", "spend_rows", "prometheus", "jaeger",
                                            "jaeger_service_needles", "langfuse", "langfuse_project_needles",
                                            "callback", "key_spend") + (("s3",) if "s3" in r else ())},
                         default=str))


main()
