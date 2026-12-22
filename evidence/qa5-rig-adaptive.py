"""Adaptive router case: a developer's three-turn conversation with the adaptive router model `adaptive`, sent with a
session id (x-litellm-session-id) and "no-log": true, then the same conversation without no-log. Around each
conversation the admin reads GET /adaptive_router/state, the router's live learned scores.

The router keeps its learned scores in each worker's memory, so each conversation and its two state reads go over one
kept-alive HTTP connection (one worker). Each request prints the client's local port to show that.
Usage: adaptive.py <run name> <port>
"""

import json
import os
import sys
import time
import uuid

import httpx
import openai

S = "/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa5r"
MK = open(f"{S}/sec/mk").read().strip()
name, port = sys.argv[1], sys.argv[2]
BASE = f"http://127.0.0.1:{port}"
TURNS = (
    "Name one planet in our solar system. Reply with one word.",
    "Now name a color. Reply with one word.",
    "Thanks, that's perfect. Now name an ocean on Earth. Reply with one word.",
)


def local_port(response):
    stream = response.extensions.get("network_stream")
    addr = stream.get_extra_info("client_addr") if stream is not None else None
    return addr[1] if addr else None


def state(http):
    r = http.get(f"{BASE}/adaptive_router/state", headers={"Authorization": f"Bearer {MK}"})
    snap = r.json()["routers"][0]
    return local_port(r), snap


def show_state(label, conn_port, snap):
    cells = {f"{c['request_type']}/{c['model']}": [round(c["alpha"], 3), round(c["beta"], 3), c["samples"]]
             for c in snap["cells"] if c["samples"]}
    counters = {k: snap[k] for k in ("feedback_attributed_total", "response_signal_updates_total",
                                     "cross_model_feedback_total", "feedback_without_context_total")}
    print(f"  {label} [local port {conn_port}] cells with samples (alpha, beta, samples): {json.dumps(cells)}")
    print(f"  {label} [local port {conn_port}] counters: {json.dumps(counters)}")
    return cells, counters


def conversation(variant):
    key = httpx.post(f"{BASE}/key/generate", headers={"Authorization": f"Bearer {MK}"},
                     json={"key_alias": f"adaptive-{variant}-{name}"}, timeout=120).json()["key"]
    session = f"qa5-{variant}-{uuid.uuid4().hex[:10]}"
    http = httpx.Client(timeout=120, limits=httpx.Limits(max_connections=1, max_keepalive_connections=1))
    client = openai.OpenAI(base_url=f"{BASE}/v1", api_key=key, http_client=http, max_retries=0)
    print(f"## {variant}: session {session}")
    p0, before = state(http)
    cells0, counters0 = show_state("state before", p0, before)
    history, call_ids = [], []
    for turn, question in enumerate(TURNS, start=1):
        history.append({"role": "user", "content": question})
        body = {"model": "adaptive", "messages": list(history), **({"no-log": True} if variant == "no-log" else {})}
        headers = {"x-litellm-session-id": session}
        print(f"$ POST {BASE}/v1/chat/completions  headers={json.dumps(headers)}  body={json.dumps(body)}")
        extra = {k: v for k, v in body.items() if k not in ("model", "messages")}
        raw = client.chat.completions.with_raw_response.create(
            model=body["model"], messages=body["messages"], extra_headers=headers, extra_body=extra or None)
        answer = raw.parse().choices[0].message.content
        call_ids.append(raw.headers.get("x-litellm-call-id"))
        print(f"  HTTP {raw.status_code} [local port {local_port(raw.http_response)}] "
              f"x-litellm-adaptive-router-model={raw.headers.get('x-litellm-adaptive-router-model')} "
              f"x-litellm-call-id={raw.headers.get('x-litellm-call-id')} answer={answer!r}")
        history.append({"role": "assistant", "content": answer})
    # The router records a turn after the response is sent; read the state on the same connection until it settles.
    last, settled = None, 0
    for poll in range(20):
        time.sleep(1)
        p1, after = state(http)
        snapshot = json.dumps([after["cells"], after["feedback_attributed_total"], after["response_signal_updates_total"]])
        settled = settled + 1 if snapshot == last else 0
        last = snapshot
        if settled >= 4 and poll >= 8:
            break
    cells1, counters1 = show_state("state after", p1, after)
    changed = {k: {"before": cells0.get(k), "after": v} for k, v in cells1.items() if cells0.get(k) != v}
    delta = {k: counters1[k] - counters0[k] for k in counters0}
    print(f"  learned from this conversation: cells changed {json.dumps(changed)}; counter deltas {json.dumps(delta)}")
    http.close()
    return {"variant": variant, "session": session, "call_ids": call_ids, "changed_cells": changed, "counter_deltas": delta}


results = [conversation("no-log"), conversation("plain")]
os.makedirs("/Users/yucheng/rigs/lit11195/stamp/qa5/rig/out", exist_ok=True)
with open(f"/Users/yucheng/rigs/lit11195/stamp/qa5/rig/out/adaptive-{name}.json", "w") as f:
    json.dump(results, f, indent=1)
