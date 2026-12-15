"""QA driver: real proxy, real providers, spans read back from Jaeger."""
import concurrent.futures, json, os, sys, time, uuid
import httpx

PROXY, JAEGER, SERVICE, MODE, SIDE = sys.argv[1:6]
MASTER = os.environ["LITELLM_MASTER_KEY"]
client = httpx.Client(timeout=180, limits=httpx.Limits(max_connections=100))
def log(*a): print(*a, file=sys.stderr, flush=True)
def admin(path, body):
    r = client.post(PROXY + path, json=body, headers={"Authorization": f"Bearer {MASTER}"}); r.raise_for_status(); return r.json()

team = admin("/team/new", {"team_alias": "qa-" + uuid.uuid4().hex[:6], "metadata": {"spend_logs_metadata": {"team_tag": "from-team"}}})
tkey = admin("/key/generate", {"team_id": team["team_id"], "metadata": {"spend_logs_metadata": {"key_tag": "from-key"}}})["key"]
pkey = admin("/key/generate", {})["key"]
T = lambda p="tag": f"{p}-{uuid.uuid4().hex[:8]}"

def body(endpoint, model, stream):
    if endpoint == "/v1/responses": return {"model": model, "input": "Say ok", "stream": stream, "max_output_tokens": 16}
    if endpoint == "/v1/embeddings": return {"model": model, "input": "hello"}
    msgs = [{"role": "user", "content": "Say ok"}]
    if endpoint == "/v1/messages": return {"model": model, "max_tokens": 600, "messages": msgs, "stream": stream}
    return {"model": model, "messages": msgs, "stream": stream, "max_tokens": 16}

def send(name, endpoint, model, tag, *, stream=False, guardrails=(), key=None, via="auto", abort=False, slm="default", extra=None, raw_header=None, auth="bearer"):
    trace = uuid.uuid4().hex
    if slm == "default": slm = {"caller_tag": tag, "caller_private": "unlisted"}
    in_body = (endpoint in ("/v1/chat/completions", "/v1/embeddings")) if via == "auto" else via == "body"
    payload = body(endpoint, model, stream)
    if in_body: payload["metadata"] = {"spend_logs_metadata": slm}
    if guardrails: payload["guardrails"] = list(guardrails)
    if extra: payload.update(extra)
    headers = {"traceparent": f"00-{trace}-{uuid.uuid4().hex[:16]}-01"}
    if auth == "bearer": headers["Authorization"] = f"Bearer {key or pkey}"
    elif auth == "x-api-key": headers["x-api-key"] = key or pkey
    if raw_header is not None: headers["x-litellm-spend-logs-metadata"] = raw_header
    elif not in_body: headers["x-litellm-spend-logs-metadata"] = json.dumps(slm)
    if endpoint == "/v1/messages": headers["anthropic-version"] = "2023-06-01"
    text, rh, t0 = "", {}, time.time()
    try:
        with client.stream("POST", PROXY + endpoint, json=payload, headers=headers) as r:
            status, rh = r.status_code, dict(r.headers)
            for chunk in r.iter_text():
                text += chunk
                if abort: break
    except httpx.HTTPError as e:
        status, text = -1, repr(e)
    return {"name": name, "endpoint": endpoint, "stream": stream, "tag": tag, "trace": trace, "status": status, "elapsed": round(time.time() - t0, 3),
            "applied": rh.get("x-litellm-applied-guardrails", ""), "call_id": rh.get("x-litellm-call-id", ""),
            "resp_headers": sorted(rh), "body": text[:300], "body_len": len(text)}

def spans_of(trace, tries=40):
    for _ in range(tries):
        r = client.get(f"{JAEGER}/api/traces/{trace}")
        if r.status_code == 200:
            spans = r.json()["data"][0]["spans"]
            if any(t["key"] == "span.kind" and t["value"] == "server" for s in spans for t in s["tags"]):
                time.sleep(4)
                return client.get(f"{JAEGER}/api/traces/{trace}").json()["data"][0]["spans"]
        time.sleep(1)
    return []
tags = lambda s: {t["key"]: t["value"] for t in s["tags"]}

def analyse(res):
    spans = spans_of(res["trace"])
    server = [s for s in spans if tags(s).get("span.kind") == "server"]
    res["server_spans"] = len(server)
    res["stamped"] = [{k: (v if len(str(v)) < 60 else f"{str(v)[:12]}...({len(str(v))} chars)") for k, v in tags(s).items() if "spend_logs_metadata" in k} for s in server]
    res["stamped_elsewhere"] = sorted({s["operationName"] for s in spans if tags(s).get("span.kind") != "server" and any("spend_logs_metadata" in k for k in tags(s))})
    res["leaked"] = sorted({s["operationName"] for s in spans if any(m in json.dumps(tags(s)) for m in ("private:", "unlisted", "forged", "badkey-"))})
    res["server_status"] = [tags(s).get("http.status_code", tags(s).get("http.response.status_code")) for s in server]
    res["shape"] = sorted((s["operationName"], tags(s).get("span.kind", ""), tuple(sorted(k for k in tags(s) if not k.startswith("otel.")))) for s in spans)
    return res

def show(res):
    log(f"{res['name']:<46} status={res['status']:<4} srv={res.get('server_spans')} applied={res['applied']:<48} stamped={json.dumps(res.get('stamped'))} elsewhere={res.get('stamped_elsewhere')} leaked={res.get('leaked')}" + (f" body={res['body'][:160]!r}" if res['status'] not in (200,) else ""))

def burst(n, conc):
    kinds = [("/v1/chat/completions", False, "tag"), ("/v1/chat/completions", True, "tag"), ("/v1/responses", False, "tag"), ("/v1/chat/completions", False, "block"), ("/v1/responses", True, "tag"), ("/v1/chat/completions", False, "badkey")]
    def one(i):
        ep, stream, p = kinds[i % len(kinds)]
        return send(f"burst {i} {ep.rsplit('/',1)[-1]} {'stream' if stream else 'sync'} {p}", ep, "gpt-real", f"{p}-b{i}-{uuid.uuid4().hex[:6]}", stream=stream, key=("sk-not-a-real-key" if p == "badkey" else None))
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(conc) as pool: out = list(pool.map(one, range(n)))
    return out, time.time() - t0

def pct(xs, p): xs = sorted(xs); return xs[min(len(xs) - 1, int(len(xs) * p))]

POOL = concurrent.futures.ThreadPoolExecutor(16)
if MODE == "chaos":
    short = [send("chaos chat sync", "/v1/chat/completions", "gpt-real", T()), send("chaos chat stream", "/v1/chat/completions", "gpt-real", T(), stream=True),
             send("chaos chat blocked", "/v1/chat/completions", "gpt-real", T("block")), send("chaos responses sync post", "/v1/responses", "gpt-real", T(), guardrails=("post-call-decision-guardrail",)),
             send("chaos provider failure", "/v1/chat/completions", "gpt-broken", T())]
    for r in short: show(r)
    b, wall = burst(150, 30)
    el = [r["elapsed"] for r in b]
    from collections import Counter
    log(f"chaos burst: n={len(b)} wall={wall:.1f}s statuses={dict(Counter(r['status'] for r in b))} p50={pct(el,.5)} p95={pct(el,.95)} max={max(el)}")
    json.dump(short + b, sys.stdout, indent=1, default=list); sys.exit(0)

# warm-up (discarded)
for _ in range(4):
    for k in (pkey, tkey):
        send("warm", "/v1/chat/completions", "gpt-real", T("warm"), key=k); send("warm", "/v1/responses", "gpt-real", T("warm"), key=k)
log("warm-up done")

G = ("post-call-decision-guardrail",)
C = "/v1/chat/completions"; R = "/v1/responses"; M = "/v1/messages"
A = [
 ("chat sync post-call guardrail", C, "gpt-real", T(), dict(guardrails=G)),
 ("chat blocked", C, "gpt-real", T("block"), {}),
 ("chat stream allow", C, "gpt-real", T(), dict(stream=True)),
 ("responses sync post-call guardrail", R, "gpt-real", T(), dict(guardrails=G)),
 ("responses stream allow", R, "gpt-real", T(), dict(stream=True)),
 ("messages(gemini) sync post-call guardrail", M, "msg-gemini", T(), dict(guardrails=G)),
 ("messages(gemini) stream allow", M, "msg-gemini", T(), dict(stream=True)),
 ("messages(gemini) stream post-call guardrail", M, "msg-gemini", T(), dict(stream=True, guardrails=G)),
 ("messages(gpt) sync allow", M, "msg-gpt", T(), {}),
 ("messages(gpt) stream allow", M, "msg-gpt", T(), dict(stream=True)),
 ("messages blocked", M, "msg-gemini", T("block"), {}),
 ("chat sync allow", C, "gpt-real", T(), {}),
 ("chat stream post-call guardrail", C, "gpt-real", T(), dict(stream=True, guardrails=G)),
 ("responses sync allow", R, "gpt-real", T(), {}),
 ("responses blocked", R, "gpt-real", T("block"), {}),
 ("responses stream post-call guardrail", R, "gpt-real", T(), dict(stream=True, guardrails=G)),
 ("responses key+team values", R, "gpt-real", T(), dict(key=tkey)),
 ("chat key+team values", C, "gpt-real", T(), dict(key=tkey)),
 ("chat key+team blocked", C, "gpt-real", T("block"), dict(key=tkey)),
 ("chat header-sent values", C, "gpt-real", T(), dict(via="header")),
 ("chat provider failure sync", C, "gpt-broken", T(), {}),
 ("chat provider failure stream", C, "gpt-broken", T(), dict(stream=True)),
 ("chat fallback to good deployment", C, "gpt-broken-fb", T(), {}),
 ("chat unknown model", C, "no-such-model", T(), {}),
 ("chat invalid api key 401", C, "gpt-real", T(), dict(key="sk-not-a-key")),
 ("chat stream client leaves early", C, "gpt-real", T(), dict(stream=True, abort=True)),
 ("embeddings sync", "/v1/embeddings", "embed-real", T(), {}),
 ("chat body has litellm_metadata and metadata", C, "gpt-real", T(), dict(extra={"litellm_metadata": {"note": "x"}})),
 ("passthrough /openai chat", "/openai/v1/chat/completions", "gpt-4o-mini", T(), dict(via="header")),
]
resA = [send(n, e, m, t, **kw) for n, e, m, t, kw in A]
list(POOL.map(analyse, resA))
for r in resA: show(r)

big = {f"k{i}": f"v{i}" for i in range(5000)}; big["caller_tag"] = "big-" + uuid.uuid4().hex[:6]
H = [
 ("slm is a string", "a-string"), ("slm is a list", ["l"]), ("slm is null", None), ("slm is an int", 7),
 ("value int", {"caller_tag": 7}), ("value bool", {"caller_tag": True}), ("value float", {"caller_tag": 1.5}), ("value null", {"caller_tag": None}),
 ("value list", {"caller_tag": ["a"]}), ("value dict", {"caller_tag": {"deep": "x"}}), ("value empty string", {"caller_tag": ""}),
 ("value 128 chars", {"caller_tag": "x" * 128}), ("value 129 chars", {"caller_tag": "y" * 129}), ("value unicode", {"caller_tag": "üñí-日本-🙂"}),
 ("caller literal dotted key", {"caller_tag": "dot", "gr_detail.rule": "caller-literal"}),
 ("caller presets guardrail key", {"caller_tag": "pre", "post_decision": "caller-forged"}),
 ("5000 keys", big),
]
resH = [send("shape: " + n, C, "gpt-real", "shape", slm=v) for n, v in H]
resH.append(send("shape: metadata is a JSON string", C, "gpt-real", "shape", via="none", extra={"metadata": json.dumps({"spend_logs_metadata": {"caller_tag": "from-json-string"}})}))
resH.append(send("shape: header invalid JSON", C, "gpt-real", "shape", via="none", raw_header="{not json"))
resH.append(send("shape: header JSON array", C, "gpt-real", "shape", via="none", raw_header='["a"]'))
resH.append(send("shape: header on responses, value int", R, "gpt-real", "shape", slm={"caller_tag": 9}))
list(POOL.map(analyse, resH))
for r in resH: show(r)


# cases for the two security fixes
def try_key(body, block=False):
    try:
        k = admin("/key/generate", body)["key"]
        if block: admin("/key/block", {"key": k})
        return k
    except Exception as e:
        log("KEY SETUP FAILED", body, block, repr(e)[:200]); return "sk-not-a-real-key"
bkey = try_key({}, block=True); ekey = try_key({"duration": "1s"}); nkey = try_key({"models": ["msg-gpt"]})
time.sleep(3)
NL = {"gr_detail": {"rule": "caller-nested"}, "gr_detail.rule": "forged"}
LN = {"gr_detail.rule": "forged", "gr_detail": {"rule": "caller-nested"}}
def d(order, t): return {"caller_tag": t, **order}
F = [
 ("fix: dotted literal only, body", C, "gpt-real", dict(slm=lambda t: {"caller_tag": t, "gr_detail.rule": "forged"}, via="body")),
 ("fix: dotted nested then literal, body", C, "gpt-real", dict(slm=lambda t: d(NL, t), via="body")),
 ("fix: dotted literal then nested, body", C, "gpt-real", dict(slm=lambda t: d(LN, t), via="body")),
 ("fix: dotted literal only, header", C, "gpt-real", dict(slm=lambda t: {"caller_tag": t, "gr_detail.rule": "forged"}, via="header")),
 ("fix: dotted nested then literal, header", C, "gpt-real", dict(slm=lambda t: d(NL, t), via="header")),
 ("fix: dotted literal then nested, header", C, "gpt-real", dict(slm=lambda t: d(LN, t), via="header")),
 ("fix: dotted nested then literal, responses header", R, "gpt-real", dict(slm=lambda t: d(NL, t), via="header")),
 ("fix: dotted nested then literal, messages(gemini) header", M, "msg-gemini", dict(slm=lambda t: d(NL, t), via="header")),
 ("fix: caller_detail sent nested", C, "gpt-real", dict(slm=lambda t: {"caller_tag": t, "caller_detail": {"rule": "nested-ok"}}, via="body")),
 ("fix: caller_detail sent as a dotted key", C, "gpt-real", dict(slm=lambda t: {"caller_tag": t, "caller_detail.rule": "forged-literal"}, via="body")),
 ("fix: bad key 401, body", C, "gpt-real", dict(key="sk-not-a-real-key", via="body", slm=lambda t: {"caller_tag": t, "gr_decision": "allow:forged"})),
 ("fix: bad key 401, header", C, "gpt-real", dict(key="sk-not-a-real-key", via="header", slm=lambda t: {"caller_tag": t, "gr_decision": "allow:forged"})),
 ("fix: bad key 401, responses header", R, "gpt-real", dict(key="sk-not-a-real-key", via="header", slm=lambda t: {"caller_tag": t, "gr_decision": "allow:forged"})),
 ("fix: bad x-api-key 401, messages header", M, "msg-gemini", dict(key="sk-not-a-real-key", auth="x-api-key", via="header", slm=lambda t: {"caller_tag": t, "gr_decision": "allow:forged"})),
 ("fix: no auth header 401, body", C, "gpt-real", dict(auth="none", via="body", slm=lambda t: {"caller_tag": t, "gr_decision": "allow:forged"})),
 ("fix: blocked key, body", C, "gpt-real", dict(key=bkey, via="body", slm=lambda t: {"caller_tag": t, "gr_decision": "allow:forged"})),
 ("fix: expired key, header", C, "gpt-real", dict(key=ekey, via="header", slm=lambda t: {"caller_tag": t, "gr_decision": "allow:forged"})),
 ("fix: key without model access, body", C, "gpt-real", dict(key=nkey, via="body", slm=lambda t: {"caller_tag": t, "gr_decision": "allow:forged"})),
]
def run_fix(n, e, m, kw):
    kw = dict(kw); t = T("badkey" if "key" in n and "401" in n or "blocked" in n or "expired" in n or "access" in n or "auth header" in n else "dot")
    kw["slm"] = kw["slm"](t)
    return send(n, e, m, t, **kw)
resF = [run_fix(n, e, m, kw) for n, e, m, kw in F]
list(POOL.map(analyse, resF))
for r in resF: show(r)

# what the spend log row holds for the same request, read through the API
time.sleep(20)
for r in resA:
    if r["name"] in ("chat sync post-call guardrail", "responses sync post-call guardrail", "chat key+team values", "responses key+team values", "chat body has litellm_metadata and metadata", "chat stream post-call guardrail", "messages(gemini) sync post-call guardrail") and r["call_id"]:
        row = None
        for _ in range(12):
            g = client.get(PROXY + "/spend/logs", params={"request_id": r["call_id"]}, headers={"Authorization": f"Bearer {MASTER}"})
            if g.status_code == 200 and g.json(): row = g.json()[0]; break
            time.sleep(5)
        md = (row or {}).get("metadata") or {}
        if isinstance(md, str): md = json.loads(md)
        r["spend_log_slm"] = md.get("spend_logs_metadata") if row else "NO ROW"
        log(f"spend-log {r['name']:<46} /spend/logs spend_logs_metadata={json.dumps(r['spend_log_slm'])}")

b, wall = burst(150, 30)
bad = 0
list(POOL.map(analyse, b))
P = "litellm.metadata.spend_logs_metadata."
for r in b:
    want = {}
    if SIDE == "head" and MODE == "listed" and not r["tag"].startswith("badkey"): want = {P + "caller_tag": r["tag"], P + "gr_decision": ("block:" if r["tag"].startswith("block") else "allow:") + r["tag"], P + "gr_detail.rule": "pii"}
    if SIDE == "head" and MODE == "envvar" and not r["tag"].startswith("badkey"): want = {P + "caller_tag": r["tag"], P + "gr_decision": ("block:" if r["tag"].startswith("block") else "allow:") + r["tag"]}
    okstatus = 400 if r["tag"].startswith("block") else 401 if r["tag"].startswith("badkey") else 200
    if r["stamped"] != [want] or r["status"] != okstatus or r["stamped_elsewhere"] or r["leaked"]:
        bad += 1; log("BURST MISMATCH", r["name"], r["status"], r["stamped"], r["stamped_elsewhere"], r["leaked"], r["body"][:120])
el = [r["elapsed"] for r in b]
from collections import Counter
log(f"burst: n={len(b)} conc=30 wall={wall:.1f}s statuses={dict(Counter(r['status'] for r in b))} mismatched={bad} p50={pct(el,.5)} p95={pct(el,.95)} max={max(el)}")
json.dump(resA + resH + resF + b, sys.stdout, indent=1, default=list)
