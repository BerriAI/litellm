"""compare7.py: scores the round-5 relay, MCP and A2A cells (head a807954a501 vs base e5256ac4abb, both run on the VM).

Flag unset/false: the head cell must equal the base cell of the same name and flag on every observable (status, trace
relation, per-span-class caller / own / user.id / session keys, Jaeger, Langfuse, Mixpanel, spend row, /spend/logs,
gen_ai.conversation.id, relay recorder headers, MCP headers and _meta). Any difference is a FAIL (Blocker).

Flag on (env var `true`, or `"true"` only in config.yaml environment_variables), against base with the same flag:
  must hold, else FAIL: no caller value on any span / Langfuse / Mixpanel / MCP _meta; LiteLLM's own identity keys on every
  span class that has them in head-unset or base-true; status, spend and /spend/logs end_user/team equal base-true.
  Relay / MCP / A2A upstream headers, by the decision of record (an operator-configured baggage is always sent as
  configured; a relay drops only the copy that came from the caller's own request headers):
    - a relay that copies caller headers (forward_headers, /anthropic) must not send any caller baggage (INTENDED vs base-true);
    - a route / MCP static_headers / A2A static_headers baggage, including one byte-identical to the caller's, must reach
      the upstream exactly as on base-true;
    - every other explicit choice (x-pass-baggage, preserve_trace_context, MCP/A2A extra_headers: [baggage]) and every
      control (plain relay, /openai, A2A and MCP with no headers) must send the same baggage as base-true.
  Relay trace context, by the round-5 decision of record (an operator-configured traceparent, with its tracestate, goes
  upstream as configured even when it equals the caller's; only a copy taken from the caller's own request headers is
  replaced by the proxy's trace):
    - a route that configures a traceparent (routetp-*, routetpts-*) must send exactly that traceparent, and a route that
      also configures a tracestate must send exactly that tracestate; no caller tracestate may ride along;
    - an explicit x-pass-traceparent must be sent exactly (and x-pass-tracestate with it);
    - preserve_trace_context routes must send the same traceparent / tracestate classes as base-true;
    - every other relay and A2A cell (including a route that configures only tracestate) must send no traceparent from
      the caller's trace and no caller tracestate.
  cfgtrue cells must also equal the env-var flag leg (head-true) on every observable.
Burst (140 concurrent relay requests per leg) is scored per route group: flag unset/false equal to base; flag on: every
request 200 and one upstream request each, the two routebag -same routes carry exactly the configured baggage, the four
burst-routetp / routetpts routes carry exactly the configured traceparent (and tracestate), /relay/fwd carries no caller
baggage, traceparent or tracestate, no caller value on any span.
"""
import collections
import json
import re
import sys

R = "/Users/yucheng/rigs/lit11969-audit7"
SOFT_CLASSES = ("postgres.*", "redis.*", "prisma.*")
HEAD_SHA = "a807954a501"
REJECT_MSG = "Request has no session id. Send an `x-litellm-session-id` header or `metadata.session_id`. Required by `general_settings.missing_session_id: reject`."


def load(leg):
    try:
        return {o["name"]: o for o in map(json.loads, open(f"{R}/results/obs-{leg}.jsonl"))}
    except FileNotFoundError:
        return {}


L_ALL = {f"{s}-{f}": load(f"{s}-{f}") for s in ("base", "head") for f in ("unset", "false", "true", "cfgtrue")}
L = {leg: {n: o for n, o in cells.items() if not n.startswith("burst-")} for leg, cells in L_ALL.items()}
BURST = {leg: [o for n, o in cells.items() if n.startswith("burst-")] for leg, cells in L_ALL.items()}
NOTES = []


def _first_request_name(sig, other, endpoint, label):
    """The first non-streaming /v1/messages request on each worker names its server span a bare 'POST' (no http.route)
    on base and head alike (pre-existing). Compare that span under its route name and note it."""
    route = f"POST {endpoint}"
    if "POST" in sig and route not in sig and route in other:
        sig = dict(sig)
        sig[route] = sig.pop("POST")
        NOTES.append(f"{label}: server span named bare 'POST' (worker's first non-streaming {endpoint}); compared as '{route}'")
    return sig


def sig_diff(a, b, soft=SOFT_CLASSES):
    out = []
    sa, sb = a.get("span_sig") or {}, b.get("span_sig") or {}
    ep = b.get("endpoint") or a.get("endpoint")
    sa, sb = _first_request_name(sa, sb, ep, "base"), _first_request_name(sb, sa, ep, "head")
    for k in sorted(set(sa) | set(sb)):
        if k not in sa or k not in sb:
            if k not in soft:
                out.append(f"span class '{k}' only on {'base' if k in sa else 'head'}")
            continue
        for field in ("caller_keys", "own", "user.id", "session_keys", "parent_caller"):
            if sa[k].get(field) != sb[k].get(field):
                out.append(f"'{k}'.{field}: base={sa[k].get(field)} head={sb[k].get(field)}")
    return out


def keyset(marked):
    return sorted({k for _, ks in (marked or []) for k in ks})


def norm_body(o):
    """Error body for a non-2xx answer, with per-request ids removed."""
    if o.get("status") in (200, None) and not o.get("err"):
        return None
    t = o.get("body_head") or o.get("err") or ""
    return re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "<uuid>", t)


def conv_sig(o):
    return {k: v for k, v in (o.get("conv_id") or {}).items()}


def obs_diff(base, head):
    d = []

    def cmp(label, x, y):
        if x != y:
            d.append(f"{label}: base={x} head={y}")

    cmp("status", base.get("status"), head.get("status"))
    cmp("error body", norm_body(base), norm_body(head))
    cmp("trace_rel", base.get("trace_rel"), head.get("trace_rel"))
    cmp("links_to_caller", base.get("links_to_caller_trace"), head.get("links_to_caller_trace"))
    d += sig_diff(base, head)
    cmp("gen_ai.conversation.id", conv_sig(base), conv_sig(head))
    cmp("langfuse.spans", base.get("rec_langfuse_spans"), head.get("rec_langfuse_spans"))
    cmp("langfuse.caller_keys", keyset(base.get("rec_langfuse_caller_marked")), keyset(head.get("rec_langfuse_caller_marked")))
    cmp("langfuse.span_user.id", base.get("rec_langfuse_user_id"), head.get("rec_langfuse_user_id"))
    lb, lh = base.get("langfuse") or {}, head.get("langfuse") or {}
    for k in ("userId", "sessionId"):
        cmp(f"langfuse.trace.{k}", lb.get(k), lh.get(k))
    cmp("langfuse.trace.caller_values", bool(lb.get("caller_marked_paths")), bool(lh.get("caller_marked_paths")))
    mb, mh = base.get("mixpanel") or {}, head.get("mixpanel") or {}
    cmp("mixpanel.user.id", mb.get("user_id"), mh.get("user_id"))
    cmp("mixpanel.caller_keys", keyset(mb.get("caller_marked")), keyset(mh.get("caller_marked")))
    cmp("mixpanel.spans>0", bool(mb.get("spans")), bool(mh.get("spans")))
    sb, sh = base.get("spend") or {}, head.get("spend") or {}
    for k in ("found", "status", "call_type", "session_id", "end_user", "team_id", "user", "tags", "caller_marked_paths"):
        cmp(f"spend.{k}", sb.get(k), sh.get(k))
    ab, ah = base.get("spend_api") or {}, head.get("spend_api") or {}
    for k in ("status", "rows", "session_id", "end_user", "team_id"):
        cmp(f"/spend/logs.{k}", ab.get(k), ah.get(k))
    pb, ph = base.get("provider") or {}, head.get("provider") or {}
    for k in ("requests", "baggage", "traceparent"):
        cmp(f"llm-upstream.{k}", pb.get(k), ph.get(k))
    rb, rh = base.get("relay") or {}, head.get("relay") or {}
    for k in ("requests", "path", "baggage", "caller_values_anywhere", "traceparent", "x_pass_headers", "credential_headers", "tracestate",
              "caller_tracestate_upstream", "traceparent_vs_route", "traceparent_vs_xpass"):
        cmp(f"relay-upstream.{k}", rb.get(k), rh.get(k))
    if base.get("mcp") or head.get("mcp"):
        cb, ch = base.get("mcp") or {}, head.get("mcp") or {}
        cmp("mcp.baggage_header", cb.get("baggage_header"), ch.get("baggage_header"))
        cmp("mcp._meta.keys", [sorted(m) for m in cb.get("meta", [])], [sorted(m) for m in ch.get("meta", [])])
        cmp("mcp._meta.baggage.caller_entries", [("from-caller" in (m.get("baggage") or "")) for m in cb.get("meta", [])], [("from-caller" in (m.get("baggage") or "")) for m in ch.get("meta", [])])
    return d


def destination_ok(o):
    """Jaeger holds every span the recorder delivered."""
    issues = []
    j = o.get("jaeger") or {}
    if o.get("proxy_trace") is None:
        issues.append("no proxy trace id")
        return issues
    if not j.get("found"):
        issues.append("trace not in Jaeger")
    elif j.get("spans") != o.get("rec_jaeger_spans"):
        issues.append(f"Jaeger spans {j.get('spans')} != recorder {o.get('rec_jaeger_spans')}")
    if j.get("dup_span_ids"):
        issues.append(f"Jaeger duplicate span ids {j['dup_span_ids']}")
    return issues


# relay cells: what the flag-on head must do at the recorder
RELAY_DROP = {"relay-fwd", "relay-fwd-stream", "relay-anthropic", "relay-anthropic-stream", "relay-h-twice-same", "relay-h-twice-diff",
              "relay-h-anthropic-twice-diff", "relay-h-5kb", "relay-h-spaces", "relay-h-empty", "relay-h-utf8", "relay-h-anthropic-utf8",
              # forward_headers relays whose explicit x-pass choice is the traceparent only: the copied caller baggage still drops
              "relay-fwd-xpass-tp-same", "relay-fwd-xpass-tp-diff"}
# operator-configured baggage (route headers, MCP / A2A static_headers), including one byte-identical to the caller's:
# must reach the upstream exactly as on base-true (decision of record, round 4; round 3 expected the identical ones dropped)
KEEP_CONFIGURED = {"relay-routebag-same", "relay-routebag-plain-same", "relay-routebag", "relay-routebag-plain",
                   "mcp-static", "mcp-static-same", "a2a-static", "a2a-static-same"}
CONFIGURED_CLASSES = ("route-configured", "operator-configured")
# relay trace context (round 5)
TRACE_ROUTE_TP = {"relay-routetp-same", "relay-routetp-same-plain", "relay-routetp-diff-plain", "relay-routetpts-same", "relay-routetpts-same-plain"}
TRACE_ROUTE_TS = {"relay-routetpts-same", "relay-routetpts-same-plain"}
XPASS_TP = {"relay-fwd-xpass-tp-same", "relay-fwd-xpass-tp-diff", "relay-plain-xpass-tp-same"}
PRESERVE = {"relay-ptc-fwd", "relay-ptc"}


def trace_checks(name, rb, rh):
    """Flag-on relay trace context checks: (fails, intended)."""
    fails, intended = [], []
    n = rh.get("requests") or 0
    tps, tss = rh.get("traceparent") or [], rh.get("tracestate") or []
    view = lambda r: {k: r.get(k) for k in ("traceparent", "tracestate", "traceparent_vs_route", "traceparent_vs_xpass") if r.get(k) is not None}
    if name in PRESERVE:
        for k in ("traceparent", "tracestate"):
            if rb.get(k) != rh.get(k):
                fails.append(f"preserve_trace_context: relay {k} base-true={rb.get(k)} head={rh.get(k)} (explicit choice keeps the caller's trace context)")
        return fails, intended
    if name in TRACE_ROUTE_TP:
        vr = rh.get("traceparent_vs_route") or []
        if not n or vr != ["route-configured(exact)"] * n:
            fails.append(f"route-configured traceparent not sent as configured: {vr} (decision: sent as configured even when it equals the caller's)")
        if name in TRACE_ROUTE_TS and (not n or not all(t.startswith("route-configured(exact") for t in tss) or len(tss) != n):
            fails.append(f"route-configured tracestate not sent as configured: {tss}")
        if rh.get("caller_tracestate_upstream") or any("caller" in t for t in tss if not t.startswith("route-configured")):
            fails.append(f"caller tracestate reaches the upstream: {tss}")
    elif name in XPASS_TP:
        vx = rh.get("traceparent_vs_xpass") or []
        if not n or vx != ["x-pass(exact)"] * n:
            fails.append(f"x-pass-traceparent not sent as given: {vx}")
        if name.endswith("-diff") and tss != ["x-pass(exact)"] * n:
            fails.append(f"x-pass-tracestate not sent as given: {tss}")
        if rh.get("caller_tracestate_upstream"):
            fails.append(f"caller tracestate reaches the upstream: {tss}")
    else:
        if "caller-trace" in tps:
            fails.append(f"copied caller traceparent still upstream: {tps}")
        if rh.get("caller_tracestate_upstream"):
            fails.append(f"caller tracestate still upstream: {tss}")
    if not fails and view(rb) != view(rh):
        intended.append(f"trace context: base-true {view(rb)} -> head {view(rh)}")
    return fails, intended


def session_sources(o):
    sp, api, lf = o.get("spend") or {}, o.get("spend_api") or {}, o.get("langfuse") or {}
    return {"spend": sp.get("session_id"), "/spend/logs": (api.get("session_id") or [None])[0], "langfuse": lf.get("sessionId"),
            "gen_ai.conversation.id": sorted(conv_sig(o))}


def has_caller_session(o):
    s = session_sources(o)
    return [k for k, v in s.items() if v == "caller-session" or (isinstance(v, list) and "caller-session" in v)]


def flag_on_checks(head, base_true, head_unset):
    fails, intended = [], []
    name = head.get("name")
    marks = head.get("rec_caller_marked_spans") or []
    if marks:
        fails.append(f"caller values on exported spans: {marks[:4]}")
    if (head.get("jaeger") or {}).get("caller_marked"):
        fails.append(f"caller values in Jaeger: {head['jaeger']['caller_marked'][:3]}")
    if head.get("rec_langfuse_caller_marked"):
        fails.append(f"caller values on Langfuse spans: {head['rec_langfuse_caller_marked'][:3]}")
    if (head.get("langfuse") or {}).get("caller_marked_paths"):
        fails.append(f"caller values in Langfuse trace: {head['langfuse']['caller_marked_paths'][:4]}")
    if (head.get("mixpanel") or {}).get("caller_marked"):
        fails.append(f"caller values at Mixpanel: {head['mixpanel']['caller_marked'][:3]}")
    hs0 = head.get("span_sig") or {}
    ep = head.get("endpoint")
    for ref_name, ref in (("head-unset", head_unset), ("base-true", base_true)):
        rs = ref.get("span_sig") or {}
        rs, hs = _first_request_name(rs, hs0, ep, ref_name), _first_request_name(hs0, rs, ep, "head")
        for k, e in rs.items():
            own = set(e.get("own") or [])
            if not own:
                continue
            if k not in hs:
                if k not in SOFT_CLASSES:
                    fails.append(f"span class '{k}' (own {sorted(own)} on {ref_name}) missing")
                continue
            lost = own - set(hs[k].get("own") or [])
            if lost:
                fails.append(f"'{k}' lost own {sorted(lost)} (present on {ref_name})")
    mix_users = (head.get("mixpanel") or {}).get("user_id") or []
    if any("CALLER" in str(u) for u in mix_users):
        fails.append(f"Mixpanel user.id {mix_users} carries a caller value")
    end_user_sent = bool(head.get("end_user")) and head["end_user"] in (head.get("cmd") or "")
    if end_user_sent and (head.get("mixpanel") or {}).get("spans") and mix_users != ["end-user"]:
        fails.append(f"Mixpanel user.id {mix_users} (want end-user: the request named one)")
    # base answers 500 when a copied non-ASCII caller baggage cannot be encoded for the upstream (pre-existing, every
    # flag); with the flag on the head drops that copy, so the relay succeeds: a consequence of the intended drop
    encode_side_effect = (name in RELAY_DROP and base_true.get("status") == 500 and "codec can't encode" in (base_true.get("body_head") or "")
                          and head.get("status") == 200 and not (head.get("relay") or {}).get("caller_values_anywhere"))
    if encode_side_effect:
        intended.append(f"relay drops copied caller baggage, so the pre-existing 500 ('ascii' codec on a non-ASCII copied baggage) becomes 200: base-true {base_true.get('status')} -> head {head.get('status')}")
    elif head.get("status") != base_true.get("status"):
        fails.append(f"status: base-true={base_true.get('status')} head={head.get('status')}")
    sb, sh = base_true.get("spend") or {}, head.get("spend") or {}
    for k in ("found", "status", "end_user", "team_id", "tags"):
        if sb.get(k) != sh.get(k) and not (encode_side_effect and k in ("status", "tags")):
            fails.append(f"spend.{k}: base-true={sb.get(k)} head={sh.get(k)}")
    ab, ah = base_true.get("spend_api") or {}, head.get("spend_api") or {}
    for k in ("status", "rows", "end_user", "team_id"):
        if ab.get(k) != ah.get(k):
            fails.append(f"/spend/logs.{k}: base-true={ab.get(k)} head={ah.get(k)}")
    # session: a baggage-only session.id no longer sets the session (intended); every other session source unchanged
    still = has_caller_session(head)
    base_from_bag = has_caller_session(base_true)
    if still:
        fails.append(f"baggage session.id still sets the session on {still} (want: not set with the flag on)")
    elif base_from_bag:
        intended.append(f"session no longer from baggage: base-true {session_sources(base_true)} -> head {session_sources(head)}")
    else:
        for k in ("spend", "/spend/logs", "langfuse", "gen_ai.conversation.id"):
            if session_sources(base_true)[k] != session_sources(head)[k]:
                fails.append(f"session ({k}) changed with no baggage session involved: base-true={session_sources(base_true)[k]} head={session_sources(head)[k]}")
    pb, ph = base_true.get("provider") or {}, head.get("provider") or {}
    if pb.get("baggage") != ph.get("baggage") or pb.get("requests") != ph.get("requests"):
        fails.append(f"LLM upstream baggage base-true={pb.get('baggage')} head={ph.get('baggage')}")
    rb, rh = base_true.get("relay"), head.get("relay")
    if rb is not None or rh is not None:
        rb, rh = rb or {}, rh or {}
        if rh.get("requests") != rb.get("requests") and not encode_side_effect:
            fails.append(f"relay requests base-true={rb.get('requests')} head={rh.get('requests')}")
        if name in RELAY_DROP:
            if rh.get("caller_values_anywhere") or any(b.startswith("caller") for b in rh.get("baggage") or []):
                fails.append(f"relay still sends caller baggage: {rh.get('baggage')} headers {rh.get('caller_values_anywhere')}")
            elif rb.get("baggage") != rh.get("baggage"):
                intended.append(f"relay drops copied caller baggage: base-true sent {rb.get('baggage')} -> head {rh.get('baggage')}")
            else:
                NOTES.append(f"relay baggage same as base-true ({rb.get('baggage')}): base-true did not copy caller baggage either")
        elif name in KEEP_CONFIGURED:
            hb, bb = rh.get("baggage") or [], rb.get("baggage") or []
            if hb != bb:
                fails.append(f"operator-configured baggage not sent as on base-true: base-true={bb} head={hb} (decision: always sent as configured)")
            elif not hb or not all(b.startswith(CONFIGURED_CLASSES) for b in hb):
                fails.append(f"upstream baggage {hb} is not the configured value alone")
            if rh.get("caller_values_anywhere"):
                fails.append(f"caller values reach the upstream: {rh.get('caller_values_anywhere')}")
        else:
            for k in ("baggage", "caller_values_anywhere", "x_pass_headers"):
                if rb.get(k) != rh.get(k):
                    fails.append(f"relay {k}: base-true={rb.get(k)} head={rh.get(k)} (explicit upstream choice must keep its baggage)")
        tf, ti = trace_checks(name, rb, rh)
        fails += tf
        intended += ti
    cb, ch = base_true.get("mcp"), head.get("mcp")
    if cb is not None or ch is not None:
        cb, ch = cb or {}, ch or {}
        if ch.get("requests") != cb.get("requests"):
            fails.append(f"MCP upstream requests base-true={cb.get('requests')} head={ch.get('requests')}")
        if any("from-caller" in (m.get("baggage") or "") for m in ch.get("meta", [])):
            fails.append(f"caller baggage entries in the MCP _meta: {ch.get('meta')}")
        if name in KEEP_CONFIGURED or name == "mcp-extra":
            if ch.get("baggage_header") != cb.get("baggage_header"):
                fails.append(f"MCP baggage header base-true={cb.get('baggage_header')} head={ch.get('baggage_header')} (operator-configured: must be sent as on base)")
        elif any(str(b).startswith("CALLER") for b in ch.get("baggage_header") or []):
            fails.append(f"MCP server with no configured headers receives caller baggage: {ch.get('baggage_header')}")
        elif cb.get("baggage_header") != ch.get("baggage_header"):
            intended.append(f"MCP baggage header base-true={cb.get('baggage_header')} -> head {ch.get('baggage_header')}")
    if head.get("links_to_caller_trace"):
        fails.append("span link to the caller trace")
    for line in obs_diff(base_true, head):
        if not any(line.split(":")[0] in x for x in intended):
            intended.append(line)
    return fails, intended


def session_leg_checks(pol, head, base_true):
    """Flag-on missing_session_id cells."""
    fails, intended = [], []
    name = head["name"]
    bag_only = name.startswith("sess-bag-")
    if bag_only:
        if pol == "rej":
            if head.get("status") != 400:
                fails.append(f"reject: baggage-only session got HTTP {head.get('status')} (want 400 with the flag on)")
            elif REJECT_MSG not in (head.get("body_head") or "") + (head.get("err") or ""):
                fails.append(f"reject: 400 body does not carry the documented message: {(head.get('body_head') or head.get('err') or '')[:200]}")
            else:
                intended.append(f"reject: base-true HTTP {base_true.get('status')} session {session_sources(base_true)['spend']} -> head HTTP 400 '{REJECT_MSG[:40]}...'")
            if head.get("status") == 400 and (head.get("spend") or {}).get("found") and (head.get("spend") or {}).get("status") != "failure":
                fails.append(f"reject: a success spend row for a rejected request: {head.get('spend')}")
        else:
            if head.get("status") != 200:
                fails.append(f"generate: HTTP {head.get('status')}")
            still = has_caller_session(head)
            sp = session_sources(head)["spend"]
            if still:
                fails.append(f"generate: baggage session.id still used on {still}")
            elif sp in (None, "other"):
                fails.append(f"generate: stored session {sp} (want a minted id)")
            else:
                intended.append(f"generate: base-true session {session_sources(base_true)['spend']} -> head minted session ({sp})")
    else:
        d = obs_diff(base_true, head)
        keep = [x for x in d if x.split(":")[0] in ("status", "error body", "spend.found", "spend.status", "spend.session_id", "/spend/logs.session_id", "langfuse.trace.sessionId", "gen_ai.conversation.id")]
        fails += [f"control differs from base-true: {x}" for x in keep]
        intended += [x for x in d if x not in keep]
    marks = head.get("rec_caller_marked_spans") or []
    if marks:
        fails.append(f"caller values on exported spans: {marks[:4]}")
    return fails, intended


def sess_view(o):
    body = norm_body(o)
    # The config-only legs ran on the VM, whose tree venv has older openai/anthropic SDKs than the Mac rig venv, so an SDK
    # client renders the same 400 body as a different exception string. Compare those cells by the reject message itself.
    if o.get("client", "").endswith("-sdk-sync") and isinstance(body, str) and REJECT_MSG in body:
        body = "SDK error carrying REJECT_MSG"
    return {"status": o.get("status"), "body": body, **session_sources(o)}


def row_of(o, flag, side, leg):
    lf = o.get("langfuse") or {}
    return {"flag": flag, "side": side, "leg": leg, "name": o["name"], "sha": o["sha"], "endpoint": o["endpoint"], "client": o["client"],
            "stream": o["stream"], "scenario": o["scenario"], "status": o["status"], "rid": o.get("rid"), "call_id": o.get("call_id"),
            "proxy_trace": o.get("proxy_trace"), "cmd": o["cmd"], "jaeger_spans": (o.get("jaeger") or {}).get("spans"),
            "langfuse": {k: lf.get(k) for k in ("userId", "sessionId")} if lf else {}, "mixpanel_user": (o.get("mixpanel") or {}).get("user_id"),
            "spend": {k: (o.get("spend") or {}).get(k) for k in ("found", "status", "session_id", "end_user", "team_id", "tags")},
            "spend_api": o.get("spend_api"), "conv_id": o.get("conv_id"), "relay": o.get("relay"), "mcp": o.get("mcp"), "body_head": o.get("body_head"), "err": o.get("err"),
            "caller_marked": keyset(o.get("rec_caller_marked_spans")),
            "dest_issues": destination_ok(o) if (o.get("status") == 200 and o.get("endpoint") != "/mcp") else []}


rows = []
main_names = sorted(set().union(*[set(L[f"{s}-{f}"]) for s in ("base", "head") for f in ("unset", "false", "true", "cfgtrue")]),
                    key=lambda n: (n.startswith(("h-", "tags", "obs", "bagonly", "relay")), n))
for flag in ("unset", "false", "true", "cfgtrue"):
    for n in main_names:
        b = L[f"base-{flag}"].get(n)
        h = L[f"head-{flag}"].get(n)
        if b:
            r = row_of(b, flag, "base", f"base-{flag}")
            r["verdict"], r["reasons"] = "BEFORE", []
            rows.append(r)
        if not h:
            continue
        r = row_of(h, flag, "head", f"head-{flag}")
        NOTES.clear()
        if flag in ("unset", "false"):
            d = obs_diff(b, h) if b else ["no base cell"]
            r["reasons"] = d + r["dest_issues"]
        else:
            bt = L["base-true"].get(n) or {}
            fails, intended = flag_on_checks(h, bt, L["head-unset"].get(n) or {})
            if flag == "cfgtrue":
                env_on = L["head-true"].get(n)
                fails += [f"differs from env-var flag head-true: {x}" for x in (obs_diff(env_on, h) if env_on else ["no head-true cell"])]
            r["reasons"] = fails + r["dest_issues"]
            r["intended_vs_base_true"] = intended
        r["notes"] = list(NOTES)
        r["verdict"] = "PASS" if not r["reasons"] else "FAIL"
        rows.append(r)



def burst_group(name):
    return name.rsplit("-", 1)[0]


def burst_summary(cells):
    out = {}
    for o in sorted(cells, key=lambda o: o["name"]):
        g = out.setdefault(burst_group(o["name"]), {"n": 0, "status": collections.Counter(), "upstream_requests": collections.Counter(),
                                                   "baggage": collections.Counter(), "caller_values_upstream": 0, "caller_marked_spans": 0,
                                                   "spend_found": 0, "jaeger_found": 0, "traceresponse": 0,
                                                   "traceparent_vs_route": collections.Counter(), "tracestate": collections.Counter(),
                                                   "caller_traceparent_upstream": 0, "caller_tracestate_upstream": 0})
        r = o.get("relay") or {}
        g["n"] += 1
        g["status"][str(o.get("status"))] += 1
        g["upstream_requests"][str(r.get("requests"))] += 1
        g["baggage"][" + ".join(r.get("baggage") or []) or "(none)"] += 1
        g["caller_values_upstream"] += bool(r.get("caller_values_anywhere"))
        g["caller_marked_spans"] += bool(o.get("rec_caller_marked_spans"))
        g["spend_found"] += bool((o.get("spend") or {}).get("found"))
        g["jaeger_found"] += bool((o.get("jaeger") or {}).get("found"))
        g["traceresponse"] += bool(o.get("tr"))
        if r.get("traceparent_vs_route") is not None:
            g["traceparent_vs_route"][" + ".join(r["traceparent_vs_route"]) or "(none)"] += 1
        g["tracestate"][" + ".join(r.get("tracestate") or []) or "(no request)"] += 1
        g["caller_traceparent_upstream"] += "caller-trace" in (r.get("traceparent") or [])
        g["caller_tracestate_upstream"] += bool(r.get("caller_tracestate_upstream"))
    return {k: {kk: (dict(vv) if isinstance(vv, collections.Counter) else vv) for kk, vv in v.items()} for k, v in out.items()}


BURST_SUM = {leg: burst_summary(cells) for leg, cells in BURST.items() if cells}
BURST_VERDICT = {}
for flag in ("unset", "false", "true", "cfgtrue"):
    h, b = BURST_SUM.get(f"head-{flag}"), BURST_SUM.get(f"base-{flag}")
    reasons, intended = [], []
    if not h:
        BURST_VERDICT[f"head-{flag}"] = {"verdict": "NOT RUN", "reasons": ["no burst cells"], "intended": []}
        continue
    for g, hs in h.items():
        bs = (b or {}).get(g) or {}
        if flag in ("unset", "false"):
            for k in ("n", "status", "upstream_requests", "baggage", "caller_values_upstream", "caller_marked_spans", "traceparent_vs_route",
                      "tracestate", "caller_traceparent_upstream", "caller_tracestate_upstream"):
                if hs.get(k) != bs.get(k):
                    reasons.append(f"{g} {k}: base={bs.get(k)} head={hs.get(k)}")
            continue
        if hs["status"] != {"200": hs["n"]}:
            reasons.append(f"{g}: statuses {hs['status']} (want all 200)")
        if hs["upstream_requests"] != {"1": hs["n"]}:
            reasons.append(f"{g}: upstream requests per request {hs['upstream_requests']} (want exactly 1 each)")
        if hs["caller_marked_spans"]:
            reasons.append(f"{g}: {hs['caller_marked_spans']} requests with caller values on spans")
        if hs["caller_tracestate_upstream"]:
            reasons.append(f"{g}: caller tracestate upstream on {hs['caller_tracestate_upstream']}: {hs['tracestate']}")
        if g.startswith(("burst-routetp-", "burst-routetpts-")):
            if hs["traceparent_vs_route"] != {"route-configured(exact)": hs["n"]}:
                reasons.append(f"{g}: upstream traceparent {hs['traceparent_vs_route']} (want the configured traceparent on all {hs['n']})")
            if g.startswith("burst-routetpts-") and hs["tracestate"] != {"route-configured(exact, identical to caller)": hs["n"]}:
                reasons.append(f"{g}: upstream tracestate {hs['tracestate']} (want the configured tracestate on all {hs['n']})")
            if bs and bs.get("traceparent_vs_route") != hs["traceparent_vs_route"]:
                intended.append(f"{g}: configured traceparent sent as configured: base-{flag} {bs.get('traceparent_vs_route')} -> head {hs['traceparent_vs_route']}")
            continue
        if hs["caller_traceparent_upstream"]:
            reasons.append(f"{g}: copied caller traceparent upstream on {hs['caller_traceparent_upstream']}")
        if g in ("burst-routebag-same", "burst-routebag-plain-same"):
            want = "route-configured(identical to caller)" if g == "burst-routebag-same" else "route-configured"
            if hs["baggage"] != {want: hs["n"]}:
                reasons.append(f"{g}: upstream baggage {hs['baggage']} (want the configured value alone on all {hs['n']})")
            if hs["caller_values_upstream"]:
                reasons.append(f"{g}: caller values upstream on {hs['caller_values_upstream']}")
            if bs and bs.get("baggage") != hs["baggage"]:
                reasons.append(f"{g}: upstream baggage differs from base-{flag}: base={bs.get('baggage')} head={hs['baggage']}")
        else:
            if hs["caller_values_upstream"] or any(k.startswith("caller") for k in hs["baggage"]):
                reasons.append(f"{g}: caller baggage still copied upstream: {hs['baggage']} caller-values={hs['caller_values_upstream']}")
            elif bs and bs.get("baggage") != hs["baggage"]:
                intended.append(f"{g}: copied caller baggage dropped: base-{flag} {bs.get('baggage')} -> head {hs['baggage']}")
    if flag == "cfgtrue" and BURST_SUM.get("head-true"):
        for g, hs in h.items():
            ht = BURST_SUM["head-true"].get(g) or {}
            for k in ("status", "upstream_requests", "baggage", "caller_values_upstream", "caller_marked_spans", "traceparent_vs_route", "tracestate",
                      "caller_traceparent_upstream", "caller_tracestate_upstream"):
                if hs.get(k) != ht.get(k):
                    reasons.append(f"{g} {k}: head-true={ht.get(k)} head-cfgtrue={hs.get(k)}")
    BURST_VERDICT[f"head-{flag}"] = {"verdict": "PASS" if not reasons else "FAIL", "reasons": reasons, "intended": intended}
with open(f"{R}/results/burst7.json", "w") as fh:
    json.dump({"summary": BURST_SUM, "verdict": BURST_VERDICT}, fh, indent=1)

with open(f"{R}/results/verdicts7.jsonl", "w") as fh:
    for r in rows:
        fh.write(json.dumps(r) + "\n")
head_rows = [r for r in rows if r["side"] == "head"]
print(f"head {HEAD_SHA}: cells {len(head_rows)} PASS={sum(r['verdict'] == 'PASS' for r in head_rows)} FAIL={sum(r['verdict'] == 'FAIL' for r in head_rows)}")
print("by leg:", dict(sorted(collections.Counter((r["leg"], r["verdict"]) for r in head_rows).items())))
print(f"base cells: {sum(r['side'] == 'base' for r in rows)}")
for leg, v in BURST_VERDICT.items():
    print(f"burst {leg}: {v['verdict']} {v['reasons'][:4]} {v['intended'][:3] if '-i' in sys.argv else ''}")
for r in head_rows:
    if r["verdict"] == "FAIL" or "-v" in sys.argv:
        print(f"{r['verdict']} {r['leg']:18} {r['name']:30} {r['status']} {r['reasons'][:6]}")
if "-i" in sys.argv:
    for r in head_rows:
        if r.get("intended_vs_base_true"):
            print(f"INTENDED {r['leg']:18} {r['name']:30} {r['intended_vs_base_true'][:4]}")
for r in head_rows:
    if r.get("notes") and "-n" in sys.argv:
        print(f"NOTE {r['leg']:18} {r['name']:30} {r['notes']}")
