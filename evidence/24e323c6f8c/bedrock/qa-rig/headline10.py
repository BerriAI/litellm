"""headline10.py <cases dir>: writes <cases dir>/headline.md from the b-cfg (before) and a-cfg (after) Bedrock records:
per cell the curl, the config that matters, the raw traceparent / tracestate / baggage Bedrock received (from the
recording HTTPS proxy), and one line on the server span, the spend log session_id and Mixpanel's user.id."""

import json
import sys

D = sys.argv[1]
BEFORE, AFTER = "b-cfg", "a-cfg"


def load(phase: str, leg: str) -> dict:
    return {json.loads(line)["cell"]: json.loads(line) for line in open(f"{D}/{phase}-{leg}-observed.jsonl")}


rec = {leg: {**load("main", leg), **load("ft", leg)} for leg in (BEFORE, AFTER)}


def lines(o: dict) -> str:
    if not o.get("raw_traceparent"):
        return "(no Bedrock request)"

    def one(name: str, vals: list) -> str:
        return f"{name}: {', '.join(vals) if vals else '(none)'}"

    return " | ".join((one("traceparent", o["raw_traceparent"][0]), one("tracestate", o["raw_tracestate"][0]), one("baggage", o["raw_baggage"][0])))


def facts(o: dict) -> str:
    server = (o.get("server_span") or [{}])[0].get("parent")
    where = {"ROOT": "new root", "CALLER span": "under the caller's span"}.get(server, str(server))
    model = " (+ Bedrock span)" if o.get("model_span_in_server_trace") else ""
    spend = o["spend_log"]["session_id"] if isinstance(o.get("spend_log"), dict) else o.get("spend_log")
    spend = {"caller baggage session.id": "baggage session.id", "caller trace ID": "caller's trace ID"}.get(spend, spend)
    mix = ", ".join(o.get("mixpanel_user_id") or []).replace("CALLER baggage user.id", "baggage user.id").replace("end-user", "end user")
    status = f"{o.get('status')}" + (f"/Bedrock {o['upstream'][0]['status']}" if o.get("upstream") else "")
    mixed = "no Mixpanel span" if mix == "no Mixpanel span" else f"Mixpanel user.id: {mix}"
    return f"{status}; server span {where}{model}; session_id: {spend}; {mixed}"


def kind(o: dict) -> str:
    k = (o.get("upstream_tp") or [["none"]])[0][0]
    return {"caller verbatim": " (caller's, verbatim)", "caller trace, new span": " (caller's trace, proxy span)",
            "proxy trace (= traceresponse)": " (proxy's trace, = `traceresponse`)"}.get(k, "")


CASES = [
    ("/v1/chat/completions", "chat", None,
     """curl -sS -D- $P/v1/chat/completions "${H[@]}" -d '{"model":"bedrock-haiku","max_tokens":16,"user":"'$U'","messages":[{"role":"user","content":"hi"}]}'"""),
    ("/v1/messages", "messages", None,
     """curl -sS -D- $P/v1/messages "${H[@]}" -H "anthropic-version: 2023-06-01" -d '{"model":"bedrock-haiku","max_tokens":16,"litellm_metadata":{"user":"'$U'"},"messages":[{"role":"user","content":"hi"}]}'"""),
    ("chat with forward_traceparent_to_llm_provider", "chat_ft", "litellm_settings:\n  forward_traceparent_to_llm_provider: true",
     "same curl as 1"),
    ("/bedrock/model/$M/converse pass-through", "converse_pt", None,
     """curl -sS -D- $P/bedrock/model/$M/converse "${H[@]}" -H "x-litellm-customer-id: $U" -d '{"messages":[{"role":"user","content":[{"text":"hi"}]}],"inferenceConfig":{"maxTokens":16}}'"""),
    ("Bedrock agent runtime relay", "agent_rt", None,
     """curl -sS -D- $P/bedrock/agents/AAAAAAAAAA/agentAliases/TSTALIASID/sessions/s1/text "${H[@]}" -H "x-litellm-customer-id: $U" -d '{"inputText":"hi"}'"""),
]

out = [
    "### QA headline: Bedrock, OTEL_IGNORE_CONTEXT_PROPAGATION in config.yaml",
    "",
    "Before e5256ac4abb, after 24e323c6f8c, OTel v2, flag only in `environment_variables`, real Bedrock us-west-2.",
    "Lines: what Bedrock received (recording HTTPS proxy), verbatim.",
    "",
    "```bash",
    "P=http://127.0.0.1:17540   # before: :17510",
    "M=us.anthropic.claude-haiku-4-5-20251001-v1:0   # deployments bedrock-haiku and $M, both bedrock/$M",
    "U=end-user-$(uuidgen)",
    'H=(-H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -H "tracestate: vendor=caller"',
    '   -H "traceparent: 00-$(openssl rand -hex 16)-00f067aa0ba902b7-01" -H "baggage: session.id=sess-$(uuidgen),user.id=user-from-caller")',
    "```",
]
for i, (title, cell, cfg, curl) in enumerate(CASES, 1):
    bo, ao = rec[BEFORE][cell], rec[AFTER][cell]
    out += ["", f"**{i}. {title}**"]
    if cfg:
        out += ["```yaml", cfg, "```"]
    out += ["```bash", curl, "```"] if curl.startswith("curl") else [f"({curl})"]
    out += [f"- before: `{lines(bo)}`{kind(bo)}", f"  - {facts(bo)}", f"- after: `{lines(ao)}`{kind(ao)}", f"  - {facts(ao)}"]
text = "\n".join(out) + "\n"
open(f"{D}/headline.md", "w").write(text)
print(len(text), "chars")
