"""mkcfg.py <flag: unset|false|true|cfgtrue> <policy: none|reject|generate> <out.yaml>

Writes the proxy config for one round-5 leg (PR 58687 head a807954a501). flag=cfgtrue puts
OTEL_IGNORE_CONTEXT_PROPAGATION: "true" in environment_variables (leg7.sh leaves the env var unset); the other flags
are set or unset in the env by leg7.sh. Relay routes all point at the header recorder on 16417. MCP servers all point
at the real MCP server on 16416, three of them with operator-configured headers. The route-configured traceparents and
tracestates are derived from the leg tag (the out file name), so no two legs or cells share a trace id."""
import hashlib
import json
import os
import sys

REC = "http://127.0.0.1:16417"
ROUTE_BAGGAGE = "aud.route=configured-by-route"
SAME_BAGGAGE = "aud.route=identical-to-caller"
MCP_STATIC = "aud.mcp=configured-static"
MCP_SAME = "aud.mcp=identical-to-caller"
A2A_STATIC = "aud.a2a=configured-static"
A2A_SAME = "aud.a2a=identical-to-caller"
# A2A agents declared in config.yaml (every worker loads them at startup; id = sha256(agent_name)), all answered by the
# header recorder on 16417
A2A_AGENTS = {"plain": {}, "static": {"static_headers": {"baggage": A2A_STATIC}}, "static-same": {"static_headers": {"baggage": A2A_SAME}},
              "extra": {"extra_headers": ["baggage"]}}


def a2a_agents_yaml():
    out = ["agents:"]
    for kind, extra in A2A_AGENTS.items():
        name = f"aud7-a2a-{kind}"
        card = {"protocolVersion": "0.3", "name": name, "description": "audit header recorder agent", "version": "1.0.0",
                "url": f"{REC}/a2a/{name}/", "capabilities": {"streaming": False}, "defaultInputModes": ["text"],
                "defaultOutputModes": ["text"], "skills": []}
        out += [f"  - agent_name: {name}", f"    agent_card_params: {json.dumps(card)}"]
        out += [f"    {k}: {json.dumps(v)}" for k, v in extra.items()]
    return "\n".join(out)


def route_tp(tag, route):
    h = hashlib.sha256(f"{tag}|{route}".encode()).hexdigest()
    return f"00-{h[:32]}-{h[32:48]}-01"


def route_ts(tag, route):
    h = hashlib.sha256(f"ts|{tag}|{route}".encode()).hexdigest()
    return f"aud7r=route-{h[:16]}"


# relay routes with an operator-configured traceparent and/or tracestate: path -> (traceparent configured, tracestate configured)
ROUTE_TRACE = {"/relay/routetp-same": (True, False), "/relay/routetp-same-plain": (True, False), "/relay/routetp-diff-plain": (True, False),
               "/relay/routetpts-same": (True, True), "/relay/routetpts-same-plain": (True, True),
               "/relay/routets-only": (False, True), "/relay/routets-only-plain": (False, True),
               # burst-only copies, so the burst's requests do not share a trace id with the single cells
               "/relay/burst-routetp-same": (True, False), "/relay/burst-routetp-same-plain": (True, False),
               "/relay/burst-routetpts-same": (True, True), "/relay/burst-routetpts-same-plain": (True, True)}
ROUTE_TRACE_FWD = {"/relay/routetp-same", "/relay/routetpts-same", "/relay/routets-only", "/relay/burst-routetp-same", "/relay/burst-routetpts-same"}


def relay(path, forward_headers=False, preserve=False, baggage=None, traceparent=None, tracestate=None):
    lines = [f"    - path: {path}", f"      target: {REC}{path}", "      auth: true"]
    if forward_headers:
        lines.append("      forward_headers: true")
    if preserve:
        lines.append("      preserve_trace_context: true")
    if baggage or traceparent or tracestate:
        lines.append("      headers:")
        if baggage:
            lines.append(f'        baggage: "{baggage}"')
        if traceparent:
            lines.append(f'        traceparent: "{traceparent}"')
        if tracestate:
            lines.append(f'        tracestate: "{tracestate}"')
    return "\n".join(lines)


if __name__ == "__main__":
    FLAG, POLICY, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
    TAG = os.path.basename(OUT).rsplit(".", 1)[0]
    cfg = f"""model_list:
  - model_name: aud7-nano
    litellm_params:
      model: openai/gpt-5.4-nano
      api_base: http://127.0.0.1:16414/v1
      api_key: os.environ/OPENAI_API_KEY
litellm_settings:
  callbacks: ["otel", "langfuse_otel", "mixpanel"]
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
{'  missing_session_id: ' + POLICY if POLICY != 'none' else ''}
  request_tag_mappings:
    - key: aud.tenant
      tag_prefix: "tenant:"
    - key: aud.tier
      value: gold
      tag: tier-gold
  pass_through_endpoints:
{relay('/relay/fwd', forward_headers=True)}
{relay('/relay/plain')}
{relay('/relay/ptc-fwd', forward_headers=True, preserve=True)}
{relay('/relay/ptc', preserve=True)}
{relay('/relay/routebag', forward_headers=True, baggage=ROUTE_BAGGAGE)}
{relay('/relay/routebag-same', forward_headers=True, baggage=SAME_BAGGAGE)}
{relay('/relay/routebag-plain', baggage=ROUTE_BAGGAGE)}
{chr(10).join(relay(p, forward_headers=p in ROUTE_TRACE_FWD, traceparent=route_tp(TAG, p) if tp else None, tracestate=route_ts(TAG, p) if ts else None) for p, (tp, ts) in ROUTE_TRACE.items())}
mcp_servers:
  aud_math:
    url: http://127.0.0.1:16416/mcp
    transport: http
  aud_math_static:
    url: http://127.0.0.1:16416/mcp
    transport: http
    static_headers:
      baggage: "{MCP_STATIC}"
  aud_math_static_same:
    url: http://127.0.0.1:16416/mcp
    transport: http
    static_headers:
      baggage: "{MCP_SAME}"
  aud_math_extra:
    url: http://127.0.0.1:16416/mcp
    transport: http
    extra_headers: ["baggage"]
{a2a_agents_yaml()}
"""
    if FLAG == "cfgtrue":
        cfg += 'environment_variables:\n  OTEL_IGNORE_CONTEXT_PROPAGATION: "true"\n'
    open(OUT, "w").write("\n".join(line for line in cfg.splitlines() if line.strip() != "") + "\n")
