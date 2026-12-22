"""Writes the proxy config for one qa87 leg.

usage: gen_config.py <out.yaml> <flag source: env|cfg|unset|cfgval:<value>> <redis port> [callbacks csv] [missing_session_id]
"""
import sys
import yaml

out, source, redis_port = sys.argv[1], sys.argv[2], int(sys.argv[3])
callbacks = (sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] else "otel,langfuse_otel,mixpanel").split(",")
missing = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] else None
REC = "http://127.0.0.1:24140"
auth_header = {"Authorization": "Bearer os.environ/OPENAI_API_KEY"}
chat = f"{REC}/o/v1/chat/completions"

cfg = {
    "model_list": [
        {"model_name": "gpt-nano", "litellm_params": {"model": "openai/gpt-5.4-nano", "api_key": "os.environ/OPENAI_API_KEY", "api_base": f"{REC}/o/v1"}},
        {"model_name": "claude-haiku", "litellm_params": {"model": "anthropic/claude-haiku-4-5", "api_key": "os.environ/ANTHROPIC_API_KEY"}},
        {"model_name": "embed", "litellm_params": {"model": "openai/text-embedding-3-small", "api_key": "os.environ/OPENAI_API_KEY", "api_base": f"{REC}/o/v1"}},
        {"model_name": "realtime", "litellm_params": {"model": "openai/gpt-realtime-mini", "api_key": "os.environ/OPENAI_API_KEY"}, "model_info": {"mode": "realtime"}},
    ],
    "litellm_settings": {
        "callbacks": callbacks,
        "cache": True,
        "cache_params": {"type": "redis", "host": "127.0.0.1", "port": redis_port},
    },
    "router_settings": {"redis_host": "127.0.0.1", "redis_port": redis_port},
    "general_settings": {
        "master_key": "os.environ/LITELLM_MASTER_KEY",
        "database_url": "os.environ/DATABASE_URL",
        "store_model_in_db": True,
        "request_tag_mappings": [{"key": "qa.tenant", "tag_prefix": "tenant:"}],
        "plugins": [{"name": "qa-plugin", "url": f"{REC}/p"}],
        "pass_through_endpoints": [
            {"path": "/relay/forward", "target": chat, "headers": dict(auth_header), "forward_headers": True, "auth": True},
            {"path": "/relay/plain", "target": chat, "headers": dict(auth_header), "auth": True},
            {"path": "/relay/preserve", "target": chat, "headers": dict(auth_header), "forward_headers": True, "preserve_trace_context": True, "auth": True},
            {"path": "/relay/cfgbag", "target": chat, "headers": {**auth_header, "baggage": "route.cfg=qa-route-baggage"}, "forward_headers": True, "auth": True},
            {"path": "/relay/cfgtp", "target": chat, "headers": {**auth_header,
                "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01", "tracestate": "vendor=route",
                "baggage": "route.cfg=qa-route-tp"}, "forward_headers": True, "auth": True},
        ],
    },
    "mcp_servers": {
        "qa_math": {"url": "http://127.0.0.1:24141/mcp", "transport": "http"},
        "qa_math_xh": {"url": "http://127.0.0.1:24141/mcp", "transport": "http", "extra_headers": ["traceparent", "baggage"]},
    },
}
if missing:
    cfg["general_settings"]["missing_session_id"] = missing
if source == "cfg":
    cfg["environment_variables"] = {"OTEL_IGNORE_CONTEXT_PROPAGATION": "true"}
elif source.startswith("cfgval:"):
    cfg["environment_variables"] = {"OTEL_IGNORE_CONTEXT_PROPAGATION": source.split(":", 1)[1]}
with open(out, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print(out)
