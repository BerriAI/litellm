"""Write the proxy config for one leg. mode: set | unset | env | bad5 | badmap."""
import sys

import yaml

leg, mode, out = sys.argv[1], sys.argv[2], sys.argv[3]
redis_port = 24601 if leg == "base" else 24602
keys = [
    "spend_logs_metadata.cost_center",
    "spend_logs_metadata.guardrail_decision",
    "spend_logs_metadata.guardrail_echo",
    "spend_logs_metadata.guardrail.rule",
    "spend_logs_metadata.post_decision",
    "spend_logs_metadata.stream_decision",
    "spend_logs_metadata.key_tag",
    "spend_logs_metadata.count",
    "spend_logs_metadata.dotted\\.key",
]
otel = {}
if mode in ("set", "setenv"):
    otel = {"server_span_metadata_keys": keys}
elif mode == "bad5":
    otel = {"server_span_metadata_keys": 5}
elif mode == "badmap":
    otel = {"server_span_metadata_keys": {"spend_logs_metadata.cost_center": True}}
oai = "os.environ/OPENAI_API_KEY"
config = {
    "model_list": [
        {"model_name": "gpt-real", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": oai}},
        {"model_name": "claude-real", "litellm_params": {"model": "anthropic/claude-haiku-4-5", "api_key": "os.environ/ANTHROPIC_API_KEY"}},
        {"model_name": "emb-real", "litellm_params": {"model": "openai/text-embedding-3-small", "api_key": oai}},
        {"model_name": "mod-real", "litellm_params": {"model": "openai/omni-moderation-latest", "api_key": oai}},
        {"model_name": "rt-real", "litellm_params": {"model": "openai/gpt-realtime-mini", "api_key": oai}},
        {"model_name": "tts-real", "litellm_params": {"model": "openai/gpt-4o-mini-tts", "api_key": oai}},
        {"model_name": "img-real", "litellm_params": {"model": "openai/gpt-image-1", "api_key": oai}},
    ],
    "litellm_settings": {
        "callbacks": ["otel"],
        "cache": False,
    },
    "callback_settings": {"otel": otel} if otel else {},
    "router_settings": {"redis_host": "127.0.0.1", "redis_port": redis_port},
    "general_settings": {
        "master_key": "os.environ/LITELLM_MASTER_KEY",
        "database_url": "os.environ/DATABASE_URL",
        "store_model_in_db": True,
        "artifacts_enabled": True,
        "pass_through_endpoints": [
            {
                "path": "/qa-pt/chat",
                "target": "https://api.openai.com/v1/chat/completions",
                "headers": {"Authorization": "bearer os.environ/OPENAI_API_KEY"},
                "auth": True,
                "guardrails": {"qa-decision": None},
            }
        ],
    },
    "files_settings": [{"custom_llm_provider": "openai", "api_key": oai}],
    "finetune_settings": [{"custom_llm_provider": "openai", "api_key": oai}],
    "mcp_servers": {"qa_echo": {"url": "http://127.0.0.1:24650/mcp", "transport": "http"}},
    "guardrails": [
        {"guardrail_name": "qa-decision", "litellm_params": {"guardrail": "qa_guardrails.DecisionGuardrail", "mode": "pre_call", "default_on": True}},
        {"guardrail_name": "qa-post", "litellm_params": {"guardrail": "qa_guardrails.PostDecisionGuardrail", "mode": "post_call", "default_on": True}},
        {"guardrail_name": "qa-stream-end", "litellm_params": {"guardrail": "qa_guardrails.StreamEndGuardrail", "mode": "post_call"}},
        {"guardrail_name": "qa-mcp-result", "litellm_params": {"guardrail": "qa_guardrails.McpResultGuardrail", "mode": "post_mcp_call", "default_on": True}},
        {"guardrail_name": "qa-mcp", "litellm_params": {"guardrail": "qa_guardrails.McpDecisionGuardrail", "mode": "pre_mcp_call", "default_on": True}},
    ],
}
if not config["callback_settings"]:
    del config["callback_settings"]
with open(out, "w") as f:
    yaml.safe_dump(config, f, sort_keys=False)
print(open(out).read() if "-v" in sys.argv else out)
