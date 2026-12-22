"""mkconfig.py <variant> <side a|b> <out.yaml>: the rig config, identical across sides except per-side ports."""
import sys
import yaml

variant, side, out = sys.argv[1], sys.argv[2], sys.argv[3]
OREC = 24706 if side == "a" else 24707
PREC = 24708 if side == "a" else 24709
MCP = 24710 if side == "a" else 24711
BH = 24730
WIRE = f"http://127.0.0.1:{PREC}/v1"

KEYS = [
    "spend_logs_metadata.caller_tag",
    "spend_logs_metadata.gr_decision",
    "spend_logs_metadata.gr_detail.rule",
    "spend_logs_metadata.gr_num",
    "spend_logs_metadata.gr_flag",
    "spend_logs_metadata.gr_list",
    "spend_logs_metadata.during_decision",
    "spend_logs_metadata.post_decision",
    "spend_logs_metadata.stream_decision",
    "spend_logs_metadata.post_mcp_decision",
    "spend_logs_metadata.key_tag",
    "spend_logs_metadata.team_tag",
    "spend_logs_metadata.dot\\.key",
    "spend_logs_metadata.long",
]


def m(name, model, **extra):
    p = {"model": model, "api_key": "os.environ/OPENAI_API_KEY", "api_base": WIRE}
    p.update(extra)
    return {"model_name": name, "litellm_params": p}


models = [
    m("gpt-real", "openai/gpt-4o-mini"),
    m("emb", "openai/text-embedding-3-small"),
    m("mod", "openai/omni-moderation-latest"),
    m("tts", "openai/gpt-4o-mini-tts"),
    m("stt", "openai/whisper-1"),
    m("img", "openai/gpt-image-1"),
    m("gpt-direct", "openai/gpt-4o-mini", api_base="https://api.openai.com/v1"),
    m("slow", "openai/gpt-4o-mini", api_base=f"http://127.0.0.1:{BH}/v1", timeout=4, max_retries=0),
    m("badkey", "openai/gpt-4o-mini", api_key="<redacted>", max_retries=0),
    {"model_name": "rt", "litellm_params": {"model": "openai/gpt-realtime-mini", "api_key": "os.environ/OPENAI_API_KEY"}},
]
for e in models:
    if e["model_name"] in ("stt", "tts"):
        e["model_info"] = {"mode": "audio_transcription" if e["model_name"] == "stt" else "audio_speech"}
    if e["model_name"] == "emb":
        e["model_info"] = {"mode": "embedding"}

guardrails = [
    {"guardrail_name": "rig-pre", "litellm_params": {"guardrail": "rigguard.RigPre", "mode": "pre_call", "default_on": True}},
    {"guardrail_name": "rig-during", "litellm_params": {"guardrail": "rigguard.RigDuring", "mode": "during_call", "default_on": True}},
    {"guardrail_name": "rig-post", "litellm_params": {"guardrail": "rigguard.RigPost", "mode": "post_call", "default_on": True}},
    {"guardrail_name": "rig-stream-end", "litellm_params": {"guardrail": "rigguard.RigStreamEnd", "mode": "post_call"}},
    {"guardrail_name": "rig-mcp-pre", "litellm_params": {"guardrail": "rigguard.RigMcpPre", "mode": "pre_mcp_call", "default_on": True}},
    {"guardrail_name": "rig-mcp-post", "litellm_params": {"guardrail": "rigguard.RigMcpPost", "mode": "post_mcp_call", "default_on": True}},
]

otel = {"exporter": "http/json", "endpoint": f"http://127.0.0.1:{OREC}"}
callbacks = ["otel", "rigguard.probe_instance"]
if variant == "set" or variant == "noguard":
    otel["server_span_metadata_keys"] = KEYS
elif variant == "yaml-string":
    otel["server_span_metadata_keys"] = "spend_logs_metadata.caller_tag, spend_logs_metadata.gr_decision"
elif variant == "yaml-null":
    otel["server_span_metadata_keys"] = None
elif variant == "yaml-int":
    otel["server_span_metadata_keys"] = 5
elif variant == "yaml-bad-entries":
    otel["server_span_metadata_keys"] = ["caller_tag", "spend_logs_metadata.", 7, "spend_logs_metadata.gr_decision"]
elif variant == "yaml-wins":
    otel["server_span_metadata_keys"] = ["spend_logs_metadata.gr_decision"]

cfg = {
    "model_list": models,
    "litellm_settings": {"callbacks": callbacks, "num_retries": 0, "request_timeout": 60},
    "callback_settings": {"otel": otel},
    "general_settings": {
        "master_key": "os.environ/LITELLM_MASTER_KEY",
        "database_url": "os.environ/DATABASE_URL",
        "proxy_batch_write_at": 2,
        "artifacts_enabled": True,
        "pass_through_endpoints": [
            {
                "path": "/pt-chat",
                "target": f"http://127.0.0.1:{PREC}/v1/chat/completions",
                "auth": True,
                "headers": {"Authorization": "bearer os.environ/OPENAI_API_KEY"},
                "guardrails": {"rig-pre": {}},
            },
            {
                "path": "/pt-noguard",
                "target": f"http://127.0.0.1:{PREC}/v1/chat/completions",
                "auth": True,
                "headers": {"Authorization": "bearer os.environ/OPENAI_API_KEY"},
            },
        ],
    },
    "mcp_servers": {"rig_mcp": {"url": f"http://127.0.0.1:{MCP}/mcp", "transport": "http", "server_id": "rig-mcp-srv"}},
    "router_settings": {"disable_cooldowns": True},
    "files_settings": [{"custom_llm_provider": "openai", "api_key": "os.environ/OPENAI_API_KEY", "api_base": WIRE}],
    "finetune_settings": [{"custom_llm_provider": "openai", "api_key": "os.environ/OPENAI_API_KEY", "api_base": WIRE}],
}
if not variant.startswith("noguard"):
    cfg["guardrails"] = guardrails
else:
    cfg["general_settings"]["pass_through_endpoints"] = [cfg["general_settings"]["pass_through_endpoints"][1]]
if variant == "baggage-collide":
    otel["server_span_metadata_keys"] = KEYS
    otel["baggage_metadata_keys"] = ["requester_metadata.spend_logs_metadata.gr_decision"]
if variant.startswith("phoenix"):
    cfg["litellm_settings"]["callbacks"] = (["arize_phoenix", "otel"] if variant == "phoenix-otel-yaml" else ["arize_phoenix"]) + ["rigguard.probe_instance"]
    if variant in ("phoenix-yaml", "phoenix-otel-yaml"):
        otel["server_span_metadata_keys"] = KEYS
if variant == "v1":
    cfg["litellm_settings"]["callbacks"] = ["otel", "rigguard.probe_instance"]
    cfg.pop("callback_settings")

with open(out, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print("wrote", out)
