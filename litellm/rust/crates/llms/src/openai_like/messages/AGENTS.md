# rules

- `JsonProviderMessagesConfig` serves every `litellm/llms/openai_like/providers.json` host that lists `/v1/messages`. The host's keys, base and `cache_control_ttl` constraint come from that file through `openai_like/json_loader.rs`, never from Rust
- A host that starts listing `/v1/messages` also needs a `LlmProviders` variant and a place in `REGISTRY_MESSAGES_PROVIDERS` in `litellm/rust_bridge/catalog.py`. Until then Python serves it. The gateway leaves these hosts to Python, since Rust does not price them
- The key is the call's, then the host's own secrets, then `litellm.api_key`, and it goes out as a bearer token. A forwarded `authorization` or `x-api-key` wins over it, and a call without any key is still sent
- `cache_control` is reduced to its portable `{"type": ...}` core unless the host's constraints accept a ttl
- None of these hosts answers `safeguards`, so the field and its beta leave together when the proxy classifies in the host's place or drop_params is set
- `DeploymentMessagesConfig` serves a deployment that lists `/v1/messages` in `model_info.supported_endpoints`, whatever its provider. The host decides that and sets `deployment_passthrough` in the call's settings, since only it sees `model_info`
- A deployment is sent its own key and base only, never a secret or `litellm.api_key`. Its thinking flags live in `DeploymentThinking`, apart from the model map's capabilities, because they do not touch `reasoning_effort` or legacy thinking
- The providers this covers are `DEPLOYMENT_PASSTHROUGH_PROVIDERS` in `litellm/rust_bridge/catalog.py`, each with a `LlmProviders` variant. The gateway does not read `model_info.supported_endpoints`, so it leaves these deployments to Python

# references

- Python counterpart `litellm/llms/openai_like/messages/transformation.py` (`OpenAILikeAnthropicMessagesConfig`, `JSONProviderAnthropicMessagesConfig`)
