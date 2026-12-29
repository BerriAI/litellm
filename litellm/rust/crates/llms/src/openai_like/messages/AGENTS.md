# rules

- `JsonProviderMessagesConfig` serves every `litellm/llms/openai_like/providers.json` host that lists `/v1/messages`. The host's keys, base and `cache_control_ttl` constraint come from that file through `openai_like/json_loader.rs`, never from Rust
- A host that starts listing `/v1/messages` also needs a `LlmProviders` variant and a place in `REGISTRY_MESSAGES_PROVIDERS` in `litellm/rust_bridge/catalog.py`. Until then Python serves it. The gateway leaves these hosts to Python, since Rust does not price them
- The key is the call's, then the host's own secrets, then `litellm.api_key`, and it goes out as a bearer token. A forwarded `authorization` or `x-api-key` wins over it, and a call without any key is still sent
- `cache_control` is reduced to its portable `{"type": ...}` core unless the host's constraints accept a ttl
- None of these hosts answers `safeguards`, so the field and its beta leave together when the proxy classifies in the host's place or drop_params is set
- Python's `OpenAILikeAnthropicMessagesConfig`, a deployment's own `/v1/messages`, is not ported

# references

- Python counterpart `litellm/llms/openai_like/messages/transformation.py` (`OpenAILikeAnthropicMessagesConfig`, `JSONProviderAnthropicMessagesConfig`)
