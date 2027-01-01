# rules

- Send the native Messages payload to `/api/v1/messages` and relay Anthropic SSE
- Authenticate with a bearer token, never treat `x-api-key` as an OpenRouter credential
- Keep cache TTLs, routing fields, metadata, and provider usage extensions
- Strip first-party billing system blocks using the Anthropic helper
- A Claude model gets no thinking block it cannot verify, through the Anthropic strip, as Python's chat adapter drops them for an OpenRouter Claude deployment. Every other model gets each block and signature as it came

# references

- No Python counterpart: Python's `ProviderConfigManager.get_provider_anthropic_messages_config` has no config for `openrouter`
- https://openrouter.ai/docs/api/api-reference/anthropic-messages/create-messages
