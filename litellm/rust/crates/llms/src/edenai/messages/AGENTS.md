# rules

- Eden AI serves the Anthropic Messages API for every model in its catalog. Reuse Anthropic Messages shaping, reasoning translation and history cleanup, which Python's `JSONProviderAnthropicMessagesConfig` subclass inherits
- Reuse Anthropic beta header selection, billing system block stripping and the HTTP error retry
- Reuse `openai_like/messages` for the `/v1/messages` URL and the portable `cache_control` core
- Read the key from the call, then `litellm.api_key`, then `EDENAI_API_KEY`
- A key is required even when the caller forwards an Anthropic credential, which then goes out instead of the bearer key
- Report the per-request `cost` of a complete response. Streams carry no cost, so they fall back to the price map
- Not a native Messages route in Python, so no key hash stamp and no header scoped to native routes only goes out
- Eden AI answers no `safeguards`, so they and their beta leave when `drop_params` is set or the proxy classifies

# references

- Python counterpart `litellm/llms/edenai/messages/transformation.py` (`EdenAIAnthropicMessagesConfig`)
- https://www.edenai.co/docs/api-reference/anthropic-messages/create-anthropic-message
