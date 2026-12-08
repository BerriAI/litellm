# rules

- Sends the OpenAI Decisions wire through the gateway, without prompt-cache options, developer or system messages, or JSON input
- The gateway's charge in `provider_metadata.gateway` is the call's cost. Cache counts come from the provider that served the call, and only when its input token count matches the gateway's

# references

- `litellm/llms/vercel_ai_gateway/decisions/transformation.py` (`VercelAIGatewayDecisionsConfig`)
- `litellm/llms/vercel_ai_gateway/chat/transformation.py` (`_get_openai_compatible_provider_info`, for the base and key)
