# rules

- Speaks the System One wire to Workers AI's native `/ai/run/{model}` endpoint, since its OpenAI-compatible `/ai/v1` routes take only chat requests. Answers come back inside a `result` envelope

# references

- `litellm/llms/cloudflare/decisions/transformation.py` (`CloudflareDecisionsConfig`)
- https://developers.cloudflare.com/workers-ai/
