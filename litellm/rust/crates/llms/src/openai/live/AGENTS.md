# rules

- Format spec lives in `llms-types/src/formats/live/AGENTS.md`
- The Live endpoint is derived from the deployment's HTTP API base: same host, `wss://` for `https://`, path `/v1/live/sessions`

# references

- Python counterpart: `litellm/llms/openai/live/handler.py` `OpenAILiveSessions.openai_upstream`
