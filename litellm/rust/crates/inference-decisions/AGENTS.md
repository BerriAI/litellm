# rules

- Normalize the public decisions and systemone contracts, then orchestrate provider adapters
- Provider endpoints, auth, and wire transformations belong in `llms`; API data contracts belong in `llms-types`

# references

- Python execution: `litellm/decisions/call.py`
- Python provider adapters: `litellm/llms/openai/decisions/` and `litellm/llms/gemini/decisions/`
