# rules

- `BaseDecisionsConfig` is one trait, as for every format but Messages. Its defaults are the System One wire, so a System One provider overrides only its path, environment names, limits and flags
- A provider that speaks another wire overrides `transform_decisions_request` and `parse_response` and keeps writing from and reading into the IR
- Environment lookups take a `Lookup`, never the process environment, so a call reads the secrets its route resolved
- Response errors do not copy pydantic's validation text

# references

- `litellm/llms/base_llm/decisions/transformation.py`
