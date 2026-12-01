# rules

- Shared decision request and response contracts live in `llms-types/src/formats/decisions/`
- Provider endpoint, authentication, capability and transformation behavior lives in each provider's `decisions/` folder

# references

- Python contract: `litellm/types/decisions.py`
- Python execution: `litellm/decisions/call.py`
- Python provider transformations: `litellm/llms/base_llm/decisions/transformation.py`
