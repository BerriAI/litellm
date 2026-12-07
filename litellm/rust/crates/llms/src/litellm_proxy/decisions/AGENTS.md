# rules

- Two configs, one per wire, since another LiteLLM proxy takes both. `/v1/decisions` uses `LiteLlmProxyDecisionsConfig`, `/v1/systemone` the config its `systemone_config` names
- Both pass on `drop_params`, audio and video, and read the hop's `x-litellm-response-cost` header as the call's cost. Confidence is optional, since the hop already checked it
- Box, audio and video questions are allowed unless the deployment turns them off, since the other proxy decides

# references

- `litellm/llms/litellm_proxy/decisions/transformation.py` (`LiteLLMProxyDecisionsConfig`, `LiteLLMProxySystemOneConfig`)
