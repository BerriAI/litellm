# rules

- One config in two formats, since another LiteLLM proxy takes both wires. `/v1/decisions` uses `LITELLM_PROXY_DECISIONS_CONFIG`, `/v1/systemone` the `LITELLM_PROXY_SYSTEMONE_CONFIG` its `systemone_config` names
- Both pass on `drop_params`, audio, video and PDFs, and read the hop's `x-litellm-response-cost` header as the call's cost. Confidence is optional, since the hop already checked it
- Box questions, audio, video and PDFs are allowed unless the deployment turns them off, since the other proxy decides

# references

- `litellm/llms/litellm_proxy/decisions/transformation.py` (`LiteLLMProxyDecisionsConfig`, `LiteLLMProxySystemOneConfig`)
