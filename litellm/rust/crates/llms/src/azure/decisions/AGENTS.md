# rules

- Reuses `openai/decisions` for the wire and its flags, sent to the resource's `/openai/v1/decisions` with the deployment name as `model`
- The key goes in `api-key`, a caller's own `api-key` header is replaced by it. A call without a key gets an Entra ID token only Python mints, so the route declines it

# references

- `litellm/llms/azure/decisions/transformation.py` (`AzureDecisionsConfig`)
- `litellm/llms/azure/common_utils.py` (`get_base_azure_url`, `base_validate_azure_environment`)
