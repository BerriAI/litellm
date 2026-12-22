# rules

- Reuse the Anthropic Messages transform, thinking and retry helpers. The workspace route takes the first-party request with a few edits
- `databricks-claude-*` and `system.ai.claude-*` models are served natively, and only on a workspace route Python recognizes. Python's `serves_api_base` decides that before a call reaches this adapter
- Credentials in order, a key, the `DATABRICKS_CLIENT_ID` and `DATABRICKS_CLIENT_SECRET` exchange, then the Databricks SDK. Only the Python host has the SDK, so a call that needs its login asks the host for it
- A model with two or more dots is a Unity Catalog model service and goes to `/ai-gateway/anthropic/v1/messages`, any other to `/serving-endpoints/anthropic/v1/messages`
- Always drop `container`. Drop web search, web fetch and code execution server tools only under `drop_params`
- Never relay `amazon-bedrock-invocationMetrics` from a stream event
- The gateway sends Databricks to Python, since it has no LiteLLM version to name in the `User-Agent` Databricks attributes usage by

# references

- Python counterpart `litellm/llms/databricks/messages/transformation.py` (`DatabricksAnthropicMessagesConfig`) and `litellm/llms/databricks/common_utils.py` (`DatabricksBase`)
- https://docs.databricks.com/aws/en/machine-learning/foundation-model-apis/api-reference
- https://docs.databricks.com/aws/en/dev-tools/auth/oauth-m2m
