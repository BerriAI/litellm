# rules

- Reuse the Anthropic Messages dialect and reply, since Google relays the first-party API. The requested `anthropic-version` decides which sampling params survive on any base, not only on Anthropic's own hosts
- An `api_key` is a Google access token and is sent as is. Without one the call logs in to Google from `vertex_credentials` or application default credentials, and never from `VERTEXAI_*` settings
- Never send a login's token to a base the client chose or to one that is not `https://claude.googleapis.com`
- Always replace the caller's `x-api-key`, `authorization` and `anthropic-workspace-id`
- The default base needs a workspace. A deployment that names its own project or workspace ignores `ANTHROPIC_GOOGLE_CLOUD_BASE_URL`

# references

- Python counterpart `litellm/llms/anthropic_google_cloud/messages/transformation.py` (`AnthropicGoogleCloudMessagesConfig`) and `litellm/llms/anthropic_google_cloud/common_utils.py`
- Google login, `../../../../auth-gcp/AGENTS.md`
- https://platform.claude.com/docs/en/build-with-claude/claude-on-google-cloud
