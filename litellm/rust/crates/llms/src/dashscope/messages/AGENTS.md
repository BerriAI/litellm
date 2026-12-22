# rules

- DashScope's Anthropic-compatible Messages API: Anthropic shaping with the key in `x-api-key`, billing system blocks stripped and `anthropic-beta` never sent
- Python picks this config only for a base that names `/apps/anthropic` or is a bare DashScope host. Every other base, the default included, goes to Chat Completions, so the gateway, which knows only the model, leaves DashScope to Python
- Any base on a DashScope domain is moved to that domain's `/apps/anthropic`. Any other base is used as given
- Anthropic's own environment credentials are never sent to DashScope

# references

- Python counterpart `litellm/llms/dashscope/messages/transformation.py` (`DashScopeAnthropicMessagesConfig`)
