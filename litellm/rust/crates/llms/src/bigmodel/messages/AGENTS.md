# rules

- Reuse Anthropic Messages shaping and history cleanup, but send `reasoning_effort`, `output_config.effort` and `temperature` as given, since GLM reads them itself
- Always replace the caller's `x-api-key`, `authorization` and `anthropic-version`. The BigModel key goes in `x-api-key`, and no feature beta is added
- Reduce `cache_control` to its `{"type": ...}` core, and strip billing system blocks
- A model that always thinks gets adaptive thinking at the lowest effort in place of `thinking: {"type": "disabled"}`
- Usage always names `web_fetch_requests` once it has a `server_tool_use`, since strict Anthropic clients require it
- Accept any BigModel base (root, chat, coding, Responses or Messages path) and keep its query

# references

- Python counterpart `litellm/llms/bigmodel/messages/transformation.py` (`BigModelMessagesConfig`)
- https://docs.bigmodel.cn/cn/guide/develop/claude/introduction
