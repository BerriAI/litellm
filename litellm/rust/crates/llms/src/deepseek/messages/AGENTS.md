# rules

- DeepSeek's Anthropic-compatible host: reuses `anthropic/messages` shaping with `x-api-key` auth
- Reads the key from the call, then `DEEPSEEK_API_KEY`, then `litellm.api_key`, and sends the call without one when it finds none
- Sends no `anthropic-beta`, since Python's beta config has no DeepSeek column
- Passes DeepSeek's own effort levels in `output_config.effort`, moves `reasoning_effort` there and refuses any other level, except for a model the model map lists without reasoning, which gets Anthropic's translation
- Drops the explicit `type: custom` tool discriminator and Claude Code billing system blocks, which DeepSeek rejects
- Peels OpenAI-style suffixes off a configured base before appending `/anthropic/v1/messages`
- Unless the request disables thinking or leaves it unset with effort `none`, prepends an empty unsigned `thinking` block to each assistant turn after the last turn that is neither an assistant turn nor a tool-result-only user turn, since DeepSeek's thinking mode answers 400 to an open tool-loop turn without one. Earlier turns are sent as given

# references

- Python counterpart `litellm/llms/deepseek/messages/transformation.py` (`DeepSeekAnthropicMessagesConfig`)
- https://api-docs.deepseek.com/guides/anthropic_api
