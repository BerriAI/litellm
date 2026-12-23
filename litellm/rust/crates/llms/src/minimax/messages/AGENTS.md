# rules

- Reuse Anthropic Messages shaping and reasoning translation
- Use MiniMax credentials and endpoints, and strip billing system blocks
- Read the key from the call, then `MINIMAX_API_KEY`, then `litellm.api_key`, and never from Anthropic's variables
- Send no `anthropic-beta`, since Python's beta config has no MiniMax column

# references

- Python counterpart `litellm/llms/minimax/messages/transformation.py` (`MinimaxMessagesConfig`)
- Upstream contract in `llms-types/src/providers/minimax/AGENTS.md`
