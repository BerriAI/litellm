# rules

- OpenCode Go's Messages API: Anthropic shaping, billing system blocks stripped, `anthropic-beta` sent unfiltered
- A base on OpenCode's own host is moved to that service's Anthropic path. Any other base is used as given
- The OpenCode key always replaces a forwarded `authorization`, and a call without one is refused
- Only models whose first `supported_endpoints` entry in the cost map is `/v1/messages` are served here. Python reads that before the call, so the gateway, which has no such lookup, leaves OpenCode Go to Python
- `x-opencode-session` is set by the Python host with the other affinity headers

# references

- Python counterpart `litellm/llms/opencode/messages/transformation.py` (`OpenCodeGoMessagesConfig`)
