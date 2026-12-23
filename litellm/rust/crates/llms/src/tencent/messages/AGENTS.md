# rules

- Reuse Anthropic Messages shaping, reasoning translation, and history cleanup
- Use Tencent credentials and endpoints, and strip billing system blocks
- Read the key from the call, then `TENCENT_API_KEY`, then `litellm.api_key`, and never from Anthropic's variables
- Send no `anthropic-beta`, since Python's beta config has no Tencent column
- Accept a root, versioned base, chat endpoint, or complete Messages endpoint

# references

- Python counterpart `litellm/llms/tencent/messages/transformation.py` (`TencentAnthropicMessagesConfig`)
- https://www.tencentcloud.com/document/product/1300/80632
- https://cloud.tencent.com/document/product/1823/132246
