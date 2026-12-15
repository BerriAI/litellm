Abstraction / Routing logic for OpenAI's `/v1/realtime` endpoints.

Supported endpoints:
- WebSocket: `/v1/realtime` (with `intent=transcription` for transcription-only sessions)
- HTTP: `/v1/realtime/client_secrets`, `/v1/realtime/transcription_sessions`

Supported providers: OpenAI, Azure OpenAI, Bedrock, Vertex AI, xAI, Gemini, Meta, Soniox, Gnani (WebSocket transcription)

DashScope supports Qwen-Audio 3.1 Flash and Plus through the `/v1/realtime` WebSocket endpoint. Use `dashscope/qwen-audio-3.1-realtime-flash` or `dashscope/qwen-audio-3.1-realtime-plus` with the DashScope API key. A workspace chat base such as `https://<workspace>.cn-beijing.maas.aliyuncs.com/compatible-mode/v1` also works. LiteLLM uses the workspace host and the DashScope Realtime path. Clients send the [DashScope Realtime events](https://help.aliyun.com/zh/model-studio/audio-realtime-websocket-access), including its flat `session.update` payload. The built-in rates are for China (Beijing).

For user-facing documentation and usage examples, see the litellm-docs repo.
