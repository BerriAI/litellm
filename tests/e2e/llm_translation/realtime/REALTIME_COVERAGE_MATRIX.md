# Realtime e2e coverage

Live tests for the proxy realtime websocket endpoint (`/v1/realtime`). One
GA-speaking websocket client drives every provider; the proxy normalizes each
provider's stream into the OpenAI GA event schema, so the same assertions hold
across providers and only the model alias changes.

## What is asserted

For each configured provider, `test_text_conversation` checks the session
lifecycle (`session.created`, then `session.update` echoed by `session.updated`),
the canonical response sequence (`response.created`, `response.output_item.added`,
through `response.done`), that the streamed deltas reconstruct a non-empty
transcript, and that `response.done` carries normalized usage.

`test_tool_call_round_trip` checks the full tool path: the model emits a
normalized `response.function_call_arguments.done` with valid JSON arguments and
a matching `function_call` output item, the test sends a `function_call_output`
back, and the follow-up response incorporates the result (the temperature 72
appears). That raw-websocket tool path is the source of truth for tool calling.

The audio surfaces provision their own OpenAI and Azure deployments.
`TestRealtimeTranslation` streams the spoken weather question into
`/v1/realtime/translations` with French as the target and asserts translated
audio, a French transcript, and a billed spend row. `TestRealtimeLiveTranscription`
streams it into `/v1/realtime?intent=transcription` on gpt-live-transcribe and
asserts the deltas add up to the completed transcript and the session is billed.
`test_azure_ga_text_turn_is_answered_and_billed` guards a plain text turn over
the Azure GA deployment, spend row included

`test_pipecat_tool_smoke` is a realism layer through pipecat for openai, azure,
and gemini only (not vertex_ai: native-audio live is flaky under pipecat tool
calling while raw-ws tools pass; see pipecat-ai/pipecat#2544). Assertions are
coarse; raw-ws remains authoritative. Requires `pipecat-ai`.

Pipecat audio coverage lives in `test_realtime_pipecat_audio_e2e.py` (VAD / audio
I/O).

Gemini Live Avatar (`avatar` on the session, `output_modalities: ["video"]`,
`response.output_video.delta` events) has no e2e here: none of the provisioned
models is avatar-capable, and the only one that is, `vertex_ai/gemini-3.8-live`,
is served from the Vertex `eu` endpoint. It is covered by the unit tests in
`tests/unit/llms/gemini/realtime/test_gemini_realtime_transformation.py`
(`test_gemini_video_*`, `test_gemini_avatar_*`).

Gemini Live context window compression (`context_window_compression` on the
session), `litellm.session.go_away`, and `litellm.function_call.cancelled` (sent
only to a session that lists them in `litellm_events`) have no e2e here yet.
Google sends `goAway` 30 to 50 seconds before it ends a connection, which is
about 9 minutes in on the 10-minute Live models, and sends
`toolCallCancellation` when the user speaks over a pending tool call on
gemini-2.5-flash-native-audio, while the newer Live models never sent one in
QA. All three are covered by the unit tests in
`tests/unit/llms/gemini/realtime/test_gemini_realtime_transformation.py`
(`*compression*`, `*go_away*`, `*cancellation*`, `*litellm_events*`).

## Provisioning

The suite registers every provider's realtime deployment through `/model/new` at
session start (the `realtime_models` fixture) and deletes them on teardown, so it
never depends on a static or misconfigured gateway `model_list`. Each deployment
is created with `model_info.mode: realtime` and marker-unique names, and its
`litellm_params` point the credentials at `os.environ/*` refs the gateway resolves
at call time. The provider table below is the source of truth; edit `PROVIDERS` in
`realtime_client.py` to change a model or add one.

| provider | model alias | upstream model |
|----------|-------------|----------------|
| openai | `openai-realtime` | `openai/gpt-realtime-2` |
| azure | `azure-realtime` | `azure/gpt-realtime-1.5` (GA protocol) |
| gemini | `gemini-realtime` | `gemini/gemini-3.1-flash-live-preview` |
| vertex_ai | `vertex-realtime` | `vertex_ai/gemini-3.8-live` |
| bedrock | `bedrock-realtime` | `bedrock/amazon.nova-2-sonic-v1:0` |

xai (`xai/grok-4-1-fast`) is supported by the proxy but kept commented out in
`PROVIDERS` until it passes end-to-end here; re-enable it by uncommenting its entry.

Azure realtime translation is explicitly skipped pending investigation of intermittent
missing transcripts and does not count as qualified coverage. OpenAI translation and
other Azure realtime cases remain enabled. Per `tests/e2e/AGENTS.md`, the whole-suite proxy-liveness
probe hard-fails when no proxy answers, and a provider whose credentials or upstream
realtime model are missing on the gateway is likewise a hard failure, not a skip.
Give the gateway each provider's credentials to turn its tests green.

## Running

Start a proxy with the provider keys set in its environment (the suite registers
the deployments itself), then

```
uv run pytest tests/e2e/llm_translation/realtime/ -v
```

The whole suite hard-fails at setup when no proxy answers `GET /health/liveliness` at
`LITELLM_PROXY_URL` (default `http://localhost:4000`).
