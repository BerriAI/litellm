# Check Point AI Guardrails

Screens LiteLLM proxy calls with Check Point's `POST /llm/v1/screen`. A `block` verdict fails the call with HTTP 400, and a `mitigate` verdict rewrites the request or the answer. It runs on every endpoint LiteLLM has a guardrail translation for (Chat Completions, Anthropic Messages, the Responses API, Gemini `generateContent`, and others), streamed or not. Check Point always screens a Chat Completions view of the call, and the translation writes any rewrite back in the client's format.

## Configuration

```yaml
guardrails:
  - guardrail_name: checkpoint
    litellm_params:
      guardrail: checkpoint
      mode: [pre_call, post_call]
      default_on: true
      api_key: os.environ/CHECKPOINT_API_KEY
      project_id: os.environ/CHECKPOINT_PROJECT_ID
```

| Setting | When omitted |
| --- | --- |
| `api_key` | Reads `CHECKPOINT_API_KEY`. If both are unset, the request has no `Authorization` header, for a self-hosted gateway that accepts that. |
| `api_base` | Reads `CHECKPOINT_API_BASE`, then uses `https://api.lakera.ai`. |
| `project_id` | Reads `CHECKPOINT_PROJECT_ID`, then uses the gateway's default project. The project, and with it the policy, never comes from the client. |
| `timeout` | 60 seconds. |
| `unreachable_fallback` | `fail_closed`: a network error, a timeout, or a 502, 503, or 504 from Check Point fails the call with HTTP 502. `fail_open` lets the call through unscreened. |
| `fail_on_error` | `true`: any other screening failure, such as a wrong key or a rewrite that can't be applied, fails the call with HTTP 502. `false` lets it through unscreened. |
| `streaming_buffer_until_moderated` | `true`: a streamed answer is held until it has been screened. `false` streams it live and screens it at the end, so a block or rewrite comes too late. |
| `extra_headers` | Only `chkp-*` client headers are forwarded. Add header names or glob patterns to forward more. |
| `metadata` | No labels. Otherwise labels added to every screening's metadata, for filtering Check Point's request logs. |

Every call that passes unscreened is logged at critical level, and a block verdict always blocks.

## Modes

`pre_call` screens the request and forwards the rewritten messages and tools. `post_call` screens the request together with the answer and returns the rewritten answer texts and tool calls. A rewrite of a different shape fails the call. `during_call` isn't supported because a rewrite would race the provider call.

Check Point needs the whole conversation, so the guardrail refuses to start when `skip_system_message_in_guardrail`, `skip_tool_message_in_guardrail`, or `scan_only_tool_results` is set on it or globally.

## Streaming

The guardrail screens each stream once, when it ends. With the default buffering, the client receives nothing until the verdict. A block ends the stream with an in-stream error, and a rewrite is written into the stream. A rewrite the endpoint can't write into the stream, such as one that drops a tool call, ends the stream with an error instead of sending the original answer.

## What Check Point receives

Besides the request and the answer, each screening carries `gateway: "litellm"`, the client's `chkp-*` headers and those `extra_headers` matches, and metadata with the configured labels and the identity LiteLLM authenticated (key alias, user, team, org, end user, `litellm_call_id`, and `guardrail_name`). A header whose name contains `auth`, `token`, `key`, `secret`, `cookie`, or `password` is never forwarded. Credentials, routing, and callback state in LiteLLM's request data never reach Check Point.

Clients describe themselves with `chkp-*` headers, such as `chkp-agent-id`, `chkp-parent-agent-id`, `chkp-conversation-id`, `chkp-integration`, and `chkp-metadata`. They are context for Check Point's logs and can't change the project or the policy.

Each verdict's `screening_id` reaches the client in the `x-litellm-guardrail-scan-id` response header and in the error body of a blocked call.
