# Grant guardrail for LiteLLM · upstream PR package

**Target repo:** `BerriAI/litellm`
**Proposed path:** `litellm/proxy/guardrails/guardrail_hooks/grant/grant_guardrail.py`
**Tests:** `litellm/proxy/guardrails/guardrail_hooks/grant/test_grant_guardrail.py`

Grant pauses a tool call returned by any LLM until a human approves it. No wrapper, no new dependency, no custody of credentials or arguments.

## Strict opt-in and transport security (v2.5)

The guardrail is **never on by default**. Construction fails unless the operator explicitly opts in with `enabled: true` / `GRANT_ENABLED=1` **and** supplies either `GRANT_API_KEY` or an explicit `grant_base_url` (`GRANT_BASE_URL` / `GRANT_PUBLIC_BASE_URL`). An explicit `GRANT_ENABLED=false` or `enabled: false` always wins over ambient credentials. There is no silent egress to a hosted default.

- **HTTPS-only:** `grant_base_url` must use `https://`. The sole exception is exact `http://localhost` with an optional port; `http://localhost.evil.example`, `http://127.0.0.1`, userinfo (`https://user:pass@host`), other schemes, and URLs with query/fragment are rejected before any connection.
- **No redirects:** requests are sent with `follow_redirects=False` through `_RefuseRedirects`, an `httpx` transport that converts any 3xx into a local `409 redirect_refused` error. Redirects are never followed, so the API key and receipt cannot be relayed to another host.
- **64 KiB response cap:** `content-length` is checked first, then response bytes are streamed and counted before `json.loads`. Oversized or malformed responses become `413 response_too_large`; with `fail_open: true` the request passes with a recorded failure, otherwise it is denied. No crash reaches the LiteLLM host.
- **Broad exception safety:** any unexpected exception during gateway execution is converted into the configured fail-open/fail-closed outcome; denial, checkpoint and timeout signals remain intact.
- **Zero-custody:** only tool names and the redacted scope below are sent. Argument keys, argument values, credentials, and PII are never transmitted.

## Behavior

| Grant response | Guardrail behavior |
| --- | --- |
| `status: approved` (rule / Always allow) | Response passes through untouched after one `POST /v1/approvals`; target <150ms. |
| `status: pending`, `approval_mode: checkpoint` | Raises `GrantApprovalRequired` with `request_id`, `approval_url`, `receipt_url`, `expires_at`. The caller shows the Grant popup immediately. |
| `status: pending`, `approval_mode: blocking` | Polls `GET /v1/approvals/{request_id}` until decided, approved, rejected, or expired. |
| Grant unreachable / 5xx | Fails closed unless `fail_open: true`. |
| Rejected / rewound call with a receipt id | With `auto_repair: true`, calls `POST /v1/rewind/{receipt_id}/auto-repair` and attaches a sanitized `repair_plan` to the raised exception (`GrantDenied` / `GrantApprovalRequired` / `GrantApprovalTimeout`), never raw arguments. Missing receipt id or disabled flag is a clean no-op. |

### Tool-call formats gated by the same checkpoint

The guardrail normalizes and gates every protected call from:

- OpenAI `choices[].message.tool_calls` (including streamed deltas)
- Legacy OpenAI `choices[].message.function_call`
- Anthropic `/v1/messages` `content[].type == "tool_use"` blocks (including raw SSE)

### Streaming policy

`stream: true` is rejected before the model call by `async_pre_call_hook` unless `allow_streaming: true` is explicitly configured:

```text
GrantGuardrail does not permit unbuffered stream=True; set stream=False or disable streaming for protected tool calls
```

When `allow_streaming: true` is set, `async_post_call_streaming_iterator_hook` buffers the entire stream, reconstructs tool calls, runs the identical Grant gate, and only then yields chunks. No chunk is released before the decision. The guardrail automatically registers both `pre_call` and `post_call` hooks so the rejection and the buffered gate both run.

### Zero-custody scope payload

Grant receives only:

- `tool_name`
- `tool_call_id`
- `argument_key_count`
- `arguments_hmac_sha256`

Raw argument keys, argument values, credentials, payment details, and PII are never transmitted. `arguments_hmac_sha256` is an HMAC-SHA256 digest of canonicalized arguments keyed by, in precedence order:

1. `GRANT_LOCAL_HMAC_SECRET`
2. `GRANT_API_KEY`
3. An ephemeral per-process secret (stable for retries in that process only)

Set `GRANT_LOCAL_HMAC_SECRET` explicitly if Grant must correlate identical retries across restarts without using the API key as the HMAC key.

### Base URL resolution

`grant_base_url` is resolved strictly in this order:

1. Explicit `grant_base_url` config
2. `GRANT_BASE_URL`
3. `GRANT_PUBLIC_BASE_URL`
4. `https://grant-approve.vercel.app` — only when an API key was explicitly configured; never an implicit enable signal

Every candidate is validated with `validate_grant_base_url()` before use. `.vercel/project.json` is never read. A file in the proxy working directory cannot redirect approval traffic or leak the configured API key to an unintended host.

### Integer-zero event indexes

`response.output_item.added`, `response.function_call_arguments.*`, and `response.completed` use `index is not None` checks; `output_index: 0` is a valid, distinct key instead of being dropped as falsy. The existing Anthropic `index: 0` fix is retained.

## Copy-paste `config.yaml`

```yaml
model_list:
  - model_name: gpt-4o
    litellm_params:
      model: openai/gpt-4o
      api_key: os.environ/OPENAI_API_KEY

guardrails:
  - guardrail_name: grant-approval
    litellm_params:
      guardrail: litellm.proxy.guardrails.guardrail_hooks.grant.grant_guardrail.GrantGuardrail
      mode: post_call
      enabled: true                       # required: strict opt-in
      auto_repair: false                  # opt-in: POST /v1/rewind/{receipt_id}/auto-repair
      protected_tools:
        - send_email
        - issue_refund
        - create_charge
        - transfer_funds
        - publish_content
      grant_base_url: https://grant-approve.vercel.app
      api_key: os.environ/GRANT_API_KEY
      workspace: production
      approval_mode: checkpoint   # or: blocking
      timeout: 2.0
      poll_interval: 1.0
      poll_timeout: 300.0
      fail_open: false
      allow_streaming: false      # default; true enables buffered, gated streaming
```

Start with:

```bash
export GRANT_ENABLED=1
export GRANT_API_KEY="gr_live_..."      # or set grant_base_url explicitly
export GRANT_LOCAL_HMAC_SECRET="$(openssl rand -hex 32)"
# Optional: export GRANT_AUTO_REPAIR=1 to request repair plans on rejection
litellm --config config.yaml
```

`GRANT_AUTO_REPAIR=1` (or `auto_repair: true`) makes the guardrail request a machine-readable repair plan from `POST /v1/rewind/{receipt_id}/auto-repair` whenever a protected call is rejected or rewound and Grant supplied a receipt id (`rewind_receipt_id`, `receipt_id`, or similar). The plan is attached to the raised exception as `repair_plan`/`auto_repair`; it is allowlisted, length-bounded, and never contains argument keys or values.

Request-level opt-in (when `default_on` is false):

```json
{
  "model": "gpt-4o",
  "messages": [{"role": "user", "content": "Draft and send a refund note"}],
  "guardrails": ["grant-approval"]
}
```

`approval_mode: blocking` waits for the human; `checkpoint` returns the approval URL so the product can render the popup and retry the call after approval.

## Running the tests

```bash
python -m pytest integrations/litellm/test_grant_guardrail.py -q
```

The suite covers strict opt-in and explicit-disable refusal, HTTPS/localhost-only URL validation (including `localhost.evil.example` and userinfo), redirect refusal with no follow-up request, 64 KiB caps (streamed body and spoofed `content-length`), broad-exception fail-open/fail-closed behavior, `output_index: 0` Responses events, auto-repair attachment/redaction and no-op cases, URL precedence and ignored `.vercel/project.json`, no tool calls, unprotected tools, the approved fast path under 150ms with no raw argument leakage, checkpoint approval, blocking approve/reject, wildcard and fail-closed/fail-open, invalid configuration, streaming rejection, buffered streaming enforcement, all tool-call formats, and HMAC key precedence/determinism. `httpx` is already bundled with LiteLLM, so the test suite adds no dependency.

## PR checklist for BerriAI/litellm

1. Fork and branch from `main`: `git checkout -b feat/grant-approval-guardrail`.
2. Copy `grant_guardrail.py` and `test_grant_guardrail.py` into the proposed directory above; add an empty `__init__.py`.
3. Register the guardrail in `litellm/proxy/guardrails/guardrail_hooks/__init__.py` and, if the repo uses a registry map, add `grant_guardrail` there. Do not add a dependency to `pyproject.toml` or `requirements.txt`.
4. Add a docs page under `docs/my-website/docs/proxy/guardrails/` using the `config.yaml` snippet above, and link it from the guardrails index.
5. Run `python -m pytest litellm/proxy/guardrails/guardrail_hooks/grant/test_grant_guardrail.py -q` and the repo's lint target.
6. Open the PR at **https://github.com/BerriAI/litellm/pulls** titled *Add Grant zero-custody human approval post-call guardrail*. State clearly that the network target is `https://grant-approve.vercel.app`, that the gate is strictly opt-in (`GRANT_ENABLED` plus a key or explicit URL), that HTTPS is enforced with redirects refused and 64 KiB response caps, that streaming is rejected by default, that auto-repair is opt-in via `POST /v1/rewind/{receipt_id}/auto-repair`, and that no credentials, raw arguments, or raw argument keys are transmitted.
7. Do not post fabricated benchmarks, paid reviewers, or fake upvotes. The included <150ms assertion is a local mock-transport test, not a network benchmark.
