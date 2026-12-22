live-pr-risk at head 6a2b90d1a5d (base e67311043e9), PR #58693

Rig: base and head proxies side by side on a Linux VM, 4 workers each, own Postgres each, LITELLM_OTEL_V2=true, the otel callback exporting OTLP http/json straight to one Jaeger 1.62 per side, spans read back through the Jaeger API. Real OpenAI gpt-4o-mini, text-embedding-3-small, omni-moderation-latest, tts-1, whisper-1, gpt-realtime-mini client secrets, Files and Batches, with a forwarding recorder in front of OpenAI on each side. A local streamable HTTP MCP server. Synthetic default_on guardrails: pre_call writes gr_decision and gr_detail.rule (blocks tags that start with block-), during_call writes during_decision, post_call writes post_decision, a stream-end hook writes stream_decision, pre_mcp_call writes mcp_decision and gr_decision. The virtual key carries spend_logs_metadata key_tag and its team team_tag. Set config lists 9 keys.

Finding 1: on generic and /openai pass-through, the caller's x-litellm-spend-logs-metadata header replaces what the pre-call guardrail wrote before the server span is stamped.

Request (head, set):
  POST /lpr93-pt  (and POST /openai/v1/chat/completions)
  x-litellm-spend-logs-metadata: {"caller_tag": "<tag>", "caller_private": "unlisted", "gr_decision": "forged-<tag>"}
  body {"model": "gpt-4o-mini", "max_tokens": 5, "messages": [...]}

Server span, listed attributes:
  base e67311043e9: none (16 of 16 requests)
  head 6a2b90d1a5d: caller_tag=<tag>, gr_decision=forged-<tag>, key_tag=from-key, team_tag=from-team, no gr_detail.rule (16 of 16 requests)
  merged tree (main caf565a56e7 + head): the same, 2 of 2
  head without the header: gr_decision=allow:, gr_detail.rule=pii (the guardrail's values)
Spend row on both base and head: the header values with the forged gr_decision (main #59402 behavior, unchanged by this PR).

The PR's own integration file at this head:
  tests/integration/observability/test_otel_server_span_metadata_keys.py: 92 passed, 8 failed; rerun of the 8: 4 passed (load flakes), 4 failed again:
  test_every_route_stamps_the_values_its_guardrails_left[pass-through-success|pass-through-failure|openai pass-through-success|openai pass-through-failure]
  assert [{'litellm.metadata.spend_logs_metadata.caller_tag': 'tag-...'}] == [{'litellm.metadata.spend_logs_metadata.gr_decision': 'allow:', 'litellm.metadata.spend_logs_metadata.gr_detail.rule': 'pii'}]

Setting unset (base vs head): 38 complete request pairs identical on status, x-litellm-applied-guardrails, response header names, span names and attribute keys; 38 spend rows with identical spend_logs_metadata; 38 vs 38 outbound OpenAI requests with identical method, path, header names and body shape; no litellm.metadata.spend_logs_metadata.* attribute on any head span. With it set, 45 vs 45 outbound OpenAI requests matched the same way. Files, batches, pass-through, realtime secret, paused Postgres and Jaeger-down legs: 25 more pairs identical.

Setting set: every non-stamp observable matched base on 55 complete pairs (ids in auth span names aside); head stamped only the server span; 14 concurrent burst requests across 4 workers each carried only their own values; bad keys (401) stamped nothing; paused Postgres and a stopped Jaeger gave the same statuses as base.
