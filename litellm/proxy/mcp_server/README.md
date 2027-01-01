# Gateway catalog pagination

Tools, prompts, resources, and resource templates retain upstream page boundaries. Follow the gateway's opaque `nextCursor` until it is absent. Each request checks the caller's current access and tool permissions. A cursor can be replayed and can be sent to another replica serving the same configuration

Set the same nonempty `LITELLM_SALT_KEY` on every replica. Pagination state uses authenticated encryption with purpose-separated HKDF keys derived only from this value. The master key is never a fallback. Complete single-page lists and direct tool calls work without a salt key; a listing that needs continuation returns an actionable configuration error instead of truncated results. Some SDKs automatically list tools when validating a tool-call response, so those SDK calls also require a salt when that listing is paginated

Cursors expire ten minutes after the first page. Continuations do not extend that deadline. Rotating the salt invalidates all outstanding cursors; clients must start a new listing. During a rolling key change, replicas with different keys cannot accept each other's cursors. Coordinate the change across the fleet

A changed registry, caller scope, or available upstream revision requires a fresh listing. When an upstream exposes a string or integer `_meta.revision`, subsequent pages must retain it. Otherwise consistency follows that upstream's own cursor guarantees. Repeated upstream cursors and the existing upstream page limit stop traversal with an explicit error

Listing failures retain per-server outcome metadata. An incomplete upstream catalog cannot establish a bare tool-name route. Complete initial pages retain legacy bare-name routing. Use the server-prefixed names returned by the gateway for paginated catalogs

For a scoped rollout, keep the previous source build serving the control pool and send only selected clients to a separate candidate pool. All candidate replicas must share configuration and salt. Verify page one on one candidate replica and continuation on another, plus a fresh listing and tool call on the control pool. Do not mirror tool calls between pools

For rollback, stop sending new requests to the candidate pool, drain its in-flight operations, and return selected clients to the control pool. Clients must discard candidate cursors and start a fresh listing when crossing versions; older gateways do not validate these cursors. Keep the registry-revision migration installed when rolling back pagination. Verify a fresh listing and a tool call after switching pools

## Elicitation

Elicitation is disabled by default. Enable it per upstream in `config.yaml`; `allow_elicitation` is currently YAML-only and is not editable through the Admin UI or database-backed server API

```yaml
mcp_servers:
  interactive:
    url: https://mcp.example.com/mcp
    transport: http
    allow_elicitation: true
    timeout: 60
```

The downstream MCP client must advertise the requested form or URL capability during initialization. Use the gateway's legacy SSE endpoint (`/mcp/sse`) for the verified interactive form and URL relay path. The current Streamable HTTP endpoint (`/mcp`) can lose initialization state before a tool call, so even a client that advertised support receives an explicit elicitation error instead of an input request. Successful interactive relay over Streamable HTTP is not currently verified. Stateless calls and LLM tool bridges with no downstream MCP client also receive explicit errors

The relay wait uses the upstream server's existing `timeout` setting, or `LITELLM_MCP_CLIENT_TIMEOUT` (60 seconds by default). The enclosing tool call also retains its existing timeout. Unsupported modes, disconnects and relay failures return errors, never a fabricated user decline. Actual user accept, decline and cancel responses are preserved; cancellation stops the relay


## OAuth identity binding on API-managed servers

Upgrade every serving proxy replica before enabling identity binding through the API. Older replicas ignore the saved policy. During a rollback, keep affected MCP servers off older replicas until you verify that the rollback deployment enforces the policy.

A proxy admin can set `oauth_identity_binding` when creating or updating a gateway-managed per-user OAuth2 server with `POST` or `PUT /v1/mcp/server`. The field accepts the same settings as `mcp_servers` in YAML. The PUT response confirms the saved value. Admin list and detail responses include the policy. In deployments with a database read replica, the detail GET reflects the edit after the reader catches up. Gateway credential checks use the authoritative policy. Omitting the field on an update keeps the current policy. Sending `null` clears it.

Enabling `enforce` or changing the enforced identity check requires users with credentials from the previous policy to sign in again. Switching to `audit` lets connected users continue and logs identity-check failures during sign-in and refresh.

## Team attribution on passthrough MCP servers

Set `general_settings.mcp_passthrough_trust_team_header: true` to record a caller-supplied `x-litellm-team-id` header in spend logs for `true_passthrough` and `oauth_delegate` MCP requests.

```yaml
general_settings:
  mcp_passthrough_trust_team_header: true
```

When enabled, LiteLLM accepts `x-litellm-team-id` values matching `^[A-Za-z0-9][A-Za-z0-9._-]{0,254}$` (1-255 ASCII characters; values outside this format are ignored) and writes the value into spend attribution metadata without overriding an authenticated LiteLLM `team_id` and without verifying team membership or granting team permissions. The caller's upstream bearer is forwarded unchanged.

## Resumable native refresh

After every replica has this implementation, set `LITELLM_ENABLE_IDEMPOTENT_REFRESH=true`
on the fleet. The native CLI discovery document then advertises
`refresh_token_idempotency_supported` in contract version 1. This extension applies to
proxy API refresh grants. Existing clients without the header keep single-use rotation.

An opted-in client persists a cryptographically random attempt ID before sending a refresh,
then sends it in `Idempotency-Key`. The ID must contain 32 to 128 URL-safe characters.
Retry the same token, client ID, resource, endpoint, and attempt after a timeout or restart.
A committed retry returns the same token pair and echoes `refresh_attempt_id`. A different
attempt or binding cannot recover that pair. DPoP clients must send a fresh valid proof on
every HTTP retry. User membership, connected application access, and family revocation are
checked again before a cached pair is returned.

`expires_in` is the remaining access lifetime and can be zero after delayed recovery.
Clients must durably save the recovered refresh successor, then use a new attempt to renew
it. Do not discard a recoverable successor because its access token expired. Retry transient
failures with bounded backoff, retain the attempt across process restarts, and treat
`invalid_grant` as terminal. This protocol never authorizes replaying inference requests.

The consumed-generation marker and encrypted result occupy one Redis key, committed by
`SET NX EX`. All regions must use one authoritative coordination Redis, the same namespace,
and the same persistent encryption salt. There is no in-memory fallback. Keep markers for
the existing refresh lifetime plus its expiry buffer. Use noeviction and persistence. Redis
failover that loses acknowledged writes can lose both the consumed marker and the result.
This extension does not provide exactly-once rotation across that failure. A deployment
requiring that guarantee needs a store with durable, linearizable commits before enabling it.
Capacity planning must account for an encrypted token pair per refresh, retained for that
lifetime. Do not delete these keys to reclaim space while their credentials remain valid.

For rollback, disable the flag to stop advertising and accepting new attempts. Already
committed attempts remain recoverable while the handler is installed. Keep capable replicas
serving token requests until pending attempts and their predecessors expire. Downgrading the
binary, changing the salt, splitting Redis authorities, or evicting records can strand clients.
Enabling discovery while old replicas still handle token requests can consume a token without
saving its result. Upgrade the entire pool before advertising the capability.

The `litellm.oauth.refresh` logger emits a fixed outcome, duration, and the first 16 hex
characters of SHA-256 of the attempt ID. Its dedicated INFO handler stays active even with
`LITELLM_LOG=ERROR`, and follows `JSON_LOGS` formatting. It never emits tokens, bodies, identities, or raw
attempt IDs. With the proxy Prometheus endpoint enabled, `litellm_oauth_refresh_total` and
`litellm_oauth_refresh_duration_seconds` use only the bounded `outcome` label. Inspect
`recovered`, `invalid_grant`, and `temporarily_unavailable` rates during rollout. Correlate a
client's hashed attempt with the server log when investigating a lost response. Existing
logger/collector configuration still needs to export these records centrally.
