# Gateway catalog pagination

Tools, prompts, resources, and resource templates retain upstream page boundaries. Follow the gateway's opaque `nextCursor` until it is absent. Each request checks the caller's current access and tool permissions. A cursor can be replayed and can be sent to another replica serving the same configuration

Set the same nonempty `LITELLM_SALT_KEY` on every replica. Pagination state uses authenticated encryption with purpose-separated HKDF keys derived only from this value. The master key is never a fallback. Complete single-page lists and direct tool calls work without a salt key; a listing that needs continuation returns an actionable configuration error instead of truncated results. Some SDKs automatically list tools when validating a tool-call response, so those SDK calls also require a salt when that listing is paginated

Cursors expire ten minutes after the first page. Continuations do not extend that deadline. Rotating the salt invalidates all outstanding cursors; clients must start a new listing. During a rolling key change, replicas with different keys cannot accept each other's cursors. Coordinate the change across the fleet

A changed registry, caller scope, or available upstream revision requires a fresh listing. When an upstream exposes a string or integer `_meta.revision`, subsequent pages must retain it. Otherwise consistency follows that upstream's own cursor guarantees. Repeated upstream cursors and the existing upstream page limit stop traversal with an explicit error

Listing failures retain per-server outcome metadata. An incomplete upstream catalog cannot establish a bare tool-name route. Complete initial pages retain legacy bare-name routing. Use the server-prefixed names returned by the gateway for paginated catalogs

For a scoped rollout, keep the previous source build serving the control pool and send only selected clients to a separate candidate pool. All candidate replicas must share configuration and salt. Verify page one on one candidate replica and continuation on another, plus a fresh listing and tool call on the control pool. Do not mirror tool calls between pools

For rollback, stop sending new requests to the candidate pool, drain its in-flight operations, and return selected clients to the control pool. Clients must discard candidate cursors and start a fresh listing when crossing versions; older gateways do not validate these cursors. Keep the registry-revision migration installed when rolling back pagination. Verify a fresh listing and a tool call after switching pools

## Load balancing across upstream replicas

Set `load_balancing` on a YAML MCP server to distribute tool listings and calls across interchangeable Streamable HTTP replicas. Use the same tool schemas, permissions, authentication, and cursor format on every replica. The gateway opens a fresh upstream session for each attempt, so replicas must not depend on state from an earlier session. This option supports unauthenticated servers and shared static credentials, but not OAuth, caller-specific probe credentials, sampling, or elicitation. Other MCP operations continue to use the first replica.

```yaml
mcp_servers:
  internal_tools:
    transport: http
    load_balancing:
      strategy: weighted
      upstreams:
        - url: https://tools.example.com/mcp
          weight: 9
        - url: https://canary-tools.example.com/mcp
          weight: 1
      retries: 1
      failure_threshold: 2
      cooldown_seconds: 30
      health_check_interval_seconds: 15
      health_check_timeout_seconds: 3
```

`round_robin` is the default. `least_connections` selects the replica with the fewest in-flight operations on that worker. `weighted` distributes requests by relative weight. The example gives the canary about 10% of eligible traffic. If it fails, the gateway shifts traffic back to the stable replica. This does not roll back the underlying deployment.

Connection failures and HTTP 5xx responses can retry on a different healthy replica. Tool calls retry only before the invocation is sent, since replaying a call after it might have run can duplicate side effects. Tool errors and upstream 4xx responses do not trip the circuit breaker. Once a circuit opens, the gateway waits for the cooldown and then allows one trial request to a healthy replica. Successful MCP ping probes readmit replicas that failed a probe. A probe cannot close an open circuit early. Probe failures and circuit openings emit warnings in the proxy logs. State and warnings are per worker.

To add replicas to an existing YAML server without changing its generated ID, keep its existing `url` and put that URL first in `upstreams`. Apply YAML changes by restarting the proxy. Database and Admin UI management of replica pools are not supported.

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
