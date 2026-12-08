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

## Team attribution for true pass-through

An admin can map an Entra principal to LiteLLM team IDs for usage logs on MCP protocol requests that target a single `true_passthrough` server. The caller sends its upstream JWT in `Authorization` and selects an allowed team with `x-litellm-team-id`. LiteLLM verifies the JWT with its configured issuer keys and matches the signed `oid` and string-valued `aud` claims against the grant. For client-credentials tokens, use the object ID of the client's service principal in the issuing tenant.

```yaml
general_settings:
  litellm_jwtauth:
    issuers:
      - issuer: https://login.microsoftonline.com/<tenant-id>/v2.0
        audience: "<litellm-gateway-audience>"
    mcp_passthrough_team_grants:
      - issuer: https://login.microsoftonline.com/<tenant-id>/v2.0
        audience: "<upstream-mcp-audience>"
        principal_object_id: "<service-principal-object-id>"
        team_ids: ["<litellm-team-id>"]
```

Keep the issuer's gateway audience for regular LiteLLM JWT authentication. The grant uses the separate upstream audience for attribution. An invalid JWT returns 401, and a valid principal that cannot select the team returns 403. Send the upstream token only in `Authorization` when selecting a team. Requests without a team header or with no configured mappings retain the existing behavior. Requests authenticated with an explicit LiteLLM key use the key's team. The gateway records tool spend against the selected team and forwards the caller's original token unchanged.

Attribution requires a single native HTTP or SSE MCP upstream and the caller's bearer as the sole upstream authorization header. A static Authorization header, an OpenAPI-backed server, or `mcp_client_side_auth_header_name: Authorization` is incompatible with attribution.

Multi-server requests keep their usual credential handling and continue without team attribution. For legacy SSE, select the team when opening the stream or on a message POST. A selector on the POST takes precedence for that message. Use the same bearer that opened the stream.

Upgrade all proxy replicas before adding `mcp_passthrough_team_grants` to shared config. Remove the setting before rolling back to a version that predates it.
