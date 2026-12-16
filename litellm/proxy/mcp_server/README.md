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

# Serve a delegated server's discovery document

Use this configuration when an MCP client checks that the protected resource matches the URL it called. Before enabling `use_litellm_resource_url`, register the public LiteLLM MCP URL with your identity provider and verify that the upstream MCP server accepts tokens issued for that URL. If your provider only supports the upstream URL, leave `use_litellm_resource_url` off.

```yaml
mcp_servers:
  docs:
    url: https://tools.example.com/mcp?client_id=docs
    transport: http
    auth_type: oauth_delegate
    upstream_resource_metadata_url: https://tools.example.com/.well-known/oauth-protected-resource/tools?client_id=docs
    use_litellm_resource_url: true
    resource_metadata_cache_ttl_seconds: 300
```

Configure one entry per client ID. These settings apply to `oauth_delegate` without `dcr_bridge`. The client supplies its LiteLLM key in `x-litellm-api-key`. With no upstream token, LiteLLM returns a 401 pointing to its own discovery endpoint. The client follows the original `authorization_servers` list and handles sign-in and token exchange. It retries with the upstream token in `Authorization` and the LiteLLM key in its separate header.

Use a query-free public MCP route. Put the client ID in the two upstream URLs. Browser sign-in through the dashboard resolves missing endpoints on demand from the configured document. Reload the server configuration to change resolved dashboard endpoints. The TTL below applies to the protected resource document.

Dashboard sign-in uses the first matching issuer with usable authorization and token endpoints. LiteLLM tries each issuer's discovery URLs in order. When the document lists multiple issuers, LiteLLM splits the remaining discovery time among them, then among each issuer's URLs. A slow URL can time out before the overall deadline. Each worker resolves the issuer independently. Pin an issuer if different workers could see different issuer availability or ordering.

On a shared identity host, a discovery response without an `issuer` field can contain the default tenant's endpoints. Set `issuer` to the intended tenant's URL to require the response to identify that tenant. If the provider omits `issuer`, leave the pin unset and configure `authorization_url` and `token_url` for the intended tenant. A pinned issuer takes precedence over manual endpoints.

If the selected issuer has no registration endpoint, set `client_id` to a client already registered with that issuer. To have the dashboard register a client, pin an issuer that supports dynamic client registration or set `registration_url` when configuring the endpoints manually. LiteLLM reuses temporary clients for the same server, gateway origin, and registration URL.

Use HTTPS with certificate verification for cross-origin dashboard endpoints. The configured discovery flow checks these endpoints even when global URL validation is off. LiteLLM accepts URLs that pass its outbound policy unchanged. This excludes hostnames that require rewriting to an IP address. An allowed IP literal can pass unchanged even over HTTP. If you set `authorization_url`, LiteLLM looks for an issuer that advertises the same authorization endpoint.

An explicit metadata URL must have the same scheme, host, and port as the MCP server. It must serve public, uncompressed JSON up to 1 MiB directly, without redirects. Each worker fetches it on the first discovery request and caches the original document for 300 seconds by default. Choose a TTL from 1 to 86400 seconds. The first request after expiry fetches a fresh copy. An invalid or unavailable document returns 502 without falling back to another tenant's metadata. Each worker caches failures for up to 30 seconds. Dashboard discovery retries after 30 seconds and backs off to 15 minutes after repeated failures. If a public discovery request refreshes a cached failure during the cooldown, the next dashboard retry can still see that failure.

With `use_litellm_resource_url` enabled, LiteLLM changes only `resource` on each response to match the requested route, such as `/docs/mcp` or `/mcp/docs`. Omit the three settings to restore the default discovery and upstream resource URL.
