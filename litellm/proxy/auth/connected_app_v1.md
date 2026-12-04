# LiteLLM connected applications, protocol v1

This is the wire contract, not an announcement of support. The [v1 schema](connected_app_v1.schema.json)
defines the version, endpoint and scope values, credential namespaces, time bounds, and new request and
response shapes. Existing provider response schemas still apply where called out below.
`general_settings.enable_connected_apps` defaults to `false`. No replica advertises the capability until all
serving replicas pass the release gates. No connected request can downgrade to a virtual key or legacy login.

## Discovery and pairing

Use the Gateway OAuth authorization-server metadata endpoint. For issuer `https://gateway.example`, fetch
`GET /.well-known/oauth-authorization-server`. For issuer `https://gateway.example/proxy`, insert the issuer path
after the well-known name, as in RFC 8414. The existing fields remain unchanged. The optional top-level
`connected_apps` member is the schema's `Capability` object. If it is absent, malformed, or unsupported,
stop setup and show `gateway_capability_unsupported`. No separate OIDC discovery or ID token is required.

All application paths in the schema are relative to the Gateway mount. All advertised endpoint URLs are absolute
HTTPS URLs including the mount path. The issuer and resource are the same canonical Gateway base URL in v1,
without a trailing slash, query, or fragment. Pin that URL and the stable `gateway_instance_id` returned by pairing.
Validate that the advertised endpoints have the expected origin and mount before sending an assertion or proof.
Metadata contains no per-user catalog, keys, or installation secrets.

For disposable local qualification only, start the flag-enabled proxy with
`LITELLM_CONNECTED_APPS_QUALIFICATION_MODE=local` and an HTTPS `PROXY_BASE_URL` whose host is
`localhost`, `127.0.0.1`, or `::1`. Discovery and pairing then include `"qualification": true`.
Clients must accept that marker only when explicitly configured for local qualification. Unmarked capability
discovery still requires production release approval.

| Method and path | Request and result |
| --- | --- |
| `POST /connected_apps/clients` | Proxy admin, JSON `ClientApprovalRequest`, 201 `ClientApprovalResponse`. The operator approves an exact HTTPS callback, the exported public registration bundle, a scope ceiling, a team ceiling, and personal-context policy. `allowed_team_ids: null` means no extra team ceiling, and `[]` permits no team. |
| `POST /connected_apps/clients/{client_id}/keys` | Proxy admin, JSON `ClientKeyUpdateRequest`, 204. Client-auth replacement enrolls at most two active keys for one hour of overlap. DPoP replacement invalidates outstanding codes and grants tied to the old key. |
| `POST /connected_apps/clients/{client_id}/disable` | Proxy admin, empty request, 204 after the installation is disabled and its codes and grants are invalidated. Safe to repeat. |
| `POST /connected_apps/pairing/verify` | Form `PairingRequest` and a DPoP proof. Returns 200 JSON `PairingResponse` only after both keys, the installation ID, and the version are verified. Pin the returned `connected_apps` and compare it with discovery. |

The registration bundle is safe to export. Both public JWKs are P-256 keys and must be distinct. The Gateway
computes and verifies their RFC 7638 SHA-256 thumbprints. No public dynamic client registration is supported.
There is no dependency on the existing `/moyai/connect/*` flow.

## Authorization and credentials

| Method and path | Request and result |
| --- | --- |
| `GET /authorize` | Browser query `AuthorizeQuery`. Existing browser login and team picker keep authorization state server-bound. Redirect to the exact approved callback with `AuthorizeSuccessQuery`, or `AuthorizeErrorQuery` after callback and state validation. Without a validated callback, render a local error and do not redirect. |
| `POST /token` | Form `CodeTokenRequest` or `RefreshTokenRequest` plus DPoP. Returns 200 JSON `TokenResponse`. The refresh token is nonrotating. OAuth parameters use `application/x-www-form-urlencoded` with no repeated fields. |
| `POST /revoke` | Form `RevokeRequest` plus DPoP. A valid client with the enrolled proof key receives an empty 200 for an unknown or already revoked token, or after durable revocation of the refresh token's entire login grant. Do not report uncertain writes as success. |
| `GET /connected_apps/me` | DPoP access token with `identity:read`. Returns 200 JSON `IdentityResponse` and accepts no user/team selector. |

Pairing, token, revoke, callback responses, and identity use `Cache-Control: no-store`. Pairing's form
`protocol_version` is the decimal string `1` on the wire and the integer `1` after form decoding. Other new
protocol requests and responses use exact schema fields; clients reject ambiguous values. On authorize, verify
the returned `state` and `iss` (RFC 9207) before sending the code to the token endpoint. Use S256 PKCE and pin
`resource` per RFC 8707 in authorization and token requests. The grant receives the intersection of requested
scopes and the approved ceiling. Reject empty grants and unknown scope names. Scope strings are space-delimited
with no duplicate values. Scopes do not substitute for current resource permissions.

The installation can authorize real users with configured SSO or a named database password. API-JWT validation,
shared environment credentials, master credentials, and synthetic identities cannot issue these grants. Team
selection is bound to the code and grant. The immutable `sub` and `team_incarnation_id` change on recreation.
The subject lookup key is `(gateway_instance_id, sub)`. Personal requires explicit installation permission, no
eligible team, and both team fields null. It ends when a team becomes eligible. No role or email linking.

Codes, access secrets, and refresh secrets are their schema prefixes followed by 32 cryptographically random bytes
encoded as canonical unpadded base64url. Store domain-separated hashes. A code is single-use for 60 seconds.
The access token lasts at most 600 seconds. The fixed deadline is no more than 12 hours from the login grant,
clamped by Gateway policy and the original Moyai session. The generic 30-day absolute and 24-hour idle refresh
ceilings can only be shortened and never extend the login. Move idle time only on successful on-demand refresh.
Retry a lost refresh response with a new proof and assertion. A lost code response requires new authorization.
Switching team requires a new grant. Old work does not adopt that grant.

## Sender proof and errors

Resources take exactly one `Authorization: DPoP <access_token>` and one `DPoP: <proof>` header. Pairing, token,
and revoke take one proof header and use the client assertion form fields instead of an authorization header.
Reject a reserved credential in any other carrier, ambiguous or duplicate headers, and alternate credentials.
Use ES256 only. The DPoP proof has `typ=dpop+jwt`, the public JWK, a valid signature, the enrolled thumbprint,
`htm`, `htu`, integer `iat`, and unique `jti`. Compare the canonical external request path including trusted
ingress prefix, with no query or fragment. The `iat` must be within 60 seconds on either side of the primary
clock and still valid after waiting for DB work. Resource proofs require `ath`, the base64url SHA-256 digest of
the exact access token. Client-authenticated endpoints have no resource-token `ath`. Bind codes with `dpop_jkt`
and use the same enrolled DPoP key for code redemption, refresh, and revoke.

The separate ES256 client assertion uses the approved client-authentication key, `iss=sub=client_id`, integer
`iat` and `exp`, and unique `jti`. On pairing verification, token and revoke, the only `aud` value is the
exact authorization server issuer identifier (a string or one-element array), per RFC 10070 §4. Endpoint
URLs and multiple audience values are rejected. Clients should send `typ=client-authentication+jwt`;
otherwise valid assertions are not rejected for legacy `typ=JWT` or missing `typ`. DPoP `htu` still binds
to the actual endpoint. Reject assertions outside their validity window or whose lifetime exceeds 60 seconds.
Keys are enrolled, never taken from a supplied URL.

Use logged primary PostgreSQL replay claims, unique by gateway, proof kind, key/client namespace, and JTI digest.
Commit before dispatch or successful exchange. Retain a DPoP claim through `iat + 60s + 30s`, and retain an
assertion claim through the end of its acceptance window plus 30 seconds. Duplicate, uncertain, or unavailable
claims deny. No Redis or local replay fallback. Capable failover must preserve acknowledged security writes.

OAuth errors use `OAuthError` (400 for invalid requests, invalid grants, invalid scopes/targets, and invalid
proofs, 401 for invalid client authentication, 503 for unavailable authority). Resource admission uses
`GatewayError` without changing successful resource wire formats. Use 401 with DPoP authentication challenges,
403 for scope or policy denial, 429 for rate limits, and 503 for unavailable policy. Budget denials use
`budget_exceeded` and the Gateway's configured budget status (422 by default). Use `Retry-After` where known.

| Condition | Resource header and envelope code |
| --- | --- |
| Missing credentials | `WWW-Authenticate: DPoP algs="ES256"`, `reauthorization_required` |
| Invalid or expired token | `WWW-Authenticate: DPoP error="invalid_token", algs="ES256"`, `reauthorization_required` |
| Invalid proof | `WWW-Authenticate: DPoP error="invalid_dpop_proof", algs="ES256"`, `invalid_dpop_proof` |
| Nonce needed | `WWW-Authenticate: DPoP error="use_dpop_nonce", algs="ES256"` and `DPoP-Nonce: <nonce>`, `use_dpop_nonce` |
| Scope denial | `WWW-Authenticate: DPoP error="insufficient_scope", scope="<required scope>"`, `gateway_permission_denied` |

Nonces are optional in v1. A client-authenticated protocol endpoint that requires one returns 400 with OAuth
error `use_dpop_nonce` and `DPoP-Nonce`. The client may retry that explicit challenge once with both a fresh
proof and a fresh assertion.

On connected resource requests, only Gateway admission failures before dispatch carry
`x-litellm-connected-app-admission: denied`. Before relaying downstream/provider responses, the Gateway
strips this reserved header, `DPoP-Nonce`, and any DPoP challenges in `WWW-Authenticate`, regardless of
header name or authentication scheme casing. Preserve genuine Gateway admission markers and challenges
through skill archives and RPC wrappers. Retry a resource request at most once with a fresh proof and only
when the response carries the Gateway admission marker, an explicit `use_dpop_nonce` DPoP challenge, and
`DPoP-Nonce`. Do not reissue paid or mutating operations after ambiguous outcomes.

## Resource request and result shapes

The only data-plane routes are the schema's `Capability.properties.resource_routes.const`. The allowlist is
an exact HTTP method and canonical registered route template, not a path prefix or a legacy route group.
The grant can read its own identity. No other credential management routes accept a connected access token.

* Model listing uses the existing `/v1/models` list envelope without team selection or management expansion.
  Chat, Responses, and foreground Responses compact use the existing request and response schemas, including
  model and input/messages, normal user-controlled model options, model tool schemas, and supported foreground
  streaming. Authorize the selected model and apply the pinned limits. Retries and cross-model fallbacks
  are disabled because ordinary routing does not carry the selected user/team authorization and budget
  attribution for each candidate. Reject provider routing/auth
  and identity overrides, `store=true`, background mode, stored response operations, and caller-selected
  previous-response/conversation IDs. Code interpreter tools require an auto container; existing container IDs
  are not supported. Use explicit input and request `store=false` where supported.
* MCP REST list returns `MCPToolListResponse`, the existing `{tools, error, message}` envelope. Each tool retains
  its name, title, description, input/output schemas and annotations. The projection omits other tool fields,
  including icons and protocol metadata. The `mcp_info` object retains only `server_id`, `server_name` and
  `alias`; it omits logos, upstream URLs and all other server metadata. Call takes `MCPCallRequest` and returns
  `MCPCallResponse`, the ordinary MCP `CallToolResult` (`content`, `isError`, optional `structuredContent` and
  `_meta`). Virtual tool search/call, native MCP and elicitation continuations are not connected routes.
* Skills list accepts bounded `query`, `offset` and `limit`, and returns `SkillHubList`
  (`{skills, count, next_offset, tags}`). Detail returns the existing `SkillHubSkill` object. Neither schema
  drops existing Hub metadata fields. The archive returns the same raw ZIP bytes as native Hub access,
  with `Content-Type: application/zip`, `Content-Disposition: attachment`, `ETag`, and no anonymous fallback.
* `GET /v1/agents` returns a **bare JSON array**, with no `agents` or `data` wrapper. Its
  `AgentListResponse` items contain only `agent_id`, `name`, nullable `description`, `card_url` (the canonical
  root-relative agent-card path, appended to the mounted issuer), `capabilities` and `skills`. The projection
  omits all other native fields, including identity, execution mode, enabled state, JWT configuration,
  backend URLs, raw card parameters, routing and header settings, permissions, quotas, spend, keys, health,
  search scores and audit fields. It accepts no query options and runs no health probes or ranking.
  List, card and send use the normal agent access decision for the selected user/team, including configured
  default-deny. Only enabled, database-backed unmanaged agents are supported. Managed-agent access needs
  an explicit managed identity authorization context; configuration-only agents have no persisted target.
* Both card aliases return the same `A2AAgentCard` projection. It retains the name, description, version,
  input/output modes and skills, pins A2A 0.3 JSON-RPC, and rewrites `url` to the Gateway send endpoint. It
  omits provider identity, icon/documentation URLs, additional interfaces, security and signatures, extended
  cards and per-skill security. The three capability booleans for streaming, push notifications and state
  transition history are always false.
* All three send paths take JSON `A2ASendRequest` and return a JSON-RPC 2.0 response with the matching ID.
  The request uses the A2A 0.3 text message form. The Gateway can translate its internal outbound protocol
  as needed. No batch, tasks, streaming, backend auth headers, or caller-selected remote task or context.
  `A2ASendResponse` returns the normal A2A Message or Task result, or a safe `{code, message}` error without
  upstream error data. The presence of a Task result does not grant access to any task lifecycle method.
  HTTP admission errors use `GatewayError` and keep
  their Gateway error status and DPoP challenge, not a successful JSON-RPC HTTP 200. Moyai treats send as a
  potential write with local approvals.

## Request authorization

Each new request checks the connected grant and route scope before applying Gateway authorization and
budget checks for the selected user and team. Model and policy changes follow the Gateway's normal update
timing. A policy change does not interrupt an already admitted request.
An MCP call that skips budget checks because it is free must execute against the same catalog snapshot used to establish that price.

Team membership requires both the user's team array and an explicit stable user-ID roster entry. The membership
budget row is optional. Authoritative absence preserves ordinary policy. Unavailable or contradictory evidence
denies. Actual roster or array removals, deletion of an existing budget row, and identity deletion permanently
invalidate affected codes and grants in the same transaction. Rejoining does not restore old grants.

Python owns connected admission. A Rust front must prove unchanged raw-header handoff on every serving
replica. Standalone Rust, unproven forwarding, and incompatible custom auth do not advertise the protocol.

Standards: [RFC 6749](https://www.rfc-editor.org/rfc/rfc6749), [RFC 7009](https://www.rfc-editor.org/rfc/rfc7009),
[RFC 7523](https://www.rfc-editor.org/rfc/rfc7523), [RFC 7636](https://www.rfc-editor.org/rfc/rfc7636),
[RFC 7638](https://www.rfc-editor.org/rfc/rfc7638), [RFC 8414](https://www.rfc-editor.org/rfc/rfc8414),
[RFC 8707](https://www.rfc-editor.org/rfc/rfc8707), [RFC 9207](https://www.rfc-editor.org/rfc/rfc9207), and
[RFC 9449](https://www.rfc-editor.org/rfc/rfc9449).
