# ADR 049: The gateway has exactly one OAuth authorization server, shared by MCP clients and the CLI

Status: Accepted

Design number: ADR-039 (design §14), design §8.10.12, §8.27.1, §8.21.11, plan decisions D1, D11, D14, D16, D17, OD-1, OD-6, OD-7. Written at P7 closeout (plan Task 43). The design number 039 has no relation to the existing file `adr_039` (P5 tokenizer pinning).

## Context

The old gateway grew four overlapping token systems: HS256 `llm_session_` and `llm_srefresh_` JWTs derived from the master key, self-contained encrypted bridge codes (`llm_bcode_`), an in-process BYOK code dictionary, and a stateless aggregate DCR client id. State was spread over process memory, Redis and PostgreSQL, so several flows failed across instances. The new gateway also needs an OAuth server for the CLI (browser and device code login, design §8.27.1) and for IdP-issued assertions (ID-JAG, RFC 8693).

## Decision

One authorization server, implemented in `app::oauth` (use cases, errors `OAuthError`) and `api-http::oauth` (routes only), mounted on the data plane. It serves MCP clients, the CLI, ID-JAG and token-exchange callers, the bridge flow and the BYOK page flow. Nothing else issues gateway access tokens.

- **Token format.** Access tokens are EdDSA JWTs (`iss = public_base_url`, `aud` = the resource, `sub = user id`, `client_id`, `team_id`, `grant_id`, `jti`) signed with a key ring read through `SecretResolver` from `oauth.signing_keys` (newest signs, all verify, `kid` required; `infra_identity::{GatewayKeys, GatewayTokenSigner, GatewayTokenVerifier}`). Signing and verification use the single JWS implementation in `util::jws` (D16): `infra-mcp` may not depend on `infra-identity` (D1), the runner may depend only on `util`, so `util` is the only place all four JWS users (gateway tokens, runner request tokens, bridge envelopes, `private_key_jwt`) can share. The `jsonwebtoken` crate was evaluated for P6 E-T20-1 and not adopted: it does not bind key family to algorithm, and the audited hand-written code was moved, not rewritten.
- **A token expresses identity only.** Every request re-reads user, team, grant and key state (`oauth::grants::GatewayAdmission`, E-OAUTH-3): revoked grant, grant past its refresh life, another user, wrong audience or wider scopes are refused, a revoked key or a disabled user ends access on the next request. `mcp` or `litellm:mcp` reach every route, `mcp:byok:{server}` reaches that server only. Refused tokens and envelopes count against the source IP failure throttle like refused keys.
- **Refresh tokens are opaque and live in PostgreSQL.** `oauth_grants` stores only the SHA-256; every refresh appends a row linked by `replaced_by`; replay of a retired token revokes the whole family (E-T8-3). Redis cannot be the only fact for a 14 day secret. SCIM delete or deactivation and logout revoke the user's grants (`179d92f5a7`).
- **One-time state reuses P6.** Codes, state handles, device codes, BYOK codes and the ID-JAG `jti` go through `ports::sessions::{FlowStore, ReplayGuard}` (`take` is `GETDEL`); the only addition is the non-consuming `FlowStore::peek` (D17). There is no second `OAuthStateStore`.
- **Protocol surface.** S256 PKCE only, exact redirect URIs with the rules of design §8.10.12, RFC 8707 `resource` bound to the route (OD-7, `audience_ok`: an aggregate token may be narrowed to one server or toolset but not widened), RFC 6749 §5.2 error bodies on the token-side endpoints and redirect errors on `/authorize` (D14). Metadata, redirects and issuer come from `public_base_url`; without it every OAuth endpoint answers 503 and the Host header is never used. Registration writes `oauth_clients` (public clients, at most 4 redirect URIs, 30 day idle cleanup) and accepts CIMD client ids through the public-only URL policy.
- **Pages.** The consent, connect, device verification (`/authorize/device`, OD-1) and BYOK pages are minimal server-rendered HTML with a strict CSP and escaped values, so P7 does not depend on the P10 console. The route and handle-cookie contract is fixed so the console can replace the pages later.
- **Bridge and BYOK.** For `OauthDelegate` servers with `dcr = bridge` the gateway runs the upstream code flow and hands the client an envelope: a JWS (`iss = {public_base_url}#bridge`) whose inner upstream token is AEAD-sealed under the `BridgeEnvelope` subkey with AAD over kind, server, subject and expiry; the gateway stores nothing. Admission opens the envelope, requires its user to be the authenticated user and the route to name exactly its server, and substitutes the inner token upstream (E-OAUTH-2, `70d7650909`). A single-use sealed code (120 s) replaces the self-contained bridge code.
- **Name privacy.** Anonymous resource and authorization-server metadata answer an organization-private name and an unused name byte for byte alike; a signed-in user of another organization is refused for a private name exactly as for an unused one (`c64b5ddbf5`, `3c1875eaf3`).
- **IdP-issued assertions.** `jwt-bearer` (ID-JAG) and RFC 8693 token exchange are accepted only when the identity provider's JWT authentication is configured and `oauth.idjag_apps` is set; they are controlled features (design §8.17). A `jwt_key_mappings` hit makes the grant carry that key (`oauth_grants.api_key_id`) and the key's limits apply at admission.

Written back from branches that are not merged yet (UNMERGED, branch `feature/mcp-debts`): a bridge envelope can carry the team its user authorized for (claim `team_id` bound into the AEAD, membership re-checked on every request, commits `187e7fec06`, `06e19275f8`); `/{s}/register` over a confidential shared upstream client answers `invalid_client_metadata` and shares nothing (`6539026591`); `mcp_oauth_clients.token_endpoint_auth_method` is stored and used (`25e3fdde0a`).

## Alternatives considered

- **Delegate everything to the customer's IdP and run no authorization server.** Rejected: MCP clients need dynamic registration, resource indicators and per-server upstream consent that enterprise IdPs do not provide, and the CLI needs a device flow that works without an IdP.
- **Separate authorization-server service.** Rejected: it would need the user, team and grant state of the gateway on every request, which is exactly what makes revocation immediate; a second service doubles the failure surface for no isolation gain.
- **One authorization server per feature (MCP, CLI, BYOK), as the old gateway effectively had.** Rejected: three token formats, three revocation paths and three sets of multi-instance bugs.
- **Stateless self-contained refresh tokens.** Rejected: they cannot be revoked as a family and cannot detect replay.
- **rmcp's `auth` feature as the OAuth client.** Rejected (D8): it brings its own HTTP stack that bypasses `UrlPolicy`.

## Consequences

- Revocation and role changes take effect on the next request; the price is that grant state is read on every request (E-OAUTH-3).
- Signing keys are required to serve tokens; without `oauth.signing_keys` the routes answer 503 and nothing falls back to a derived key.
- Not covered by running tests yet (live register): Keycloak, Okta and Entra flows for ID-JAG and token exchange, a real DCR upstream for the bridge and draft relay, and CIMD against a real server. Design §8.10.12 lists `/authorize/mcp-session`; no route exists for it (see the P7 closeout contradictions list) and it is not implied by this decision.
