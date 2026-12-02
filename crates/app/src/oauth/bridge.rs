//! The bridge authorization of a server that delegates its OAuth to the gateway (design §8.10.12
//! "bridge 信封", RFC 6749 §4.1, RFC 7636, RFC 9207).
//!
//! The client authorizes at `/{server}/authorize`; the gateway sends the browser to the upstream's
//! authorization page with its own callback and parks a record under the upstream `state`. The
//! callback does not redeem the upstream code: it seals it, with the user, the server and the
//! client's redirect URI and PKCE challenge, into a single use gateway code that comes back to the
//! client. `/token` takes that code once, checks client, redirect URI and verifier, redeems the
//! upstream code without storing anything and answers with envelopes: the upstream tokens sealed
//! so that only the gateway opens them and the client holds them. A refresh envelope renews the
//! same way. A bridge code and an envelope can be told from a gateway code and an opaque refresh
//! token by their shape, so the token endpoint dispatches before it consumes anything.

use std::sync::Arc;
use std::time::Duration;

use litellm_domain::ids::{McpServerId, TeamId, UserId};
use litellm_domain::mcp::session::RouteScope;
use litellm_domain::oauth::pkce::{valid_challenge_method, verify_s256};
use litellm_ports::clock::{Clock, SecretRng};
use litellm_ports::secrets::SubkeyPurpose;
use litellm_ports::sessions::{FlowKind, FlowStore};
use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};
use url::Url;

use super::authorize::{
    AuthorizeFailure, AuthorizeRequest, BridgedGrant, UpstreamAuthError, UpstreamAuthorizer,
    UpstreamResult, challenge_ok, redirect_failure, redirect_with, resource_route, trusted_client,
};
use super::envelope::{BridgeEnvelopes, EnvelopeKind, UpstreamTokens};
use super::registration::ClientResolver;
use super::token::CodeExchange;
use super::{
    OAuthConfig, OAuthError, OAuthErrorKind, Sealer, SharedKeys, random_token, sha256_hex,
};

/// Every code this service issues starts with this. The random part of a gateway code is base64url
/// text, which has no `.`, so the prefix cannot be mistaken for one.
pub const BRIDGE_CODE_PREFIX: &str = "bridge.";
const FLOW_AAD_PREFIX: &str = "lgw-bridge-flow-v1|";
const CODE_AAD_PREFIX: &str = "lgw-bridge-code-v1|";

/// Whether `code` is a code of the bridge.
pub fn is_bridge_code(code: &str) -> bool {
    code.starts_with(BRIDGE_CODE_PREFIX)
}

/// Whether `refresh` is a refresh envelope: a compact JWS has dots, an opaque refresh token of the
/// gateway is base64url text without any.
pub fn is_bridge_refresh(refresh: &str) -> bool {
    refresh.contains('.')
}

/// What a bridged token endpoint answers: envelopes, with a refresh envelope only when the upstream
/// issued a refresh token.
#[derive(Debug, Clone)]
pub struct BridgedTokens {
    pub access_token: SecretValue,
    pub refresh_token: Option<SecretValue>,
    pub expires_in: Duration,
    pub scope: String,
}

/// A bridged authorization waiting for the upstream to answer. Parked under the upstream `state`.
#[derive(Serialize, Deserialize)]
struct BridgeFlow {
    user: String,
    server: String,
    server_name: String,
    #[serde(default)]
    team: Option<String>,
    client_wire: String,
    redirect_uri: String,
    client_state: Option<String>,
    challenge: String,
    created_at: i64,
}

/// What a bridge code stands for. Sealed in `FlowStore`; read once.
#[derive(Serialize, Deserialize)]
struct BridgeCode {
    user: String,
    server: String,
    client_wire: String,
    redirect_uri: String,
    challenge: String,
    upstream_code: String,
    upstream_state: String,
    upstream_issuer: Option<String>,
    #[serde(default)]
    team: Option<String>,
    expires_at: i64,
}

pub struct BridgeService<C, F, U> {
    clients: Arc<C>,
    flows: F,
    upstream: U,
    envelopes: Arc<BridgeEnvelopes>,
    sealer: Sealer<SharedKeys>,
    rng: Arc<dyn SecretRng>,
    clock: Arc<dyn Clock>,
    cfg: Arc<OAuthConfig>,
}

impl<C, F, U> BridgeService<C, F, U>
where
    C: ClientResolver,
    F: FlowStore,
    U: UpstreamAuthorizer,
{
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        clients: Arc<C>,
        flows: F,
        upstream: U,
        envelopes: Arc<BridgeEnvelopes>,
        keys: SharedKeys,
        rng: Arc<dyn SecretRng>,
        clock: Arc<dyn Clock>,
        cfg: Arc<OAuthConfig>,
    ) -> BridgeService<C, F, U> {
        BridgeService {
            clients,
            flows,
            upstream,
            envelopes,
            sealer: Sealer::new(keys, SubkeyPurpose::OAuthFlow),
            rng,
            clock,
            cfg,
        }
    }

    /// The server `route` names when it is bridged for `user`.
    pub async fn bridged(
        &self,
        route: &RouteScope,
        user: UserId,
    ) -> Result<Option<McpServerId>, OAuthError> {
        let RouteScope::Server(name) = route else {
            return Ok(None);
        };
        self.upstream
            .bridged(user, name)
            .await
            .map_err(|_| OAuthError::unavailable())
    }

    /// Whether the relay of `route` sits on a server whose shared upstream client is confidential.
    /// A downstream client registered there would be handed a client of the gateway's that the
    /// gateway cannot let others use, so the registration is refused; an upstream that cannot be
    /// asked refuses it too.
    pub async fn shares_confidential_client(&self, route: &RouteScope) -> Result<bool, OAuthError> {
        let RouteScope::Server(name) = route else {
            return Ok(false);
        };
        self.upstream
            .confidential_client(name)
            .await
            .map_err(|_| OAuthError::unavailable())
    }

    fn flow_key(state: &str) -> String {
        format!("bridge-{}", sha256_hex(state))
    }

    fn issuer_of(&self, server_name: &str) -> String {
        self.cfg.url(server_name)
    }

    fn seconds(&self, ttl: Duration) -> i64 {
        i64::try_from(ttl.as_secs()).unwrap_or(0)
    }

    /// Validates the request of a signed in user for the bridged server `server` and returns the
    /// upstream authorization URL to send the browser to.
    pub async fn start(
        &self,
        req: AuthorizeRequest,
        user: UserId,
        server: McpServerId,
        team: Option<TeamId>,
    ) -> Result<Url, AuthorizeFailure> {
        let RouteScope::Server(name) = req.route.clone() else {
            return Err(AuthorizeFailure::Page(OAuthError::server_error()));
        };
        let client = trusted_client(self.clients.as_ref(), &req).await?;
        let redirect = req.redirect_uri.clone().unwrap_or_default();
        let issuer = self.issuer_of(&name);
        let fail =
            |error: OAuthError| redirect_failure(&issuer, &redirect, req.state.as_deref(), &error);
        if req.response_type.as_deref() != Some("code") {
            return Err(fail(OAuthError::new(
                OAuthErrorKind::UnauthorizedClient,
                "only the code response type is supported",
            )));
        }
        let challenge = req
            .code_challenge
            .clone()
            .filter(|challenge| challenge_ok(challenge))
            .ok_or_else(|| {
                fail(OAuthError::invalid_request(
                    "a S256 code_challenge is required",
                ))
            })?;
        if !req
            .code_challenge_method
            .as_deref()
            .is_some_and(valid_challenge_method)
        {
            return Err(fail(OAuthError::invalid_request(
                "code_challenge_method must be S256",
            )));
        }
        if let Some(resource) = req.resource.as_deref() {
            let named = resource_route(resource, &self.cfg).map_err(&fail)?;
            if named != req.route {
                return Err(fail(OAuthError::new(
                    OAuthErrorKind::InvalidTarget,
                    "the resource does not match the authorization route",
                )));
            }
        }
        let callback =
            Url::parse(&self.cfg.callback_url()).map_err(|_| fail(OAuthError::server_error()))?;
        let url = self
            .upstream
            .start(user, server, &callback)
            .await
            .map_err(|error| {
                fail(match error {
                    UpstreamAuthError::Unavailable => OAuthError::unavailable(),
                    _ => OAuthError::access_denied("the upstream authorization could not start"),
                })
            })?;
        let state = url
            .query_pairs()
            .find(|(name, _)| name == "state")
            .map(|(_, value)| value.into_owned())
            .ok_or_else(|| fail(OAuthError::server_error()))?;
        let record = BridgeFlow {
            user: user.to_string(),
            server: server.to_string(),
            server_name: name,
            team: team.map(|team| team.to_string()),
            client_wire: client.wire_id.clone(),
            redirect_uri: redirect.clone(),
            client_state: req.state.clone(),
            challenge,
            created_at: self.clock.now().as_second(),
        };
        let key = Self::flow_key(&state);
        let plain = serde_json::to_vec(&record).map_err(|_| fail(OAuthError::server_error()))?;
        let sealed = self
            .sealer
            .seal(format!("{FLOW_AAD_PREFIX}{key}").as_bytes(), &plain)
            .map_err(&fail)?;
        self.flows
            .put(FlowKind::OAuthFlow, &key, &sealed, self.cfg.flow_ttl)
            .await
            .map_err(|_| fail(OAuthError::unavailable()))?;
        tracing::info!(event = "oauth_bridge_started", %user, server = %server, client = %client.wire_id);
        Ok(url)
    }

    /// The upstream redirect back to `/callback` of a bridged authorization: the redirect back to
    /// the client, carrying a bridge code or the error. The record is consumed first, so a replay,
    /// a state of another user's flow and a forged callback find nothing to continue.
    pub async fn callback(
        &self,
        user: UserId,
        result: UpstreamResult<'_>,
    ) -> Result<String, OAuthError> {
        let state = match &result {
            UpstreamResult::Code { state, .. } | UpstreamResult::Denied { state } => *state,
        };
        let key = Self::flow_key(state);
        let ended = || OAuthError::access_denied("the authorization flow has ended");
        let sealed = self
            .flows
            .take(FlowKind::OAuthFlow, &key)
            .await
            .map_err(|_| OAuthError::unavailable())?
            .ok_or_else(ended)?;
        let plain = self
            .sealer
            .open(format!("{FLOW_AAD_PREFIX}{key}").as_bytes(), &sealed)?
            .ok_or_else(ended)?;
        let flow: BridgeFlow = serde_json::from_slice(&plain).map_err(|_| ended())?;
        if flow.user != user.to_string() {
            return Err(ended());
        }
        let now = self.clock.now().as_second();
        if now.saturating_sub(flow.created_at) >= self.seconds(self.cfg.flow_ttl) {
            return Err(ended());
        }
        let issuer = self.issuer_of(&flow.server_name);
        let client_state = flow.client_state.as_deref();
        let UpstreamResult::Code {
            code,
            state,
            issuer: upstream_issuer,
        } = result
        else {
            let denied = OAuthError::access_denied("the upstream authorization was refused");
            return match redirect_failure(&issuer, &flow.redirect_uri, client_state, &denied) {
                AuthorizeFailure::Redirect(to) => Ok(to),
                AuthorizeFailure::Page(error) => Err(error),
            };
        };
        let ttl = self.cfg.code_ttl;
        let bridge_code = format!("{BRIDGE_CODE_PREFIX}{}", random_token(self.rng.as_ref()));
        let record = BridgeCode {
            user: flow.user,
            server: flow.server,
            client_wire: flow.client_wire,
            redirect_uri: flow.redirect_uri.clone(),
            challenge: flow.challenge,
            upstream_code: code.to_owned(),
            upstream_state: state.to_owned(),
            upstream_issuer: upstream_issuer.map(str::to_owned),
            team: flow.team,
            expires_at: now.saturating_add(self.seconds(ttl)),
        };
        let code_key = sha256_hex(&bridge_code);
        let plain = serde_json::to_vec(&record).map_err(|_| OAuthError::server_error())?;
        let sealed = self
            .sealer
            .seal(format!("{CODE_AAD_PREFIX}{code_key}").as_bytes(), &plain)?;
        self.flows
            .put(FlowKind::OAuthCode, &code_key, &sealed, ttl)
            .await
            .map_err(|_| OAuthError::unavailable())?;
        let mut pairs = vec![("code", bridge_code.as_str()), ("iss", issuer.as_str())];
        if let Some(state) = client_state {
            pairs.push(("state", state));
        }
        tracing::info!(event = "oauth_bridge_code_issued", %user, client = %record.client_wire);
        redirect_with(&flow.redirect_uri, &pairs).ok_or_else(OAuthError::server_error)
    }

    /// `POST /token` with a bridge code: the code is consumed before anything about it is judged,
    /// the client, the exact redirect URI and the verifier are checked, and the upstream code is
    /// redeemed without storing the tokens, which leave as envelopes.
    pub async fn authorization_code(
        &self,
        req: CodeExchange<'_>,
    ) -> Result<BridgedTokens, OAuthError> {
        let client = self.clients.resolve(req.client_id).await?;
        let key = sha256_hex(req.code.expose());
        let invalid = || OAuthError::invalid_grant("the authorization code is not valid");
        let sealed = self
            .flows
            .take(FlowKind::OAuthCode, &key)
            .await
            .map_err(|_| OAuthError::unavailable())?
            .ok_or_else(invalid)?;
        let plain = self
            .sealer
            .open(format!("{CODE_AAD_PREFIX}{key}").as_bytes(), &sealed)?
            .ok_or_else(invalid)?;
        let record: BridgeCode = serde_json::from_slice(&plain).map_err(|_| invalid())?;
        if record.expires_at <= self.clock.now().as_second()
            || record.client_wire != client.wire_id
            || req.redirect_uri.map(str::as_bytes) != Some(record.redirect_uri.as_bytes())
        {
            return Err(invalid());
        }
        let verifier = req
            .code_verifier
            .ok_or_else(|| OAuthError::invalid_request("code_verifier is required"))?;
        if !verify_s256(verifier.expose(), &record.challenge) {
            tracing::warn!(event = "oauth_pkce_verification_failed", client = %client.wire_id);
            return Err(OAuthError::invalid_grant(
                "the code verifier does not match",
            ));
        }
        let user: UserId = record.user.parse().map_err(|_| invalid())?;
        let server: McpServerId = record.server.parse().map_err(|_| invalid())?;
        let team: Option<TeamId> = record
            .team
            .as_deref()
            .map(|team| team.parse().map_err(|_| invalid()))
            .transpose()?;
        let grant = self
            .upstream
            .redeem(
                user,
                server,
                &record.upstream_code,
                &record.upstream_state,
                record.upstream_issuer.as_deref(),
            )
            .await
            .map_err(upstream_refusal)?;
        self.envelope_of(user, server, team, &grant)
    }

    /// `POST /token` with a refresh envelope: opened, bound to the server and user it was sealed
    /// for, and renewed at the upstream. The user is resolved again by the upstream adapter first.
    pub async fn refresh_token(
        &self,
        client_id: &str,
        refresh: &SecretValue,
    ) -> Result<BridgedTokens, OAuthError> {
        self.clients.resolve(client_id).await?;
        let invalid = || OAuthError::invalid_grant("the refresh token is not valid");
        let opened = self
            .envelopes
            .open(refresh, EnvelopeKind::Refresh)
            .map_err(|_| invalid())?;
        let user: UserId = opened.subject.parse().map_err(|_| invalid())?;
        let grant = self
            .upstream
            .renew(user, opened.server, &opened.token)
            .await
            .map_err(upstream_refusal)?;
        self.envelope_of(user, opened.server, opened.team, &grant)
    }

    fn envelope_of(
        &self,
        user: UserId,
        server: McpServerId,
        team: Option<TeamId>,
        grant: &BridgedGrant,
    ) -> Result<BridgedTokens, OAuthError> {
        let left = grant
            .expires_at
            .as_second()
            .saturating_sub(self.clock.now().as_second());
        let expires_in = Duration::from_secs(u64::try_from(left).unwrap_or(0));
        let subject = user.to_string();
        let sealed = self.envelopes.seal(UpstreamTokens {
            server,
            subject: &subject,
            team,
            access: &grant.access,
            refresh: grant.refresh.as_ref(),
            expires_in,
        })?;
        Ok(BridgedTokens {
            access_token: sealed.access,
            refresh_token: sealed.refresh,
            expires_in: sealed.expires_in,
            scope: grant.scopes.join(" "),
        })
    }
}

/// An upstream that refused the authorization or the refresh token is `invalid_grant` to the
/// client, which then authorizes again; an unreachable one is a temporary failure.
fn upstream_refusal(error: UpstreamAuthError) -> OAuthError {
    match error {
        UpstreamAuthError::Unavailable => OAuthError::unavailable(),
        UpstreamAuthError::Unknown | UpstreamAuthError::Failed | UpstreamAuthError::Revoked => {
            OAuthError::invalid_grant("the upstream refused the authorization")
        }
    }
}
