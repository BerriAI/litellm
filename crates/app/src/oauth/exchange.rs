//! ID-JAG and token exchange grants (design §8.10.12 "ID-JAG 与 IdP token exchange 授权", §8.21.11,
//! RFC 7523, RFC 8693).
//!
//! A trusted application presents an identity assertion from a configured identity provider and
//! receives a gateway grant. The signature, issuer, audience and time claims are the identity
//! provider's JWT authentication (`AssertionVerifier`); this file decides who may ask, which
//! claims must be present, that an ID-JAG `jti` is used once and fails closed when the store is
//! down, which principal the claims stand for and which routes the issued credential may reach.
//! An assertion or a token never appears in a log, a span or a `Debug` rendering.

use std::collections::BTreeSet;
use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::ids::{IdentityProviderId, TeamId, UserId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::oauth::grant::GrantKind;
use litellm_domain::oauth::scope::OAuthScope;
use litellm_ports::clock::Clock;
use litellm_ports::oauth::GrantRepo;
use litellm_ports::sessions::{ReplayGuard, SessionStoreError};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value};
use url::Url;

use super::grants::{GrantService, IssuedTokens, NewGrant};
use super::registration::ClientResolver;
use super::{OAuthConfig, OAuthError, OAuthErrorKind};
use crate::license::{RuntimeDecision, RuntimeGate};

pub const JWT_BEARER: &str = "urn:ietf:params:oauth:grant-type:jwt-bearer";
pub const TOKEN_EXCHANGE: &str = "urn:ietf:params:oauth:grant-type:token-exchange";
const JWT_TOKEN_TYPES: [&str; 3] = [
    "urn:ietf:params:oauth:token-type:jwt",
    "urn:ietf:params:oauth:token-type:id_token",
    "urn:ietf:params:oauth:token-type:access_token",
];
/// Claims an ID-JAG must carry; the identity provider's verification checks their values.
const IDJAG_CLAIMS: [&str; 7] = ["iss", "sub", "aud", "exp", "iat", "jti", "client_id"];
/// Claims a subject token of a token exchange must carry.
const EXCHANGE_CLAIMS: [&str; 3] = ["iss", "sub", "exp"];

/// An application allowed to ask for these grants (`oauth.idjag_apps`). An application with a
/// `secret` authenticates with it; one without is a public client.
#[derive(Clone)]
pub struct ExchangeApp {
    pub client_id: String,
    pub secret: Option<SecretValue>,
}

/// The client authentication the request carried: HTTP Basic or the form fields.
pub struct ClientAuth<'a> {
    pub client_id: &'a str,
    pub secret: Option<&'a SecretValue>,
}

/// Why an assertion was not accepted. The identity provider's reason never reaches the client.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssertionRefusal {
    /// The signature, issuer, audience, tenant or a time claim does not hold.
    Invalid,
    /// No usable key set could be had: the identity provider or its keys are unreachable.
    Unavailable,
}

/// An assertion whose signature and claims held, under the identity provider that vouched for it.
#[derive(Debug, Clone)]
pub struct VerifiedAssertion {
    pub provider: IdentityProviderId,
    pub subject: String,
    pub claims: Map<String, Value>,
    pub expires_at: Timestamp,
}

/// The identity provider side: the JWT authentication of the gateway behind one method.
pub trait AssertionVerifier: Send + Sync {
    /// `audiences` is the set an ID-JAG may name as `aud`; `None` leaves the audience to the
    /// provider's own configuration (a subject token of a token exchange).
    fn verify(
        &self,
        assertion: &SecretValue,
        audiences: Option<&[String]>,
        now: Timestamp,
    ) -> BoxFuture<'_, Result<VerifiedAssertion, AssertionRefusal>>;
}

/// Who a grant is issued for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Principal {
    pub user: UserId,
    pub team: TeamId,
}

/// Which gateway principal the claims of a verified assertion stand for.
pub trait PrincipalDirectory: Send + Sync {
    /// The principal a `jwt_key_mappings` row of the provider maps the claims to: the owner and
    /// team of the mapped key. `None` when no row matches.
    fn mapped(
        &self,
        assertion: &VerifiedAssertion,
    ) -> BoxFuture<'_, Result<Option<Principal>, OAuthError>>;

    /// The principal the claims select without a mapping: the user of the subject. `None` when
    /// the subject is no gateway user.
    fn by_claims(
        &self,
        assertion: &VerifiedAssertion,
    ) -> BoxFuture<'_, Result<Option<Principal>, OAuthError>>;
}

/// What the HTTP layer asks of the exchange grants; the server holds it behind a trait object so
/// that it is absent where no identity provider is configured.
pub trait IdentityExchange: Send + Sync {
    fn jwt_bearer<'a>(
        &'a self,
        client: ClientAuth<'a>,
        assertion: &'a SecretValue,
        scope: Option<&'a str>,
    ) -> BoxFuture<'a, Result<IssuedTokens, OAuthError>>;

    fn token_exchange<'a>(
        &'a self,
        client: ClientAuth<'a>,
        subject_token: &'a SecretValue,
        subject_token_type: Option<&'a str>,
        scope: Option<&'a str>,
    ) -> BoxFuture<'a, Result<IssuedTokens, OAuthError>>;
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Presented {
    IdJag,
    Exchange,
}

pub struct ExchangeService<C, G, P> {
    clients: Arc<C>,
    grants: Arc<GrantService<G>>,
    verifier: Arc<dyn AssertionVerifier>,
    principals: Arc<dyn PrincipalDirectory>,
    replay: P,
    gate: Arc<dyn RuntimeGate>,
    apps: Vec<ExchangeApp>,
    clock: Arc<dyn Clock>,
    cfg: Arc<OAuthConfig>,
}

impl<C, G, P> ExchangeService<C, G, P>
where
    C: ClientResolver,
    G: GrantRepo,
    P: ReplayGuard,
{
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        clients: Arc<C>,
        grants: Arc<GrantService<G>>,
        verifier: Arc<dyn AssertionVerifier>,
        principals: Arc<dyn PrincipalDirectory>,
        replay: P,
        gate: Arc<dyn RuntimeGate>,
        apps: Vec<ExchangeApp>,
        clock: Arc<dyn Clock>,
        cfg: Arc<OAuthConfig>,
    ) -> ExchangeService<C, G, P> {
        ExchangeService {
            clients,
            grants,
            verifier,
            principals,
            replay,
            gate,
            apps,
            clock,
            cfg,
        }
    }

    /// The application behind the presented credentials. An unknown application and a wrong
    /// secret are answered alike.
    fn authenticate(&self, client: &ClientAuth<'_>) -> Result<(), OAuthError> {
        let denied = || OAuthError::invalid_client("the client is not allowed to use this grant");
        let app = self
            .apps
            .iter()
            .find(|app| app.client_id == client.client_id)
            .ok_or_else(denied)?;
        match (&app.secret, client.secret) {
            (None, _) => Ok(()),
            (Some(expected), Some(given)) if expected == given => Ok(()),
            (Some(_), _) => Err(denied()),
        }
    }

    fn licensed(&self, feature: FeatureId, scope_key: &str) -> Result<(), OAuthError> {
        match self.gate.runtime(feature, scope_key) {
            RuntimeDecision::Allowed => Ok(()),
            RuntimeDecision::Skip | RuntimeDecision::Block => Err(OAuthError::new(
                OAuthErrorKind::UnauthorizedClient,
                "the license does not cover this grant",
            )),
        }
    }

    /// The audiences an ID-JAG may name: the gateway's base and its MCP resource.
    fn audiences(&self) -> [String; 2] {
        [self.cfg.issuer(), self.cfg.url("mcp")]
    }

    /// The scopes the credential carries: the requested ones among `litellm:mcp` and
    /// `litellm:llm`, `litellm:mcp` alone when none is requested. Nothing else is ever granted.
    fn scopes(raw: Option<&str>) -> Result<BTreeSet<OAuthScope>, OAuthError> {
        let requested: Vec<&str> = raw
            .map(|text| text.split_whitespace().collect())
            .unwrap_or_default();
        if requested.is_empty() {
            return Ok(BTreeSet::from([OAuthScope::LitellmMcp]));
        }
        requested
            .into_iter()
            .map(|name| match name {
                "litellm:mcp" => Ok(OAuthScope::LitellmMcp),
                "litellm:llm" => Ok(OAuthScope::LitellmLlm),
                _ => Err(OAuthError::new(
                    OAuthErrorKind::InvalidScope,
                    "the scope is not available to this grant",
                )),
            })
            .collect()
    }

    async fn redeem(
        &self,
        presented: Presented,
        client: &ClientAuth<'_>,
        token: &SecretValue,
        scope: Option<&str>,
    ) -> Result<IssuedTokens, OAuthError> {
        self.authenticate(client)?;
        self.licensed(
            FeatureId::McpIdpTokenExchange,
            &format!("oauth_client:{}", client.client_id),
        )?;
        let record = self.clients.resolve(client.client_id).await?;
        let scopes = Self::scopes(scope)?;
        let now = self.clock.now();
        let audiences = self.audiences();
        let verified = self
            .verifier
            .verify(
                token,
                (presented == Presented::IdJag).then_some(audiences.as_slice()),
                now,
            )
            .await
            .map_err(|refusal| match refusal {
                AssertionRefusal::Invalid => {
                    OAuthError::invalid_grant("the assertion is not valid")
                }
                AssertionRefusal::Unavailable => OAuthError::unavailable(),
            })?;
        let required: &[&str] = match presented {
            Presented::IdJag => &IDJAG_CLAIMS,
            Presented::Exchange => &EXCHANGE_CLAIMS,
        };
        if required
            .iter()
            .any(|name| verified.claims.get(*name).is_none_or(Value::is_null))
        {
            return Err(OAuthError::invalid_grant("a required claim is missing"));
        }
        if presented == Presented::IdJag {
            self.check_idjag(client, &verified).await?;
        }
        let principal = self.principal(&verified).await?;
        let grant = self
            .grants
            .issue(NewGrant {
                user: principal.user,
                client: &record,
                team: principal.team,
                kind: GrantKind::Mcp,
                audience: self.audience(&scopes)?,
                scopes,
            })
            .await?;
        tracing::info!(
            event = "oauth_assertion_grant_issued",
            grant = %grant.grant,
            client = %client.client_id,
            provider = %verified.provider,
        );
        Ok(grant)
    }

    /// The rules only an ID-JAG has: it is bound to the requesting application, carries no
    /// proof-of-possession it cannot honour, and is used once.
    async fn check_idjag(
        &self,
        client: &ClientAuth<'_>,
        verified: &VerifiedAssertion,
    ) -> Result<(), OAuthError> {
        if verified.claims.contains_key("cnf") {
            return Err(OAuthError::invalid_grant(
                "a sender constrained assertion is not accepted",
            ));
        }
        let text = |name: &str| verified.claims.get(name).and_then(Value::as_str);
        if text("client_id") != Some(client.client_id) {
            return Err(OAuthError::invalid_grant(
                "the assertion was issued for another client",
            ));
        }
        let (Some(issuer), Some(jti)) = (text("iss"), text("jti")) else {
            return Err(OAuthError::invalid_grant("a required claim is missing"));
        };
        match self
            .replay
            .first_use(&format!("idjag:{issuer}:{jti}"), verified.expires_at)
            .await
        {
            Ok(true) => Ok(()),
            Ok(false) => Err(OAuthError::invalid_grant("the assertion was already used")),
            Err(SessionStoreError::InvalidParams) => Err(OAuthError::invalid_grant(
                "the assertion lives longer than it may",
            )),
            Err(_) => {
                tracing::error!(event = "oauth_idjag_replay_store_unavailable");
                Err(OAuthError::unavailable())
            }
        }
    }

    /// A `jwt_key_mappings` row decides first and needs its feature licensed; without a row the
    /// claims select the user.
    async fn principal(&self, verified: &VerifiedAssertion) -> Result<Principal, OAuthError> {
        if let Some(mapped) = self.principals.mapped(verified).await? {
            self.licensed(
                FeatureId::JwtKeyMapping,
                &format!("identity_provider:{}", verified.provider),
            )?;
            return Ok(mapped);
        }
        self.principals
            .by_claims(verified)
            .await?
            .ok_or_else(|| OAuthError::invalid_grant("the subject is not a gateway user"))
    }

    /// The resource the credential is for: the MCP resource for `litellm:mcp`, the gateway base
    /// for a credential that only reaches the LLM routes.
    fn audience(&self, scopes: &BTreeSet<OAuthScope>) -> Result<Url, OAuthError> {
        let url = if scopes.contains(&OAuthScope::LitellmMcp) {
            self.cfg.url("mcp")
        } else {
            self.cfg.issuer()
        };
        Url::parse(&url).map_err(|_| OAuthError::server_error())
    }
}

impl<C, G, P> IdentityExchange for ExchangeService<C, G, P>
where
    C: ClientResolver,
    G: GrantRepo,
    P: ReplayGuard,
{
    fn jwt_bearer<'a>(
        &'a self,
        client: ClientAuth<'a>,
        assertion: &'a SecretValue,
        scope: Option<&'a str>,
    ) -> BoxFuture<'a, Result<IssuedTokens, OAuthError>> {
        Box::pin(async move {
            self.redeem(Presented::IdJag, &client, assertion, scope)
                .await
        })
    }

    fn token_exchange<'a>(
        &'a self,
        client: ClientAuth<'a>,
        subject_token: &'a SecretValue,
        subject_token_type: Option<&'a str>,
        scope: Option<&'a str>,
    ) -> BoxFuture<'a, Result<IssuedTokens, OAuthError>> {
        Box::pin(async move {
            if subject_token_type.is_some_and(|kind| !JWT_TOKEN_TYPES.contains(&kind)) {
                return Err(OAuthError::invalid_request(
                    "the subject token type is not supported",
                ));
            }
            self.redeem(Presented::Exchange, &client, subject_token, scope)
                .await
        })
    }
}

/// The client credentials of an `Authorization: Basic` header (RFC 6749 §2.3.1): user id and
/// password are form-urlencoded before they are joined with a colon. `None` for anything else.
pub fn basic_credentials(header: &str) -> Option<(String, SecretValue)> {
    let encoded = header
        .strip_prefix("Basic ")
        .or_else(|| header.strip_prefix("basic "))?;
    let decoded = zeroize::Zeroizing::new(STANDARD.decode(encoded.trim()).ok()?);
    let text = std::str::from_utf8(&decoded).ok()?;
    let (id, secret) = text.split_once(':')?;
    Some((form_decode(id)?, SecretValue::new(form_decode(secret)?)))
}

fn form_decode(raw: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while at < bytes.len() {
        match bytes[at] {
            b'%' => {
                let hex = raw.get(at + 1..at + 3)?;
                out.push(u8::from_str_radix(hex, 16).ok()?);
                at += 3;
            }
            b'+' => {
                out.push(b' ');
                at += 1;
            }
            other => {
                out.push(other);
                at += 1;
            }
        }
    }
    String::from_utf8(out).ok()
}
