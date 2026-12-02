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
use litellm_domain::ids::{ApiKeyId, IdentityProviderId, TeamId, UserId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::oauth::grant::GrantKind;
use litellm_domain::oauth::scope::OAuthScope;
use litellm_ports::clock::Clock;
use litellm_ports::oauth::GrantRepo;
use litellm_ports::sessions::{ReplayGuard, SessionStoreError};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value};
use url::Url;

use litellm_domain::identity::jwt::JwtRejection;
use litellm_domain::identity::provider::{JwtConfig, ProviderConfig};
use litellm_ports::identity::{IdentityRepo, IdentityRepoError, JwksSource, VerifiedJwt};

use super::authorize::UserTeams;
use super::grants::{GrantService, IssuedTokens, NewGrant};
use super::registration::ClientResolver;
use super::{OAuthConfig, OAuthError, OAuthErrorKind};
use crate::auth::{AuthError, Selected};
use crate::identity::bearer::{assertion as jwt_assertion, claim_values, jwt_team};
use crate::identity::directory::{IdentityDirectory, LoadedProvider};
use crate::identity::login::{LoginFailure, UserResolver};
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
    /// The key a `jwt_key_mappings` row mapped the assertion to; the grant carries its limits.
    pub key: Option<ApiKeyId>,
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
                key: principal.key,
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
        match bytes.get(at).copied() {
            Some(b'%') => {
                let hex = raw.get(at + 1..at + 3)?;
                out.push(u8::from_str_radix(hex, 16).ok()?);
                at += 3;
            }
            Some(b'+') => {
                out.push(b' ');
                at += 1;
            }
            Some(other) => {
                out.push(other);
                at += 1;
            }
            None => break,
        }
    }
    String::from_utf8(out).ok()
}

/// The identity provider side of the exchange grants over the gateway's own JWT authentication:
/// the provider directory, the JWK Set verification and the login resolver that API requests
/// authenticate with. An assertion is judged by the very rules a bearer token is, and the licence
/// of the provider's JWT authentication applies to it.
pub struct IdentityAssertions<R, J, U, T> {
    directory: IdentityDirectory<R>,
    jwks: J,
    users: Arc<U>,
    teams: T,
    gate: Arc<dyn RuntimeGate>,
}

impl<R, J, U, T> IdentityAssertions<R, J, U, T> {
    pub fn new(
        directory: IdentityDirectory<R>,
        jwks: J,
        users: Arc<U>,
        teams: T,
        gate: Arc<dyn RuntimeGate>,
    ) -> IdentityAssertions<R, J, U, T> {
        IdentityAssertions {
            directory,
            jwks,
            users,
            teams,
            gate,
        }
    }
}

fn identity_unavailable(error: impl std::fmt::Display) -> OAuthError {
    tracing::error!(event = "oauth_identity_lookup_failed", %error);
    OAuthError::unavailable()
}

impl<R, J, U, T> IdentityAssertions<R, J, U, T>
where
    R: IdentityRepo,
    J: JwksSource,
    U: UserResolver,
    T: UserTeams,
{
    /// The JWT provider of an assertion's verified provider id.
    fn jwt_provider(
        &self,
        assertion: &VerifiedAssertion,
    ) -> Result<(Arc<LoadedProvider>, JwtConfig), OAuthError> {
        let provider = self
            .directory
            .provider(assertion.provider)
            .ok_or_else(|| OAuthError::invalid_grant("the identity provider is gone"))?;
        match &provider.config {
            ProviderConfig::Jwt(cfg) => {
                let cfg = cfg.clone();
                Ok((provider, cfg))
            }
            _ => Err(OAuthError::invalid_grant("the identity provider is gone")),
        }
    }

    /// The team a user acts in when no key decides it: what the claims and the provider's default
    /// name, else the one team the user belongs to.
    async fn team_of(
        &self,
        provider: &LoadedProvider,
        cfg: &JwtConfig,
        assertion: &VerifiedAssertion,
        user: UserId,
    ) -> Result<TeamId, OAuthError> {
        let selected = jwt_team(
            self.directory.repo(),
            provider,
            cfg,
            &assertion.claims,
            user,
        )
        .await
        .map_err(|error| match error {
            AuthError::Unavailable => OAuthError::unavailable(),
            _ => OAuthError::invalid_grant("the team of the assertion is not available"),
        })?;
        match selected {
            Selected::User {
                team: Some(team), ..
            }
            | Selected::DefaultTeam { team, .. } => Ok(team),
            _ => match self.teams.teams(user).await?.as_slice() {
                [only] => Ok(only.id),
                _ => Err(OAuthError::invalid_grant(
                    "no team can be chosen for the subject",
                )),
            },
        }
    }
}

impl<R, J, U, T> AssertionVerifier for IdentityAssertions<R, J, U, T>
where
    R: IdentityRepo + 'static,
    J: JwksSource + 'static,
    U: UserResolver + 'static,
    T: UserTeams + 'static,
{
    fn verify(
        &self,
        assertion: &SecretValue,
        audiences: Option<&[String]>,
        now: Timestamp,
    ) -> BoxFuture<'_, Result<VerifiedAssertion, AssertionRefusal>> {
        let token = assertion.clone();
        let allowed = audiences.map(<[String]>::to_vec);
        Box::pin(async move {
            let refused = |reason: &'static str| {
                tracing::info!(event = "oauth_assertion_rejected", reason);
                AssertionRefusal::Invalid
            };
            let jwt = self.jwks.peek(&token).ok_or_else(|| refused("not_a_jwt"))?;
            let provider = jwt
                .audiences
                .iter()
                .filter(|audience| allowed.as_ref().is_none_or(|set| set.contains(audience)))
                .find_map(|audience| self.directory.jwt_provider_for(&jwt.issuer, audience))
                .ok_or_else(|| refused("issuer_or_audience"))?;
            let ProviderConfig::Jwt(cfg) = &provider.config else {
                return Err(refused("provider_kind"));
            };
            match self
                .gate
                .runtime(FeatureId::JwtAuth, &provider.row.id.to_string())
            {
                RuntimeDecision::Allowed => {}
                RuntimeDecision::Skip | RuntimeDecision::Block => return Err(refused("licence")),
            }
            let verified = self
                .jwks
                .verify_jwt(&provider.row, cfg, &token, now)
                .await
                .map_err(|rejection| match rejection {
                    JwtRejection::JwksUnavailable => {
                        tracing::error!(event = "jwt_keys_unavailable", provider = %provider.row.id);
                        AssertionRefusal::Unavailable
                    }
                    other => {
                        tracing::info!(event = "oauth_assertion_rejected", check = ?other, provider = %provider.row.id);
                        AssertionRefusal::Invalid
                    }
                })?;
            Ok(VerifiedAssertion {
                provider: provider.row.id,
                subject: verified.subject,
                claims: verified.claims,
                expires_at: verified.expires_at,
            })
        })
    }
}

impl<R, J, U, T> PrincipalDirectory for IdentityAssertions<R, J, U, T>
where
    R: IdentityRepo + 'static,
    J: JwksSource + 'static,
    U: UserResolver + 'static,
    T: UserTeams + 'static,
{
    fn mapped(
        &self,
        assertion: &VerifiedAssertion,
    ) -> BoxFuture<'_, Result<Option<Principal>, OAuthError>> {
        let assertion = assertion.clone();
        Box::pin(async move {
            let (provider, _) = self.jwt_provider(&assertion)?;
            let mappings = self
                .directory
                .repo()
                .list_jwt_key_mappings(provider.row.id)
                .await
                .map_err(identity_unavailable)?;
            let Some(mapping) = mappings.iter().find(|row| {
                claim_values(&assertion.claims, &row.claim_name).contains(&row.claim_value)
            }) else {
                return Ok(None);
            };
            let refused = || OAuthError::invalid_grant("the mapped key cannot be used");
            let key = match self.directory.repo().mapped_key(mapping.key_id).await {
                Ok(key) => key,
                Err(IdentityRepoError::NotFound) => return Err(refused()),
                Err(error) => return Err(identity_unavailable(error)),
            };
            // A key outside the provider's scope is refused even if a row names it, and so is a
            // key that is blocked, revoked or expired, and one with no user to hold the grant.
            if provider.row.owner_org.is_some_and(|owner| owner != key.org) || !key.active {
                tracing::warn!(event = "oauth_mapped_key_refused", provider = %provider.row.id, key = %mapping.key_id);
                return Err(refused());
            }
            let user = key.owner_user.ok_or_else(refused)?;
            Ok(Some(Principal {
                user,
                team: key.team,
                key: Some(mapping.key_id),
            }))
        })
    }

    fn by_claims(
        &self,
        assertion: &VerifiedAssertion,
    ) -> BoxFuture<'_, Result<Option<Principal>, OAuthError>> {
        let assertion = assertion.clone();
        Box::pin(async move {
            let (provider, cfg) = self.jwt_provider(&assertion)?;
            let verified = VerifiedJwt {
                provider: provider.row.id,
                subject: assertion.subject.clone(),
                claims: assertion.claims.clone(),
                expires_at: assertion.expires_at,
            };
            let user = match self
                .users
                .resolve_user(jwt_assertion(&provider, &verified, &cfg))
                .await
            {
                Ok(user) => user,
                Err(LoginFailure::Unavailable | LoginFailure::WebhookFailed) => {
                    return Err(OAuthError::unavailable());
                }
                Err(failure) => {
                    tracing::info!(event = "oauth_assertion_user_refused", failure = ?failure, provider = %provider.row.id);
                    return Ok(None);
                }
            };
            let team = self.team_of(&provider, &cfg, &assertion, user).await?;
            Ok(Some(Principal {
                user,
                team,
                key: None,
            }))
        })
    }
}
