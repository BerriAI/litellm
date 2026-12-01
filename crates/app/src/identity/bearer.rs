//! API JWT and OAuth2 introspection authentication (design §8.21.8, plan Task 23, D3, D16).
//!
//! Both methods only *select* an existing entity, the way the webhook and the trusted-proxy headers
//! do: a mapped virtual key, or a user (and its team) the token proves. Every limit, model and
//! role still comes from that entity's rows, and the selection is resolved again on every request,
//! so a cached verdict never outlives the entity's availability.
//!
//! A JWT whose `iss` names an enabled provider is that provider's to judge: a token that fails
//! its checks is `Unauthenticated` and no other method is tried. Everything else goes to the
//! introspection endpoint when one is configured. The verdict is cached under the sha256 of the
//! token (positive: until the token or 60 s end, negative: 10 s); a token is never a cache key,
//! never logged and never part of an error.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::authz::{AuthMethod, KeyScope};
use litellm_domain::identity::jwt::JwtRejection;
use litellm_domain::identity::login::VerifiedAssertion;
use litellm_domain::identity::provider::{
    IntrospectionConfig, JwtConfig, ProviderConfig, Unregistered,
};
use litellm_domain::ids::{IdentityProviderId, TeamId, UserId};
use litellm_domain::license::feature::FeatureId;
use litellm_ports::clock::Clock;
use litellm_ports::identity::{
    IdentityRepo, IdentityRepoError, JwksSource, OidcCredentials, TokenIntrospector, VerifiedJwt,
};
use litellm_util::secret::SecretValue;
use moka::future::Cache;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use super::api_auth::BearerAuthentication;
use super::directory::{IdentityDirectory, LoadedProvider};
use super::login::{LoginFailure, UserResolver};
use crate::auth::{AuthError, Credentials, Selected, Selection};
use crate::license::{RuntimeDecision, RuntimeGate};

const MAX_ALLOW_CACHE: Duration = Duration::from_secs(60);
const DENY_CACHE: Duration = Duration::from_secs(10);
const CACHE_CAPACITY: u64 = 100_000;
const MAX_CLAIMS: usize = 256;
const MAX_CLAIM_VALUES: usize = 256;
const MAX_CLAIM_VALUE_CHARS: usize = 1024;

#[derive(Clone)]
enum Verdict {
    Allow(Selection),
    Deny,
}

#[derive(Clone)]
struct Cached {
    verdict: Verdict,
    until: Timestamp,
    generation: u64,
}

/// Where a verdict is cached: the sha256 of the method, the provider and the token, so a verdict
/// is never shared between methods or providers, and the directory generation it was reached
/// under, so a rebuilt directory never reuses it.
#[derive(Clone, Copy)]
struct Slot {
    key: [u8; 32],
    generation: u64,
}

/// The JWT and introspection methods over the identity directory.
pub struct TokenAuth<R, J, T, U, K, V, C> {
    directory: IdentityDirectory<R>,
    jwks: J,
    introspector: T,
    resolver: U,
    credentials: K,
    gate: V,
    clock: C,
    cache: Cache<[u8; 32], Cached>,
}

impl<R, J, T, U, K, V, C> TokenAuth<R, J, T, U, K, V, C>
where
    R: IdentityRepo,
    J: JwksSource,
    T: TokenIntrospector,
    U: UserResolver,
    K: OidcCredentials,
    V: RuntimeGate,
    C: Clock,
{
    pub fn new(
        directory: IdentityDirectory<R>,
        jwks: J,
        introspector: T,
        resolver: U,
        credentials: K,
        gate: V,
        clock: C,
    ) -> Self {
        TokenAuth {
            directory,
            jwks,
            introspector,
            resolver,
            credentials,
            gate,
            clock,
            cache: Cache::builder()
                .time_to_live(MAX_ALLOW_CACHE)
                .max_capacity(CACHE_CAPACITY)
                .build(),
        }
    }

    fn licensed(&self, feature: FeatureId, provider: &LoadedProvider) -> Result<(), AuthError> {
        match self.gate.runtime(feature, &provider.row.id.to_string()) {
            RuntimeDecision::Allowed => Ok(()),
            RuntimeDecision::Skip | RuntimeDecision::Block => {
                Err(AuthError::LicenseRequired { feature })
            }
        }
    }

    async fn cached(&self, slot: &Slot, now: Timestamp) -> Option<Verdict> {
        let hit = self.cache.get(&slot.key).await?;
        (hit.generation == slot.generation && hit.until > now).then_some(hit.verdict)
    }

    async fn remember(&self, slot: &Slot, verdict: Verdict, ttl: Duration, now: Timestamp) {
        let until = now.checked_add(ttl).unwrap_or(Timestamp::MAX);
        self.cache
            .insert(
                slot.key,
                Cached {
                    verdict,
                    until,
                    generation: slot.generation,
                },
            )
            .await;
    }

    async fn decided(&self, slot: &Slot, now: Timestamp) -> Option<Result<Selection, AuthError>> {
        match self.cached(slot, now).await? {
            Verdict::Allow(selection) => Some(Ok(selection)),
            Verdict::Deny => Some(Err(AuthError::Unauthenticated)),
        }
    }

    async fn select_jwt(
        &self,
        token: &SecretValue,
        issuer: &str,
        audiences: &[String],
        generation: u64,
        now: Timestamp,
    ) -> Result<Selection, AuthError> {
        let Some(provider) = audiences
            .iter()
            .find_map(|audience| self.directory.jwt_provider_for(issuer, audience))
        else {
            tracing::info!(
                event = "auth_rejected",
                reason = "jwt_audience",
                "no jwt provider accepts the token's audience"
            );
            return Err(AuthError::Unauthenticated);
        };
        let ProviderConfig::Jwt(cfg) = &provider.config else {
            return Err(AuthError::Unauthenticated);
        };
        self.licensed(FeatureId::JwtAuth, &provider)?;
        let slot = slot_of("jwt", provider.row.id, token, generation);
        if let Some(decided) = self.decided(&slot, now).await {
            return decided;
        }
        let verified = match self.jwks.verify_jwt(&provider.row, cfg, token, now).await {
            Ok(verified) => verified,
            Err(JwtRejection::JwksUnavailable) => {
                tracing::error!(event = "jwt_keys_unavailable", provider = %provider.row.id);
                return Err(AuthError::Unavailable);
            }
            Err(rejection) => {
                tracing::info!(event = "auth_rejected", reason = "jwt", check = ?rejection, provider = %provider.row.id);
                self.remember(&slot, Verdict::Deny, DENY_CACHE, now).await;
                return Err(AuthError::Unauthenticated);
            }
        };
        let selection = self.jwt_selection(&provider, cfg, &verified).await?;
        let ttl = until(verified.expires_at, now);
        self.remember(&slot, Verdict::Allow(selection.clone()), ttl, now)
            .await;
        Ok(selection)
    }

    async fn jwt_selection(
        &self,
        provider: &LoadedProvider,
        cfg: &JwtConfig,
        verified: &VerifiedJwt,
    ) -> Result<Selection, AuthError> {
        let method = AuthMethod::Jwt {
            provider: provider.row.id,
        };
        if let Some(key) = self.mapped_key(provider, &verified.claims).await? {
            tracing::info!(event = "jwt_key_mapped", provider = %provider.row.id, actor = %verified.subject, key = %key);
            return Ok(Selection::inference(method, Selected::Key(key)));
        }
        let user = self
            .resolver
            .resolve_user(assertion(provider, verified, cfg))
            .await
            .map_err(|failure| match failure {
                LoginFailure::Unavailable | LoginFailure::WebhookFailed => AuthError::Unavailable,
                LoginFailure::Denied(_)
                | LoginFailure::EmailInUse
                | LoginFailure::LicenseLimit
                | LoginFailure::LastPlatformAdmin => {
                    tracing::info!(event = "auth_rejected", reason = "jwt_user", failure = ?failure, provider = %provider.row.id);
                    AuthError::Unauthenticated
                }
            })?;
        let entity = self
            .team_entity(provider, cfg, &verified.claims, user)
            .await?;
        Ok(Selection {
            method,
            entity,
            scopes: scopes_of(cfg, &verified.claims),
            scope_org: provider.row.owner_org,
        })
    }

    /// The key a `jwt_key_mappings` row of the provider maps the token's claims to. A key outside
    /// the provider's scope is refused even if a row names it.
    async fn mapped_key(
        &self,
        provider: &LoadedProvider,
        claims: &Map<String, Value>,
    ) -> Result<Option<litellm_domain::ids::ApiKeyId>, AuthError> {
        let mappings = self
            .directory
            .repo()
            .list_jwt_key_mappings(provider.row.id)
            .await
            .map_err(repo_unavailable)?;
        let Some(mapping) = mappings
            .iter()
            .find(|m| claim_values(claims, &m.claim_name).contains(&m.claim_value))
        else {
            return Ok(None);
        };
        self.licensed(FeatureId::JwtKeyMapping, provider)?;
        let key = match self.directory.repo().mapped_key(mapping.key_id).await {
            Ok(key) => key,
            Err(IdentityRepoError::NotFound) => return Err(AuthError::Unauthenticated),
            Err(error) => return Err(repo_unavailable(error)),
        };
        if provider.row.owner_org.is_some_and(|owner| owner != key.org) {
            tracing::warn!(event = "auth_rejected", reason = "jwt_key_outside_scope", provider = %provider.row.id);
            return Err(AuthError::Unauthenticated);
        }
        Ok(Some(mapping.key_id))
    }

    /// The team the token acts in: the first team its claims name that lies in the provider's
    /// scope, else the provider's `unregistered_behavior`. A claimed team outside the scope is
    /// refused rather than replaced by the default.
    async fn team_entity(
        &self,
        provider: &LoadedProvider,
        cfg: &JwtConfig,
        claims: &Map<String, Value>,
        user: UserId,
    ) -> Result<Selected, AuthError> {
        jwt_team(self.directory.repo(), provider, cfg, claims, user).await
    }

    async fn select_introspected(
        &self,
        token: &SecretValue,
        generation: u64,
        now: Timestamp,
    ) -> Result<Selection, AuthError> {
        let provider = self
            .directory
            .introspection()
            .ok_or(AuthError::Unauthenticated)?;
        let ProviderConfig::Introspection(cfg) = &provider.config else {
            return Err(AuthError::Unauthenticated);
        };
        self.licensed(FeatureId::Oauth2Introspection, &provider)?;
        let slot = slot_of("introspection", provider.row.id, token, generation);
        if let Some(decided) = self.decided(&slot, now).await {
            return decided;
        }
        let secret = self
            .credentials
            .client_secret(&provider.row)
            .await
            .ok()
            .flatten()
            .ok_or_else(|| {
                tracing::error!(provider = %provider.row.id, "the introspection client secret is unavailable");
                AuthError::Unavailable
            })?;
        let result = self
            .introspector
            .introspect(&provider.row, cfg, &secret, token)
            .await
            .map_err(|error| {
                tracing::error!(event = "introspection_unavailable", provider = %provider.row.id, %error);
                AuthError::Unavailable
            })?;
        let selected = introspected_entity(cfg, &result.claims, result.active, result.exp, now);
        match selected {
            Some(entity) => {
                let ttl = result.exp.map_or(MAX_ALLOW_CACHE, |exp| until(exp, now));
                let selection = Selection::inference(
                    AuthMethod::Introspection {
                        provider: provider.row.id,
                    },
                    entity,
                );
                self.remember(&slot, Verdict::Allow(selection.clone()), ttl, now)
                    .await;
                Ok(selection)
            }
            None => {
                tracing::info!(event = "auth_rejected", reason = "introspection", provider = %provider.row.id);
                self.remember(&slot, Verdict::Deny, DENY_CACHE, now).await;
                Err(AuthError::Unauthenticated)
            }
        }
    }
}

impl<R, J, T, U, K, V, C> BearerAuthentication for TokenAuth<R, J, T, U, K, V, C>
where
    R: IdentityRepo,
    J: JwksSource,
    T: TokenIntrospector,
    U: UserResolver,
    K: OidcCredentials,
    V: RuntimeGate,
    C: Clock,
{
    fn recognizes(&self, creds: &Credentials) -> bool {
        self.jwks
            .peek(creds.token())
            .is_some_and(|jwt| self.directory.jwt_issuer_known(&jwt.issuer))
            || self.directory.introspection().is_some()
    }

    async fn select(&self, creds: &Credentials) -> Result<Selection, AuthError> {
        let token = creds.token();
        let generation = self.directory.generation();
        let now = self.clock.now();
        match self.jwks.peek(token) {
            Some(jwt) if self.directory.jwt_issuer_known(&jwt.issuer) => {
                self.select_jwt(token, &jwt.issuer, &jwt.audiences, generation, now)
                    .await
            }
            _ => self.select_introspected(token, generation, now).await,
        }
    }
}

fn slot_of(
    method: &str,
    provider: IdentityProviderId,
    token: &SecretValue,
    generation: u64,
) -> Slot {
    let mut hasher = Sha256::new();
    hasher.update(method.as_bytes());
    hasher.update([0]);
    hasher.update(provider.to_string().as_bytes());
    hasher.update([0]);
    hasher.update(token.expose().as_bytes());
    Slot {
        key: hasher.finalize().into(),
        generation,
    }
}

fn until(end: Timestamp, now: Timestamp) -> Duration {
    Duration::try_from(end.duration_since(now))
        .unwrap_or(Duration::ZERO)
        .min(MAX_ALLOW_CACHE)
}

fn repo_unavailable(error: IdentityRepoError) -> AuthError {
    tracing::error!(%error, "identity lookup for token authentication failed");
    AuthError::Unavailable
}

/// The scalar values of a claim: a string, or the strings, numbers and booleans of an array. A
/// string claim is also split on spaces, the OAuth form of a scope list.
pub(crate) fn claim_values(claims: &Map<String, Value>, name: &str) -> Vec<String> {
    let clipped = |s: &str| s.chars().take(MAX_CLAIM_VALUE_CHARS).collect::<String>();
    match claims.get(name) {
        Some(Value::String(one)) => vec![clipped(one)],
        Some(Value::Array(many)) => many
            .iter()
            .filter_map(|v| match v {
                Value::String(s) => Some(clipped(s)),
                Value::Bool(b) => Some(b.to_string()),
                Value::Number(n) => Some(n.to_string()),
                Value::Null | Value::Array(_) | Value::Object(_) => None,
            })
            .take(MAX_CLAIM_VALUES)
            .collect(),
        Some(Value::Bool(b)) => vec![b.to_string()],
        Some(Value::Number(n)) => vec![n.to_string()],
        Some(Value::Null | Value::Object(_)) | None => Vec::new(),
    }
}

fn claim_table(claims: &Map<String, Value>) -> BTreeMap<String, Vec<String>> {
    claims
        .keys()
        .map(|name| (name.clone(), claim_values(claims, name)))
        .filter(|(_, values)| !values.is_empty())
        .take(MAX_CLAIMS)
        .collect()
}

fn first_claim(claims: &Map<String, Value>, name: Option<&str>) -> Option<String> {
    claim_values(claims, name?).into_iter().next()
}

pub(crate) fn assertion(
    provider: &LoadedProvider,
    verified: &VerifiedJwt,
    cfg: &JwtConfig,
) -> VerifiedAssertion {
    let claims = &verified.claims;
    VerifiedAssertion {
        provider: provider.row.id,
        subject: verified.subject.clone(),
        email: first_claim(claims, cfg.claim_map.email.as_deref()).filter(|e| !e.is_empty()),
        email_verified: match claims.get("email_verified") {
            Some(Value::Bool(b)) => Some(*b),
            Some(Value::String(s)) if s == "true" => Some(true),
            Some(Value::String(s)) if s == "false" => Some(false),
            _ => None,
        },
        tenant: None,
        display_name: None,
        groups: cfg
            .claim_map
            .roles
            .as_deref()
            .map(|name| claim_values(claims, name))
            .unwrap_or_default(),
        claims: claim_table(claims),
    }
}

/// The scopes a JWT caller holds: `inference`, plus the scopes of its `scopes` claim that a JWT
/// may carry. Admin scopes only when the provider allows them; they still gate nothing alone,
/// because the caller's role grants decide next (the two intersect). Unknown names and the
/// key-specific scopes are dropped.
fn scopes_of(cfg: &JwtConfig, claims: &Map<String, Value>) -> BTreeSet<KeyScope> {
    let claimed = cfg
        .claim_map
        .scopes
        .as_deref()
        .map(|name| claim_values(claims, name))
        .unwrap_or_default();
    let named = claimed
        .iter()
        .flat_map(|value| value.split_whitespace())
        .filter_map(|name| name.parse::<KeyScope>().ok())
        .filter(|scope| match scope {
            KeyScope::Inference | KeyScope::Mcp => true,
            KeyScope::AdminRead | KeyScope::AdminWrite => cfg.allow_admin_scopes,
            KeyScope::GuardrailsApply
            | KeyScope::GuardrailsReview
            | KeyScope::WorkflowsWrite
            | KeyScope::KeyClaimSelf => false,
        });
    BTreeSet::from([KeyScope::Inference])
        .into_iter()
        .chain(named)
        .collect()
}

/// The user and team an active introspection result selects, `None` when the result must be
/// refused: inactive, expired, or naming another client or audience than configured, or without a
/// user id. The result's own `role` and `scope` fields are never read.
fn introspected_entity(
    cfg: &IntrospectionConfig,
    claims: &Map<String, Value>,
    active: bool,
    exp: Option<Timestamp>,
    now: Timestamp,
) -> Option<Selected> {
    if !active || exp.is_some_and(|exp| exp <= now) {
        return None;
    }
    if let Some(expected) = &cfg.expected_client_id
        && claims.get("client_id").and_then(Value::as_str) != Some(expected.as_str())
    {
        return None;
    }
    if let Some(expected) = &cfg.expected_aud
        && !claim_values(claims, "aud").contains(expected)
    {
        return None;
    }
    let user: UserId = first_claim(claims, Some(cfg.user_field.as_str()))?
        .parse()
        .ok()?;
    let team: Option<TeamId> = match first_claim(claims, Some(cfg.team_field.as_str())) {
        None => None,
        Some(team) => Some(team.parse().ok()?),
    };
    Some(Selected::User {
        user,
        team,
        email: None,
    })
}

/// The team a verified JWT acts in: the first team its claims name that lies in the provider's
/// scope, else the provider's `unregistered_behavior`. A claimed team outside the scope is
/// refused rather than replaced by the default.
pub(crate) async fn jwt_team<R: IdentityRepo>(
    repo: &R,
    provider: &LoadedProvider,
    cfg: &JwtConfig,
    claims: &Map<String, Value>,
    user: UserId,
) -> Result<Selected, AuthError> {
    let claimed: Vec<String> = [&cfg.claim_map.team_id, &cfg.claim_map.team_ids]
        .into_iter()
        .flatten()
        .flat_map(|name| claim_values(claims, name))
        .collect();
    if claimed.is_empty() {
        return Ok(match cfg.unregistered_behavior {
            Unregistered::Reject => Selected::User {
                user,
                team: None,
                email: None,
            },
            Unregistered::DefaultTeam(team) => Selected::DefaultTeam { user, team },
        });
    }
    let teams: Vec<TeamId> = claimed.iter().filter_map(|t| t.parse().ok()).collect();
    let orgs = repo.team_orgs(&teams).await.map_err(repo_unavailable)?;
    let team = teams.into_iter().find(|t| {
        orgs.get(t)
            .is_some_and(|org| provider.row.owner_org.is_none_or(|owner| owner == *org))
    });
    match team {
        Some(team) => Ok(Selected::User {
            user,
            team: Some(team),
            email: None,
        }),
        None => {
            tracing::info!(event = "auth_rejected", reason = "jwt_team_scope", provider = %provider.row.id);
            Err(AuthError::Unauthenticated)
        }
    }
}
