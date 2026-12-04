//! Identity provider diagnostics (design §8.21.14; plan Task 31): `test` (connectivity, discovery,
//! JWKS and SAML metadata self-check), `jwks/refresh`, and the debug login that shows what a
//! provider asserts with its values redacted. Nothing here writes to the database, issues a
//! session or creates a user. Failures name the step that failed, never a URL, body or secret.

use std::collections::BTreeMap;
use std::future::Future;
use std::net::Ipv4Addr;
use std::sync::Arc;
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::identity::login::VerifiedAssertion;
use litellm_domain::identity::provider::{
    AuthWebhookConfig, IntrospectionConfig, OidcConfig, ProviderConfig, SamlConfig,
    SsoWebhookConfig, validate_config,
};
use litellm_domain::identity::webhook::AuthWebhookRequest;
use litellm_domain::ids::{EventId, IdentityProviderId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::{Entitlement, entitled};
use litellm_ports::identity::{
    AuthWebhookClient, IdentityRepo, IdpError, JwtProbe, OidcClient, OidcCredentials, OidcExchange,
    OidcProbe, ProviderRow, SamlVerifier, SsoWebhookClient, TokenIntrospector, scope_of,
};
use litellm_ports::sessions::{FlowKind, FlowStore};
use litellm_ports::tenancy::Actor;
use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use url::Url;

use super::directory::{IdentityDirectory, LoadedProvider};
use super::providers::{IdentityError, provider_target};
use super::sessions::random_token;
use super::sso::{OidcStarted, SsoError};
use crate::admin::tenancy::audit_entry;
use crate::license::LicenseHandle;

const FLOW_TTL: Duration = Duration::from_secs(600);
const MAX_STATE_CHARS: usize = 128;
const MAX_REDACTED_VALUES: usize = 50;

/// One diagnostic step and how it went: `Err` carries the failure kind, an enum name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Check {
    pub name: &'static str,
    pub result: Result<(), &'static str>,
}

fn check(name: &'static str, result: Result<(), &'static str>) -> Check {
    Check { name, result }
}

fn idp_kind(error: IdpError) -> &'static str {
    match error {
        IdpError::Discovery => "discovery",
        IdpError::Jwks => "jwks",
        IdpError::Token => "token",
        IdpError::IdTokenRejected(_) => "id_token_rejected",
        IdpError::PolicyViolation => "policy_violation",
        IdpError::Unavailable => "unavailable",
    }
}

#[derive(Serialize, Deserialize)]
struct DebugFlow {
    provider: String,
    nonce: String,
    verifier: String,
    binding_sha256: String,
}

fn binding_hash(binding: &SecretValue) -> String {
    hex::encode(Sha256::digest(binding.expose().as_bytes()))
}

fn state_shaped(state: &str) -> bool {
    !state.is_empty()
        && state.len() <= MAX_STATE_CHARS
        && state
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn unavailable(error: impl std::fmt::Display) -> SsoError {
    tracing::error!(%error, "diagnostics dependency failed");
    SsoError::Unavailable
}

fn permit(actor: &Actor, action: Action, target: &Target) -> Result<(), IdentityError> {
    match authorize(&actor.subject, &action, target) {
        Decision::Allow => Ok(()),
        Decision::Deny(_) => Err(IdentityError::Forbidden),
    }
}

/// A missing provider is `NotFound` only to an actor who may write providers everywhere, and
/// `Forbidden` to anyone else, so an id of another tenant is never confirmed.
fn hide_missing(actor: &Actor, error: IdentityError) -> IdentityError {
    match error {
        IdentityError::NotFound
            if permit(
                actor,
                Action::Write(AdminResource::IdentityProviders),
                &provider_target(None),
            )
            .is_err() =>
        {
            IdentityError::Forbidden
        }
        other => other,
    }
}

fn masked(value: &str) -> Value {
    json!({
        "len": value.chars().count(),
        "prefix": value.chars().take(2).collect::<String>(),
    })
}

fn masked_email(email: &str) -> Value {
    match email.rsplit_once('@') {
        Some((_, domain)) => Value::String(format!("***@{domain}")),
        None => masked(email),
    }
}

fn masked_list(values: &[String]) -> Value {
    Value::Array(
        values
            .iter()
            .take(MAX_REDACTED_VALUES)
            .map(|value| masked(value))
            .collect(),
    )
}

/// What an assertion says with every value reduced: the email to its domain, every other string
/// to its length and first two characters.
fn redact(assertion: &VerifiedAssertion) -> Value {
    let claims: Map<String, Value> = assertion
        .claims
        .iter()
        .map(|(name, values)| (name.clone(), masked_list(values)))
        .collect();
    json!({
        "provider": assertion.provider.to_string(),
        "subject": masked(&assertion.subject),
        "email": assertion.email.as_deref().map(masked_email),
        "email_verified": assertion.email_verified,
        "tenant": assertion.tenant.as_deref().map(masked),
        "display_name": assertion.display_name.as_deref().map(masked),
        "groups": masked_list(&assertion.groups),
        "claims": claims,
    })
}

fn endpoint(base: &Url, segments: &[&str]) -> Result<Url, SsoError> {
    let mut url = base.clone();
    url.path_segments_mut()
        .map_err(|()| unavailable("public base url cannot carry a path"))?
        .pop_if_empty()
        .extend(segments);
    Ok(url)
}

/// Why a provider cannot take part in a debug login.
enum Refusal {
    Unknown,
    NotOidc,
    Inactive,
    LicenseRequired,
}

impl From<Refusal> for IdentityError {
    fn from(refusal: Refusal) -> IdentityError {
        match refusal {
            Refusal::Unknown => IdentityError::NotFound,
            Refusal::NotOidc => {
                IdentityError::Validation("debug login supports OIDC providers only".to_owned())
            }
            Refusal::Inactive => {
                IdentityError::Validation("the provider is not enabled and active".to_owned())
            }
            Refusal::LicenseRequired => IdentityError::LicenseRequired {
                feature: FeatureId::OrgIdp,
            },
        }
    }
}

impl From<Refusal> for SsoError {
    fn from(refusal: Refusal) -> SsoError {
        match refusal {
            Refusal::Unknown | Refusal::NotOidc | Refusal::Inactive => SsoError::UnknownState,
            Refusal::LicenseRequired => SsoError::LicenseRequired(FeatureId::OrgIdp),
        }
    }
}

pub struct ProviderDiagnostics<R, O, J, K, T, W, F> {
    directory: IdentityDirectory<R>,
    oidc: O,
    jwt: J,
    credentials: K,
    introspector: T,
    webhook: W,
    saml: Arc<dyn SamlVerifier>,
    flows: F,
    license: LicenseHandle,
    callback: Url,
}

impl<R, O, J, K, T, W, F> ProviderDiagnostics<R, O, J, K, T, W, F>
where
    R: IdentityRepo,
    O: OidcClient + OidcProbe,
    J: JwtProbe,
    K: OidcCredentials,
    T: TokenIntrospector,
    W: AuthWebhookClient + SsoWebhookClient,
    F: FlowStore,
{
    /// `public_base_url` is where the browser reaches the gateway: a debug login returns to
    /// `<base>/auth/v1/oidc/debug/callback`, which the provider must list as a redirect URI.
    #[allow(clippy::too_many_arguments)] // one argument per collaborator, wired once at startup
    pub fn new(
        directory: IdentityDirectory<R>,
        oidc: O,
        jwt: J,
        credentials: K,
        introspector: T,
        webhook: W,
        saml: Arc<dyn SamlVerifier>,
        flows: F,
        license: LicenseHandle,
        public_base_url: &Url,
    ) -> Result<Self, SsoError> {
        Ok(Self {
            directory,
            oidc,
            jwt,
            credentials,
            introspector,
            webhook,
            saml,
            flows,
            license,
            callback: endpoint(
                public_base_url,
                &["auth", "v1", "oidc", "debug", "callback"],
            )?,
        })
    }

    async fn writable(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
    ) -> Result<ProviderRow, IdentityError> {
        let row = self
            .directory
            .repo()
            .get_provider(id)
            .await
            .map_err(|error| hide_missing(actor, error.into()))?;
        permit(
            actor,
            Action::Write(AdminResource::IdentityProviders),
            &provider_target(row.owner_org),
        )?;
        Ok(row)
    }

    /// Runs every check the provider's kind has; kinds that call nowhere have none.
    pub async fn test(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
    ) -> Result<Vec<Check>, IdentityError> {
        let row = self.writable(actor, id).await?;
        let config = validate_config(row.kind, scope_of(row.owner_org), &row.config)?;
        Ok(match &config {
            ProviderConfig::Oidc(cfg) => vec![
                check(
                    "discovery",
                    self.oidc.probe_discovery(&row, cfg).await.map_err(idp_kind),
                ),
                check(
                    "jwks",
                    OidcProbe::refresh_jwks(&self.oidc, &row, cfg)
                        .await
                        .map_err(idp_kind),
                ),
            ],
            ProviderConfig::Saml(cfg) => vec![check("metadata", self.saml_metadata(cfg))],
            ProviderConfig::Jwt(cfg) => vec![check(
                "jwks",
                self.jwt.refresh_jwks(&row, cfg).await.map_err(idp_kind),
            )],
            ProviderConfig::Introspection(cfg) => {
                vec![check("introspection", self.introspection(&row, cfg).await)]
            }
            ProviderConfig::AuthWebhook(cfg) => {
                vec![check("webhook", self.auth_webhook(&row, cfg).await)]
            }
            ProviderConfig::SsoWebhook(cfg) => {
                vec![check("webhook", self.sso_webhook(&row, cfg).await)]
            }
            ProviderConfig::Scim(_) | ProviderConfig::Oauth2Proxy(_) => Vec::new(),
        })
    }

    /// Fetches the provider's JWK Set again on this instance, past the cache and its cooldown, and
    /// once that succeeded records the refresh on the provider row: the configuration revision
    /// bump reloads the provider on every instance, and each drops the copy it fetched before
    /// `started` and fetches the set again (a refresh that failed changes nothing anywhere).
    pub async fn refresh_jwks(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
    ) -> Result<Check, IdentityError> {
        let row = self.writable(actor, id).await?;
        let config = validate_config(row.kind, scope_of(row.owner_org), &row.config)?;
        let started = Timestamp::now();
        let refreshed = match &config {
            ProviderConfig::Oidc(cfg) => OidcProbe::refresh_jwks(&self.oidc, &row, cfg).await,
            ProviderConfig::Jwt(cfg) => self.jwt.refresh_jwks(&row, cfg).await,
            _ => {
                return Err(IdentityError::Validation(
                    "the provider has no JWK Set".to_owned(),
                ));
            }
        };
        if refreshed.is_ok() {
            let audit = audit_entry(actor, EventId::new(ulid::Ulid::new()));
            self.directory
                .repo()
                .mark_jwks_refreshed(&audit, id, started)
                .await?;
        }
        Ok(check("jwks", refreshed.map_err(idp_kind)))
    }

    fn saml_metadata(&self, cfg: &SamlConfig) -> Result<(), &'static str> {
        match self.saml.check_idp_metadata(cfg, Timestamp::now()) {
            Ok(status) if status.expired => Err("expired"),
            Ok(_) => Ok(()),
            Err(_) => Err("unusable"),
        }
    }

    async fn introspection(
        &self,
        row: &ProviderRow,
        cfg: &IntrospectionConfig,
    ) -> Result<(), &'static str> {
        let secret = self
            .credentials
            .client_secret(row)
            .await
            .map_err(idp_kind)?
            .ok_or("credential_missing")?;
        self.introspector
            .introspect(row, cfg, &secret, &random_token())
            .await
            .map(drop)
            .map_err(idp_kind)
    }

    async fn auth_webhook(
        &self,
        row: &ProviderRow,
        cfg: &AuthWebhookConfig,
    ) -> Result<(), &'static str> {
        let hmac = AuthWebhookClient::hmac_key(&self.webhook, row)
            .await
            .map_err(idp_kind)?;
        let request = AuthWebhookRequest {
            method: "GET".to_owned(),
            path: "/diagnostics/test".to_owned(),
            client_ip: Ipv4Addr::UNSPECIFIED.into(),
            headers: BTreeMap::new(),
            credential_sha256: hex::encode(Sha256::digest(random_token().expose().as_bytes())),
        };
        self.webhook
            .decide(row, cfg, &hmac, &request, None)
            .await
            .map(drop)
            .map_err(idp_kind)
    }

    async fn sso_webhook(
        &self,
        row: &ProviderRow,
        cfg: &SsoWebhookConfig,
    ) -> Result<(), &'static str> {
        let hmac = SsoWebhookClient::hmac_key(&self.webhook, row)
            .await
            .map_err(idp_kind)?;
        let assertion = VerifiedAssertion {
            provider: row.id,
            subject: "diagnostics-probe".to_owned(),
            email: None,
            email_verified: None,
            tenant: None,
            display_name: None,
            groups: Vec::new(),
            claims: BTreeMap::new(),
        };
        self.webhook
            .enrich(row, cfg, &hmac, &assertion)
            .await
            .map(drop)
            .map_err(idp_kind)
    }

    /// The enabled, active OIDC provider `id`; an organization's provider also needs `org_idp`.
    fn debuggable(
        &self,
        id: IdentityProviderId,
    ) -> Result<(Arc<LoadedProvider>, OidcConfig), Refusal> {
        let Some(loaded) = self.directory.active_provider(id) else {
            return Err(match self.directory.provider(id) {
                None => Refusal::Unknown,
                Some(known) if !matches!(known.config, ProviderConfig::Oidc(_)) => Refusal::NotOidc,
                Some(_) => Refusal::Inactive,
            });
        };
        let ProviderConfig::Oidc(cfg) = &loaded.config else {
            return Err(Refusal::NotOidc);
        };
        let cfg = cfg.clone();
        if loaded.row.owner_org.is_some()
            && !matches!(
                entitled(&self.license.load(), FeatureId::OrgIdp),
                Entitlement::Entitled
            )
        {
            return Err(Refusal::LicenseRequired);
        }
        Ok((loaded, cfg))
    }

    /// Starts an OIDC login at `id` that ends in redacted claims instead of a session
    /// (`debug_login`: platform administrators only).
    pub async fn debug_start(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
    ) -> Result<OidcStarted, IdentityError> {
        permit(actor, Action::DebugLogin, &Target::default())?;
        let (loaded, cfg) = self.debuggable(id)?;
        let begun = self
            .oidc
            .begin(&loaded.row, &cfg, &self.callback)
            .await
            .map_err(|error| {
                IdentityError::Validation(format!(
                    "the provider did not start a login: {}",
                    idp_kind(error)
                ))
            })?;
        let binding = random_token();
        let record = DebugFlow {
            provider: id.to_string(),
            nonce: begun.nonce.expose().to_owned(),
            verifier: begun.pkce_verifier.expose().to_owned(),
            binding_sha256: binding_hash(&binding),
        };
        let parked = serde_json::to_vec(&record)
            .map_err(|error| IdentityError::Persistence(error.to_string()))?;
        self.flows
            .put(FlowKind::OidcDebug, &begun.state, &parked, FLOW_TTL)
            .await
            .map_err(|error| IdentityError::Persistence(error.to_string()))?;
        tracing::info!(event = "oidc_debug_login_started", provider = %id);
        Ok(OidcStarted {
            authorize_url: begun.authorize_url,
            binding,
        })
    }

    /// Completes a debug login: the redacted claims. The state works once, only for the browser
    /// that holds the binding secret of `debug_start`, and nothing is stored.
    pub async fn debug_callback(
        &self,
        state: &str,
        code: SecretValue,
        binding: &SecretValue,
    ) -> Result<Value, SsoError> {
        if !state_shaped(state) {
            return Err(SsoError::UnknownState);
        }
        let parked = self
            .flows
            .take(FlowKind::OidcDebug, state)
            .await
            .map_err(unavailable)?
            .ok_or(SsoError::UnknownState)?;
        let record: DebugFlow = serde_json::from_slice(&parked).map_err(unavailable)?;
        if SecretValue::new(binding_hash(binding)) != SecretValue::new(record.binding_sha256) {
            tracing::warn!(event = "oidc_debug_binding_mismatch");
            return Err(SsoError::UnknownState);
        }
        let id = record
            .provider
            .parse::<IdentityProviderId>()
            .map_err(unavailable)?;
        let (loaded, cfg) = self.debuggable(id)?;
        let secret = self
            .credentials
            .client_secret(&loaded.row)
            .await
            .map_err(SsoError::Idp)?;
        let nonce = SecretValue::new(record.nonce);
        let completed = self
            .oidc
            .complete(
                &loaded.row,
                &cfg,
                secret.as_ref(),
                OidcExchange {
                    code,
                    pkce_verifier: SecretValue::new(record.verifier),
                    nonce: &nonce,
                    redirect_uri: &self.callback,
                },
            )
            .await
            .map_err(SsoError::Idp)?;
        tracing::info!(event = "oidc_debug_login_completed", provider = %id);
        Ok(redact(&completed.assertion))
    }
}

/// What the HTTP layer needs from provider diagnostics.
pub trait DiagnosticsFlows: Send + Sync + 'static {
    fn test(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
    ) -> impl Future<Output = Result<Vec<Check>, IdentityError>> + Send;

    fn refresh_jwks(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
    ) -> impl Future<Output = Result<Check, IdentityError>> + Send;

    fn debug_start(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
    ) -> impl Future<Output = Result<OidcStarted, IdentityError>> + Send;

    fn debug_callback(
        &self,
        state: &str,
        code: SecretValue,
        binding: &SecretValue,
    ) -> impl Future<Output = Result<Value, SsoError>> + Send;
}

impl<R, O, J, K, T, W, F> DiagnosticsFlows for ProviderDiagnostics<R, O, J, K, T, W, F>
where
    R: IdentityRepo,
    O: OidcClient + OidcProbe,
    J: JwtProbe,
    K: OidcCredentials,
    T: TokenIntrospector,
    W: AuthWebhookClient + SsoWebhookClient,
    F: FlowStore,
    ProviderDiagnostics<R, O, J, K, T, W, F>: Send + Sync + 'static,
{
    fn test(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
    ) -> impl Future<Output = Result<Vec<Check>, IdentityError>> + Send {
        ProviderDiagnostics::test(self, actor, id)
    }

    fn refresh_jwks(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
    ) -> impl Future<Output = Result<Check, IdentityError>> + Send {
        ProviderDiagnostics::refresh_jwks(self, actor, id)
    }

    fn debug_start(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
    ) -> impl Future<Output = Result<OidcStarted, IdentityError>> + Send {
        ProviderDiagnostics::debug_start(self, actor, id)
    }

    fn debug_callback(
        &self,
        state: &str,
        code: SecretValue,
        binding: &SecretValue,
    ) -> impl Future<Output = Result<Value, SsoError>> + Send {
        ProviderDiagnostics::debug_callback(self, state, code, binding)
    }
}
