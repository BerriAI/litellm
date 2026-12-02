//! Browser single sign-on with OpenID Connect and SAML 2.0 (design §8.21.4, plan Tasks 20 and 21):
//! the redirect to the provider and the callback that ends in a session.
//!
//! `oidc_start` parks the one-time values of a flow (nonce, PKCE verifier, return path, and the
//! hash of a browser binding secret) under the `state` for ten minutes; `oidc_callback` takes them
//! back exactly once. The binding secret goes to the browser in a cookie of its own, so a callback
//! URL started by someone else cannot sign this browser in (login CSRF). After the protocol check
//! the login runs through [`LoginOrchestrator`], which always issues a session with a fresh id:
//! a session id the browser held before the login is never carried over.
//!
//! `saml_start` parks the return path under the id of its `AuthnRequest`, which the response brings
//! back as `RelayState`; `saml_acs` verifies the response off the async threads, records the
//! assertion as used (Redis down means refused), and only then runs the login.
//!
//! The errors a caller may show are deliberately coarse: whether an account, an invitation or a
//! domain exists is never told, only logged.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use jiff::SignedDuration;
use litellm_domain::identity::provider::{
    OidcTemplate, ProviderConfig, ProviderKind, SamlConfig, required_features,
};
use litellm_domain::ids::IdentityProviderId;
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::{Entitlement, entitled};
use litellm_ports::agent_identity::{VerifiedSubjectLogin, VerifiedSubjectSink};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::identity::{
    IdentityRepo, IdpError, LoginRepo, OidcClient, OidcCredentials, OidcExchange, ProviderRow,
    SAML_CLOCK_SKEW_S, SamlCredentials, SamlExpectations, SamlRejection, SamlVerifier, SpKeys,
    SsoWebhookClient, VerifiedSaml,
};
use litellm_ports::mcp::{LoginCapture, LoginCaptureSink};
use litellm_ports::sessions::{FlowKind, FlowStore, ReplayGuard, SessionStore, SessionStoreError};
use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use url::Url;

use super::directory::LoadedProvider;
use super::login::{LoginFailure, LoginOrchestrator};
use super::sessions::{IssuedSession, Sessions, random_token};
use crate::auth::RequestContext;
use crate::license::LicenseHandle;

/// How long a started login can be completed.
const FLOW_TTL: Duration = Duration::from_secs(600);
const MAX_STATE_CHARS: usize = 128;
const MAX_RETURN_TO_CHARS: usize = 2048;
const DEFAULT_RETURN_TO: &str = "/";

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SsoError {
    #[error("unknown identity provider")]
    UnknownProvider,
    #[error("`{0:?}` requires a license")]
    LicenseRequired(FeatureId),
    #[error("return_to is not a same-origin path")]
    InvalidReturnTo,
    #[error("login is not allowed from this address")]
    AddressNotAllowed,
    /// The state was never issued, was used, expired, or does not belong to this browser.
    #[error("unknown or expired login state")]
    UnknownState,
    /// The provider or its token was refused; the payload names the check that failed.
    #[error(transparent)]
    Idp(IdpError),
    /// The login was refused for a reason the caller must not learn.
    #[error("login refused")]
    Refused,
    #[error("license limit reached")]
    LicenseLimit,
    /// The SAML response was refused; the payload is for the audit log and is never shown.
    #[error("saml login refused")]
    Saml(SamlRejection),
    #[error("login is unavailable")]
    Unavailable,
}

impl From<LoginFailure> for SsoError {
    fn from(failure: LoginFailure) -> SsoError {
        match failure {
            LoginFailure::Denied(_)
            | LoginFailure::EmailInUse
            | LoginFailure::LastPlatformAdmin => SsoError::Refused,
            LoginFailure::LicenseLimit => SsoError::LicenseLimit,
            LoginFailure::WebhookFailed | LoginFailure::Unavailable => SsoError::Unavailable,
        }
    }
}

/// A started login: where to send the browser, and the secret to keep in a cookie of the
/// browser until it returns.
#[derive(Debug, Clone)]
pub struct OidcStarted {
    pub authorize_url: Url,
    pub binding: SecretValue,
}

/// A started SAML login: where to send the browser, and the secret to keep in a cookie of the
/// browser until the response comes back.
#[derive(Debug, Clone)]
pub struct SamlStarted {
    pub redirect_url: Url,
    pub binding: SecretValue,
}

#[derive(Serialize, Deserialize)]
struct FlowRecord {
    provider: String,
    nonce: String,
    verifier: String,
    return_to: Option<String>,
    binding_sha256: String,
}

fn binding_hash(binding: &SecretValue) -> String {
    hex::encode(Sha256::digest(binding.expose().as_bytes()))
}

/// Whether `raw` is a path of this origin a browser may be sent back to.
pub fn same_origin_path(raw: &str) -> bool {
    raw.chars().count() <= MAX_RETURN_TO_CHARS
        && raw.starts_with('/')
        && !raw.starts_with("//")
        && !raw.contains('\\')
        && !raw.chars().any(char::is_control)
}

fn state_shaped(state: &str) -> bool {
    !state.is_empty()
        && state.len() <= MAX_STATE_CHARS
        && state
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn unavailable(error: impl std::fmt::Display) -> SsoError {
    tracing::error!(%error, "sso dependency failed");
    SsoError::Unavailable
}

#[derive(Serialize, Deserialize)]
struct SamlFlowRecord {
    provider: String,
    return_to: Option<String>,
    binding_sha256: String,
}

struct SamlFlow {
    request_id: String,
    return_to: Option<String>,
}

/// Logs why a SAML response was refused, for the audit trail, and returns the error whose text
/// names no reason.
fn refused(provider: IdentityProviderId, rejection: SamlRejection) -> SsoError {
    tracing::warn!(event = "saml_login_refused", provider = %provider, reason = %rejection);
    SsoError::Saml(rejection)
}

fn endpoint(base: &Url, segments: &[&str]) -> Result<Url, SsoError> {
    let mut url = base.clone();
    url.path_segments_mut()
        .map_err(|()| unavailable("public base url cannot carry a path"))?
        .pop_if_empty()
        .extend(segments);
    Ok(url)
}

pub struct Sso<L, S, C, I, G, W, F, O, K, V, P> {
    sessions: Arc<Sessions<L, S, C, I>>,
    login: LoginOrchestrator<L, S, C, I, G, W>,
    flows: F,
    oidc: O,
    credentials: K,
    saml: Arc<V>,
    saml_credentials: P,
    license: LicenseHandle,
    callback: Url,
    saml_base: Url,
    default_return_to: String,
    login_capture: Option<Arc<dyn LoginCaptureSink>>,
    subjects: Option<Arc<dyn VerifiedSubjectSink>>,
}

/// A provider the sign-in page may offer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoginProvider {
    pub id: IdentityProviderId,
    pub name: String,
    pub kind: ProviderKind,
}

impl<L, S, C, I, G, W, F, O, K, V, P> Sso<L, S, C, I, G, W, F, O, K, V, P>
where
    L: LoginRepo,
    S: SessionStore,
    C: Clock,
    I: IdentityRepo,
    G: IdGen,
    W: SsoWebhookClient,
    F: FlowStore + ReplayGuard,
    O: OidcClient,
    K: OidcCredentials,
    V: SamlVerifier + 'static,
    P: SamlCredentials,
{
    /// `public_base_url` is the address the browser reaches the gateway under; an OIDC provider is
    /// told to return to `<base>/auth/v1/oidc/callback`, a SAML one to post to
    /// `<base>/auth/v1/saml/<provider id>/acs`.
    #[allow(clippy::too_many_arguments)] // one argument per collaborator, wired once at startup
    pub fn new(
        sessions: Arc<Sessions<L, S, C, I>>,
        login: LoginOrchestrator<L, S, C, I, G, W>,
        flows: F,
        oidc: O,
        credentials: K,
        saml: V,
        saml_credentials: P,
        license: LicenseHandle,
        public_base_url: &Url,
    ) -> Result<Self, SsoError> {
        Ok(Self {
            sessions,
            login,
            flows,
            oidc,
            credentials,
            saml: Arc::new(saml),
            saml_credentials,
            license,
            callback: endpoint(public_base_url, &["auth", "v1", "oidc", "callback"])?,
            saml_base: endpoint(public_base_url, &["auth", "v1", "saml"])?,
            default_return_to: DEFAULT_RETURN_TO.to_owned(),
            login_capture: None,
            subjects: None,
        })
    }

    /// Records every person who completes an interactive login at a tenant-pinned Microsoft
    /// provider as a verified subject, so a delegated token of theirs can be accepted (§8.23.7).
    pub fn with_verified_subjects(mut self, sink: Arc<dyn VerifiedSubjectSink>) -> Self {
        self.subjects = Some(sink);
        self
    }

    /// Hands the IdP tokens of every completed OIDC login to `sink`, after the session exists.
    pub fn with_login_capture(mut self, sink: Arc<dyn LoginCaptureSink>) -> Self {
        self.login_capture = Some(sink);
        self
    }

    /// Where a login that named no path of its own ends (`[identity] login_return_default`).
    pub fn with_default_return_to(mut self, path: &str) -> Result<Self, SsoError> {
        if !same_origin_path(path) {
            return Err(SsoError::InvalidReturnTo);
        }
        self.default_return_to = path.to_owned();
        Ok(self)
    }

    fn acs_url(&self, provider: IdentityProviderId) -> Result<Url, SsoError> {
        endpoint(&self.saml_base, &[provider.to_string().as_str(), "acs"])
    }

    /// The platform providers the sign-in page offers: enabled, active, OIDC or SAML, and
    /// licensed. An organization's provider is never listed; its members are sent to it by their
    /// organization's policy.
    pub fn login_providers(&self) -> Vec<LoginProvider> {
        let license = self.license.load();
        self.sessions
            .directory()
            .platform_login_providers()
            .into_iter()
            .filter(|p| {
                required_features(p.row.kind, p.row.scope())
                    .into_iter()
                    .all(|feature| matches!(entitled(&license, feature), Entitlement::Entitled))
            })
            .map(|p| LoginProvider {
                id: p.row.id,
                name: p.row.name.clone(),
                kind: p.row.kind,
            })
            .collect()
    }

    /// Starts a login at `provider`: the URL to send the browser to and its binding secret.
    pub async fn oidc_start(
        &self,
        provider: IdentityProviderId,
        return_to: Option<&str>,
        ctx: &RequestContext,
    ) -> Result<OidcStarted, SsoError> {
        self.check_address(ctx)?;
        if return_to.is_some_and(|path| !same_origin_path(path)) {
            return Err(SsoError::InvalidReturnTo);
        }
        let loaded = self.oidc_provider(provider)?;
        let ProviderConfig::Oidc(cfg) = &loaded.config else {
            return Err(SsoError::UnknownProvider);
        };
        let begun = self
            .oidc
            .begin(&loaded.row, cfg, &self.callback)
            .await
            .map_err(SsoError::Idp)?;
        let binding = random_token();
        let record = FlowRecord {
            provider: provider.to_string(),
            nonce: begun.nonce.expose().to_owned(),
            verifier: begun.pkce_verifier.expose().to_owned(),
            return_to: return_to.map(str::to_owned),
            binding_sha256: binding_hash(&binding),
        };
        let parked = serde_json::to_vec(&record).map_err(unavailable)?;
        self.flows
            .put(FlowKind::Oidc, &begun.state, &parked, FLOW_TTL)
            .await
            .map_err(unavailable)?;
        tracing::info!(event = "oidc_login_started", provider = %provider);
        Ok(OidcStarted {
            authorize_url: begun.authorize_url,
            binding,
        })
    }

    /// Completes the login the provider sent the browser back for: the session and the path to
    /// return to. The state works once, whoever races for it, and only for the browser that holds
    /// the binding secret of `oidc_start`.
    pub async fn oidc_callback(
        &self,
        state: &str,
        code: SecretValue,
        binding: &SecretValue,
        ctx: &RequestContext,
    ) -> Result<(IssuedSession, String), SsoError> {
        self.check_address(ctx)?;
        if !state_shaped(state) {
            return Err(SsoError::UnknownState);
        }
        let parked = self
            .flows
            .take(FlowKind::Oidc, state)
            .await
            .map_err(unavailable)?
            .ok_or(SsoError::UnknownState)?;
        let record: FlowRecord = serde_json::from_slice(&parked).map_err(unavailable)?;
        if SecretValue::new(binding_hash(binding)) != SecretValue::new(record.binding_sha256) {
            tracing::warn!(event = "oidc_binding_mismatch");
            return Err(SsoError::UnknownState);
        }
        let provider = record
            .provider
            .parse::<IdentityProviderId>()
            .map_err(unavailable)?;
        let loaded = self.oidc_provider(provider).map_err(|error| match error {
            SsoError::UnknownProvider => SsoError::UnknownState,
            other => other,
        })?;
        let ProviderConfig::Oidc(cfg) = &loaded.config else {
            return Err(SsoError::UnknownState);
        };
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
                cfg,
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
        let subject = microsoft_subject(cfg, &completed.assertion);
        let (user, session) = self
            .login
            .complete_with_user(completed.assertion, ctx)
            .await?;
        if let (Some(sink), Some((issuer, tenant_id, oid))) = (&self.subjects, subject) {
            sink.register(VerifiedSubjectLogin {
                user,
                issuer,
                tenant_id,
                oid,
            })
            .await;
        }
        if let Some(sink) = &self.login_capture {
            sink.capture(LoginCapture {
                user,
                provider,
                tokens: completed.tokens,
            })
            .await;
        }
        Ok((
            session,
            record
                .return_to
                .unwrap_or_else(|| self.default_return_to.clone()),
        ))
    }

    /// Starts a SAML login at `provider`: the URL to send the browser to. The request id parks the
    /// return path under `saml_req:{id}` and comes back as the `RelayState` of the response.
    pub async fn saml_start(
        &self,
        provider: IdentityProviderId,
        return_to: Option<&str>,
        ctx: &RequestContext,
    ) -> Result<SamlStarted, SsoError> {
        self.check_address(ctx)?;
        if return_to.is_some_and(|path| !same_origin_path(path)) {
            return Err(SsoError::InvalidReturnTo);
        }
        let binding = random_token();
        let (loaded, cfg) = self.saml_provider(provider)?;
        let keys = self.sp_keys(&loaded.row).await?;
        let acs = self.acs_url(provider)?;
        let now = self.sessions.now();
        let (status, request) = self
            .blocking(move |verifier| {
                (
                    verifier.check_idp_metadata(&cfg, now),
                    verifier.authn_request(&cfg, keys.as_ref(), &acs),
                )
            })
            .await?;
        match status {
            Ok(status) if status.expired || status.expires_within_30_days => {
                tracing::warn!(event = "saml_idp_certificate_ending", provider = %provider, expired = status.expired);
            }
            Ok(_) => {}
            Err(rejection) => return Err(refused(provider, rejection)),
        }
        let (id, url) = request.map_err(|rejection| refused(provider, rejection))?;
        let record = SamlFlowRecord {
            provider: provider.to_string(),
            return_to: return_to.map(str::to_owned),
            binding_sha256: binding_hash(&binding),
        };
        let parked = serde_json::to_vec(&record).map_err(unavailable)?;
        self.flows
            .put(FlowKind::SamlRequest, &id, &parked, FLOW_TTL)
            .await
            .map_err(unavailable)?;
        tracing::info!(event = "saml_login_started", provider = %provider);
        Ok(SamlStarted {
            redirect_url: url,
            binding,
        })
    }

    /// Completes the login a SAML response asks for: the session and the path to return to. The
    /// response must verify, must be the first use of its assertion, and answers a request this
    /// gateway started unless the provider allows unsolicited responses.
    pub async fn saml_acs(
        &self,
        provider: IdentityProviderId,
        saml_response: SecretValue,
        relay_state: Option<&str>,
        binding: Option<&SecretValue>,
        ctx: &RequestContext,
    ) -> Result<(IssuedSession, String), SsoError> {
        self.check_address(ctx)?;
        let (loaded, cfg) = self.saml_provider(provider)?;
        let flow = self.take_saml_flow(provider, relay_state, binding).await?;
        let keys = self.sp_keys(&loaded.row).await?;
        let expectations = SamlExpectations {
            provider,
            sp_entity_id: cfg.sp_entity_id.clone(),
            acs_url: self.acs_url(provider)?,
            in_response_to: flow.as_ref().map(|f| f.request_id.clone()),
            allow_idp_initiated: cfg.allow_idp_initiated,
            now: self.sessions.now(),
        };
        let verified = self
            .blocking(move |verifier| {
                verifier.verify(&cfg, keys.as_ref(), saml_response.expose(), &expectations)
            })
            .await?
            .map_err(|rejection| refused(provider, rejection))?;
        self.first_use(provider, &verified).await?;
        let session = self.login.complete(verified.assertion, ctx).await?;
        let return_to = flow
            .and_then(|f| f.return_to)
            .unwrap_or_else(|| self.default_return_to.clone());
        Ok((session, return_to))
    }

    /// The metadata an administrator hands to the identity provider.
    pub async fn saml_metadata(&self, provider: IdentityProviderId) -> Result<String, SsoError> {
        let (loaded, cfg) = self.saml_provider(provider)?;
        let keys = self.sp_keys(&loaded.row).await?;
        let acs = self.acs_url(provider)?;
        self.blocking(move |verifier| verifier.sp_metadata(&cfg, keys.as_ref(), &acs))
            .await?
            .map_err(|rejection| refused(provider, rejection))
    }

    /// The request a response answers, taken exactly once. A request started for another provider
    /// is refused as a mismatch, as is one whose browser does not hold the binding secret, and a `RelayState` that names no parked request is not an error:
    /// the response is then unsolicited.
    async fn take_saml_flow(
        &self,
        provider: IdentityProviderId,
        relay_state: Option<&str>,
        binding: Option<&SecretValue>,
    ) -> Result<Option<SamlFlow>, SsoError> {
        let Some(id) = relay_state.filter(|state| state_shaped(state)) else {
            return Ok(None);
        };
        let Some(parked) = self
            .flows
            .take(FlowKind::SamlRequest, id)
            .await
            .map_err(unavailable)?
        else {
            return Ok(None);
        };
        let record: SamlFlowRecord = serde_json::from_slice(&parked).map_err(unavailable)?;
        if record.provider != provider.to_string() {
            return Err(refused(provider, SamlRejection::InResponseTo));
        }
        let bound = binding.is_some_and(|b| {
            SecretValue::new(binding_hash(b)) == SecretValue::new(record.binding_sha256)
        });
        if !bound {
            return Err(refused(provider, SamlRejection::BindingMismatch));
        }
        Ok(Some(SamlFlow {
            request_id: id.to_owned(),
            return_to: record.return_to,
        }))
    }

    async fn first_use(
        &self,
        provider: IdentityProviderId,
        verified: &VerifiedSaml,
    ) -> Result<(), SsoError> {
        let until = verified
            .not_on_or_after
            .checked_add(SignedDuration::from_secs(SAML_CLOCK_SKEW_S))
            .map_err(unavailable)?;
        let key = format!("{provider}:{}", verified.assertion_id);
        match self.flows.first_use(&key, until).await {
            Ok(true) => Ok(()),
            Ok(false) => Err(refused(provider, SamlRejection::Replay)),
            Err(SessionStoreError::InvalidParams) => Err(refused(
                provider,
                SamlRejection::Clock("assertion_lifetime_exceeds_replay_window"),
            )),
            Err(_) => Err(refused(provider, SamlRejection::ReplayCacheUnavailable)),
        }
    }

    async fn sp_keys(&self, row: &ProviderRow) -> Result<Option<SpKeys>, SsoError> {
        self.saml_credentials
            .sp_keys(row)
            .await
            .map_err(SsoError::Idp)
    }

    /// Runs verifier work, which is CPU bound, off the async threads.
    async fn blocking<T, F2>(&self, work: F2) -> Result<T, SsoError>
    where
        T: Send + 'static,
        F2: FnOnce(&V) -> T + Send + 'static,
    {
        let verifier = Arc::clone(&self.saml);
        tokio::task::spawn_blocking(move || work(&verifier))
            .await
            .map_err(unavailable)
    }

    /// The enabled, active SAML provider `id` with its configuration. It needs `saml_sso`, and an
    /// organization's provider also `org_idp`, checked on every call so that losing the license
    /// stops its logins at once.
    fn saml_provider(
        &self,
        id: IdentityProviderId,
    ) -> Result<(Arc<LoadedProvider>, SamlConfig), SsoError> {
        let loaded = self
            .sessions
            .directory()
            .active_provider(id)
            .ok_or(SsoError::UnknownProvider)?;
        let ProviderConfig::Saml(cfg) = &loaded.config else {
            return Err(SsoError::UnknownProvider);
        };
        let license = self.license.load();
        let missing = required_features(ProviderKind::Saml, loaded.row.scope())
            .into_iter()
            .find(|feature| !matches!(entitled(&license, *feature), Entitlement::Entitled));
        if let Some(feature) = missing {
            return Err(SsoError::LicenseRequired(feature));
        }
        let cfg = cfg.clone();
        Ok((loaded, cfg))
    }

    fn check_address(&self, ctx: &RequestContext) -> Result<(), SsoError> {
        if self
            .sessions
            .directory()
            .auth_settings()
            .login_permitted(ctx.client_ip)
        {
            Ok(())
        } else {
            Err(SsoError::AddressNotAllowed)
        }
    }

    /// The enabled, active OIDC provider `id`; an organization's provider also needs `org_idp`,
    /// checked on every call so that losing the license stops its logins at once.
    fn oidc_provider(&self, id: IdentityProviderId) -> Result<Arc<LoadedProvider>, SsoError> {
        let loaded = self
            .sessions
            .directory()
            .active_provider(id)
            .filter(|p| matches!(p.config, ProviderConfig::Oidc(_)))
            .ok_or(SsoError::UnknownProvider)?;
        if loaded.row.owner_org.is_some()
            && !matches!(
                entitled(&self.license.load(), FeatureId::OrgIdp),
                Entitlement::Entitled
            )
        {
            return Err(SsoError::LicenseRequired(FeatureId::OrgIdp));
        }
        Ok(loaded)
    }
}

/// What the HTTP layer needs from the single sign-on flows.
pub trait SsoFlows: Send + Sync + 'static {
    fn login_providers(&self) -> Vec<LoginProvider>;

    fn oidc_start(
        &self,
        provider: IdentityProviderId,
        return_to: Option<&str>,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<OidcStarted, SsoError>> + Send;

    fn oidc_callback(
        &self,
        state: &str,
        code: SecretValue,
        binding: &SecretValue,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<(IssuedSession, String), SsoError>> + Send;

    fn saml_start(
        &self,
        provider: IdentityProviderId,
        return_to: Option<&str>,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<SamlStarted, SsoError>> + Send;

    fn saml_acs(
        &self,
        provider: IdentityProviderId,
        saml_response: SecretValue,
        relay_state: Option<&str>,
        binding: Option<&SecretValue>,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<(IssuedSession, String), SsoError>> + Send;

    fn saml_metadata(
        &self,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<String, SsoError>> + Send;
}

impl<L, S, C, I, G, W, F, O, K, V, P> SsoFlows for Sso<L, S, C, I, G, W, F, O, K, V, P>
where
    L: LoginRepo,
    S: SessionStore,
    C: Clock,
    I: IdentityRepo,
    G: IdGen,
    W: SsoWebhookClient,
    F: FlowStore + ReplayGuard,
    O: OidcClient,
    K: OidcCredentials,
    V: SamlVerifier + 'static,
    P: SamlCredentials,
    Sso<L, S, C, I, G, W, F, O, K, V, P>: Send + Sync + 'static,
{
    fn login_providers(&self) -> Vec<LoginProvider> {
        Sso::login_providers(self)
    }

    fn oidc_start(
        &self,
        provider: IdentityProviderId,
        return_to: Option<&str>,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<OidcStarted, SsoError>> + Send {
        Sso::oidc_start(self, provider, return_to, ctx)
    }

    fn oidc_callback(
        &self,
        state: &str,
        code: SecretValue,
        binding: &SecretValue,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<(IssuedSession, String), SsoError>> + Send {
        Sso::oidc_callback(self, state, code, binding, ctx)
    }

    fn saml_start(
        &self,
        provider: IdentityProviderId,
        return_to: Option<&str>,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<SamlStarted, SsoError>> + Send {
        Sso::saml_start(self, provider, return_to, ctx)
    }

    fn saml_acs(
        &self,
        provider: IdentityProviderId,
        saml_response: SecretValue,
        relay_state: Option<&str>,
        binding: Option<&SecretValue>,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<(IssuedSession, String), SsoError>> + Send {
        Sso::saml_acs(self, provider, saml_response, relay_state, binding, ctx)
    }

    fn saml_metadata(
        &self,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<String, SsoError>> + Send {
        Sso::saml_metadata(self, provider)
    }
}

/// The tenant issuer, the tenant and the object id of a person who signed in at a Microsoft
/// provider pinned to one tenant: only an assertion that carries that tenant and an `oid` counts.
fn microsoft_subject(
    cfg: &litellm_domain::identity::provider::OidcConfig,
    assertion: &litellm_domain::identity::login::VerifiedAssertion,
) -> Option<(String, String, String)> {
    let OidcTemplate::Microsoft { tenant_id, .. } = &cfg.template else {
        return None;
    };
    if assertion.tenant.as_deref() != Some(tenant_id.as_str()) {
        return None;
    }
    let oid = assertion.claims.get("oid")?.first()?.clone();
    (!oid.is_empty()).then(|| {
        (
            format!("https://login.microsoftonline.com/{tenant_id}/v2.0"),
            tenant_id.clone(),
            oid,
        )
    })
}
