//! Browser single sign-on with OpenID Connect (design §8.21.4, plan Task 20): the redirect to the
//! provider and the callback that ends in a session.
//!
//! `oidc_start` parks the one-time values of a flow (nonce, PKCE verifier, return path, and the
//! hash of a browser binding secret) under the `state` for ten minutes; `oidc_callback` takes them
//! back exactly once. The binding secret goes to the browser in a cookie of its own, so a callback
//! URL started by someone else cannot sign this browser in (login CSRF). After the protocol check
//! the login runs through [`LoginOrchestrator`], which always issues a session with a fresh id:
//! a session id the browser held before the login is never carried over.
//!
//! The errors a caller may show are deliberately coarse: whether an account, an invitation or a
//! domain exists is never told, only logged.

use std::sync::Arc;
use std::time::Duration;

use litellm_domain::identity::provider::ProviderConfig;
use litellm_domain::ids::IdentityProviderId;
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::{Entitlement, entitled};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::identity::{
    IdentityRepo, IdpError, LoginRepo, OidcClient, OidcCredentials, OidcExchange, SsoWebhookClient,
};
use litellm_ports::sessions::{FlowKind, FlowStore, SessionStore};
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

fn same_origin_path(raw: &str) -> bool {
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

pub struct Sso<L, S, C, I, G, W, F, O, K> {
    sessions: Arc<Sessions<L, S, C, I>>,
    login: LoginOrchestrator<L, S, C, I, G, W>,
    flows: F,
    oidc: O,
    credentials: K,
    license: LicenseHandle,
    callback: Url,
}

impl<L, S, C, I, G, W, F, O, K> Sso<L, S, C, I, G, W, F, O, K>
where
    L: LoginRepo,
    S: SessionStore,
    C: Clock,
    I: IdentityRepo,
    G: IdGen,
    W: SsoWebhookClient,
    F: FlowStore,
    O: OidcClient,
    K: OidcCredentials,
{
    /// `public_base_url` is the address the browser reaches the gateway under; the provider is
    /// told to return to `<base>/auth/v1/oidc/callback`.
    pub fn new(
        sessions: Arc<Sessions<L, S, C, I>>,
        login: LoginOrchestrator<L, S, C, I, G, W>,
        flows: F,
        oidc: O,
        credentials: K,
        license: LicenseHandle,
        public_base_url: &Url,
    ) -> Result<Self, SsoError> {
        let mut callback = public_base_url.clone();
        callback
            .path_segments_mut()
            .map_err(|()| unavailable("public base url cannot carry a path"))?
            .pop_if_empty()
            .extend(["auth", "v1", "oidc", "callback"]);
        Ok(Self {
            sessions,
            login,
            flows,
            oidc,
            credentials,
            license,
            callback,
        })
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
        let assertion = self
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
        let session = self.login.complete(assertion, ctx).await?;
        Ok((
            session,
            record
                .return_to
                .unwrap_or_else(|| DEFAULT_RETURN_TO.to_owned()),
        ))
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
