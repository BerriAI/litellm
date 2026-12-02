//! UI plugins (design §8.23.21): the registry the platform administrator manages, the identity
//! claims a plugin's frame receives and a plugin verifies, and the proxy that carries the
//! administrator's requests to a plugin.
//!
//! A plugin is gateway-wide and its root is never the console's own origin. The proxy is for the
//! platform administrator only, and that check comes before any plugin is looked up. What the proxy
//! sends is the request without the caller's cookies and gateway credentials, plus the plugin's key
//! and the caller's identity; what it returns has the plugin's cookies and encodings removed and a
//! sandbox policy forced on.

use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use bytes::Bytes;
use litellm_domain::authz::{Action, AdminResource, Role, Subject};
use litellm_domain::credential::CredentialPayload;
use litellm_domain::ids::{CredentialId, EventId, UiPluginId};
use litellm_domain::platform::ui_plugin::{
    IdentityClaim, check_plugin_url, proxy_target, rewrite_response_headers, strip_request_headers,
    valid_name,
};
use litellm_domain::secret_ref::SecretField;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::credentials::CredentialRepo;
use litellm_ports::secrets::{Envelope, SecretError, SecretResolver, SubkeyPurpose, SubkeySource};
use litellm_ports::tenancy::Actor;
use litellm_ports::ui_plugins::{
    PluginKeyError, PluginKeys, PluginUpstream, UiPluginRepo, UiPluginStoreError, UpstreamCall,
    UpstreamFault,
};
pub use litellm_ports::ui_plugins::{UiPluginDraft, UiPluginRow};
use litellm_util::secret::SecretValue;
use sha2::{Digest, Sha256};
use url::Url;

use super::{acting_user, allowed};
use crate::admin::failure::{AdminFailure, FieldError};
use crate::admin::tenancy::audit_entry;
use crate::integrations::CredentialRows;
use crate::oauth::Sealer;
use crate::secrets::CredentialService;

const CLAIM_AAD: &[u8] = b"litellm-ui-plugin-claim-v1:";
const DISPLAY_NAME_MAX: usize = 128;
const MAX_TOKEN_CHARS: usize = 2048;

/// Whether the platform lets an outbound request reach `url` (the gateway-wide `UrlPolicy`).
pub type TargetCheck = Arc<dyn Fn(&Url) -> bool + Send + Sync>;

/// What `GET /api/plugins` shows of a plugin: never its key or its credential.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicPlugin {
    pub name: String,
    pub display_name: String,
    pub url: Url,
}

/// Why a runtime call (claim, verification, proxy) was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PluginError {
    /// No enabled plugin of that name.
    #[error("no such plugin")]
    NotFound,
    /// The caller may not use the proxy.
    #[error("not permitted")]
    Forbidden,
    /// The path or the answer is not one the proxy carries.
    #[error("the request is not valid")]
    BadRequest,
    /// The plugin's key did not match, or the plugin has none.
    #[error("the plugin is not authenticated")]
    Unauthorized,
    /// The token is not one this gateway sealed for this plugin, or it expired.
    #[error("the token is not valid")]
    InvalidToken,
    /// The plugin did not answer, or answered with more than the proxy carries.
    #[error("the plugin could not be reached")]
    BadGateway,
    /// A key, a store or the key ring failed.
    #[error("the plugin service is unavailable")]
    Unavailable,
}

/// A request of the plugin proxy, as the HTTP layer read it.
#[derive(Debug, Clone)]
pub struct ProxyRequest {
    pub plugin: String,
    /// The path after `/plugin-proxy/{plugin}/`, still percent-encoded.
    pub path: String,
    pub query: Option<String>,
    pub method: String,
    pub headers: Vec<(String, String)>,
    pub body: Bytes,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProxyReply {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Bytes,
}

/// Where the use cases look the deployment up: the console's origin, the platform's URL check and
/// the headers that carry keys in this deployment.
pub struct UiPluginSettings {
    pub console_origin: Option<Url>,
    pub target_check: TargetCheck,
    pub custom_key_headers: Vec<String>,
    /// How long an identity claim is good, in seconds.
    pub claim_lifetime_seconds: i64,
    /// The most a proxied request or answer body may carry.
    pub max_body_bytes: usize,
}

pub struct UiPlugins<R, K, U, S, C, G> {
    repo: R,
    keys: K,
    upstream: U,
    sealer: Sealer<S>,
    clock: C,
    ids: G,
    settings: UiPluginSettings,
}

fn field(path: &str, reason: &str) -> AdminFailure {
    AdminFailure::Validation {
        fields: vec![FieldError {
            path: path.to_owned(),
            reason: reason.to_owned(),
        }],
    }
}

fn store_failure(error: UiPluginStoreError) -> AdminFailure {
    match error {
        UiPluginStoreError::NotFound => AdminFailure::NotFound,
        UiPluginStoreError::Conflict => AdminFailure::VersionConflict,
        UiPluginStoreError::NameTaken => AdminFailure::Conflict,
        UiPluginStoreError::Invalid => field("credential_id", "a value the store refuses"),
        UiPluginStoreError::Db(detail) => {
            tracing::error!(%detail, "a ui plugin read or write failed");
            AdminFailure::Persistence
        }
    }
}

fn digest(value: &str) -> [u8; 32] {
    Sha256::digest(value.as_bytes()).into()
}

/// The role name a claim carries: the highest role the subject holds, empty when it holds none.
fn role_name(subject: &Subject) -> &'static str {
    const ORDER: [Role; 8] = [
        Role::PlatformAdmin,
        Role::PlatformViewer,
        Role::OrgAdmin,
        Role::BillingAdmin,
        Role::TeamAdmin,
        Role::ProjectAdmin,
        Role::Member,
        Role::Viewer,
    ];
    ORDER
        .into_iter()
        .find(|role| subject.grants.iter().any(|grant| grant.role == *role))
        .map_or("", |role| role.name())
}

fn claim_aad(plugin: &str) -> Vec<u8> {
    [CLAIM_AAD, plugin.as_bytes()].concat()
}

impl<R, K, U, S, C, G> UiPlugins<R, K, U, S, C, G>
where
    R: UiPluginRepo,
    K: PluginKeys,
    U: PluginUpstream,
    S: SubkeySource,
    C: Clock,
    G: IdGen,
{
    pub fn new(
        (repo, keys, upstream): (R, K, U),
        (subkeys, clock, ids): (S, C, G),
        settings: UiPluginSettings,
    ) -> Self {
        Self {
            repo,
            keys,
            upstream,
            sealer: Sealer::new(subkeys, SubkeyPurpose::UiPluginToken),
            clock,
            ids,
            settings,
        }
    }

    async fn check(&self, draft: &UiPluginDraft) -> Result<(), AdminFailure> {
        if !valid_name(&draft.name) {
            return Err(field(
                "name",
                "lowercase letters, digits, `-` and `_`, starting with a letter or digit, at most 64 bytes",
            ));
        }
        if draft
            .display_name
            .as_ref()
            .is_some_and(|name| name.is_empty() || name.len() > DISPLAY_NAME_MAX)
        {
            return Err(field("display_name", "1 to 128 bytes"));
        }
        if let Err(refusal) = check_plugin_url(&draft.url, self.settings.console_origin.as_ref()) {
            return Err(field("url", &refusal.to_string()));
        }
        if !(self.settings.target_check)(&draft.url) {
            return Err(field(
                "url",
                "the gateway may not call this address: an internal network needs the platform's explicit allowance",
            ));
        }
        if let Some(credential) = draft.credential {
            match self
                .repo
                .credential_owner(credential)
                .await
                .map_err(store_failure)?
            {
                Some(None) => {}
                _ => {
                    return Err(field(
                        "credential_id",
                        "the credential does not exist or is not gateway-wide",
                    ));
                }
            }
        }
        Ok(())
    }

    fn write_denied(actor: &Actor) -> AdminFailure {
        if allowed(actor, Action::Write(AdminResource::UiPlugins), None) {
            AdminFailure::NotFound
        } else {
            AdminFailure::Forbidden
        }
    }

    async fn load_for_write(
        &self,
        actor: &Actor,
        id: UiPluginId,
    ) -> Result<UiPluginRow, AdminFailure> {
        if !allowed(actor, Action::Write(AdminResource::UiPlugins), None) {
            return Err(AdminFailure::Forbidden);
        }
        match self.repo.get(id).await {
            Ok(row) => Ok(row),
            Err(UiPluginStoreError::NotFound) => Err(Self::write_denied(actor)),
            Err(other) => Err(store_failure(other)),
        }
    }

    /// The plugin `id`; a caller that may not read plugins gets `NotFound`, like a missing one.
    pub async fn get(&self, actor: &Actor, id: UiPluginId) -> Result<UiPluginRow, AdminFailure> {
        if !allowed(actor, Action::Read(AdminResource::UiPlugins), None) {
            return Err(AdminFailure::NotFound);
        }
        self.repo.get(id).await.map_err(store_failure)
    }

    pub async fn list(
        &self,
        actor: &Actor,
        after: Option<UiPluginId>,
        limit: u32,
    ) -> Result<Vec<UiPluginRow>, AdminFailure> {
        if !allowed(actor, Action::Read(AdminResource::UiPlugins), None) {
            return Err(AdminFailure::Forbidden);
        }
        self.repo.list(after, limit).await.map_err(store_failure)
    }

    pub async fn create(
        &self,
        actor: &Actor,
        draft: UiPluginDraft,
    ) -> Result<UiPluginRow, AdminFailure> {
        if !allowed(actor, Action::Write(AdminResource::UiPlugins), None) {
            return Err(AdminFailure::Forbidden);
        }
        self.check(&draft).await?;
        let id = UiPluginId::new(self.ids.ulid());
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .create(&audit, id, &draft)
            .await
            .map_err(store_failure)
    }

    pub async fn update(
        &self,
        actor: &Actor,
        id: UiPluginId,
        expected_version: u64,
        patch: UiPluginPatch,
    ) -> Result<UiPluginRow, AdminFailure> {
        let current = self.load_for_write(actor, id).await?;
        if current.version != expected_version {
            return Err(AdminFailure::VersionConflict);
        }
        let mut draft = current.draft;
        if let Some(name) = patch.name {
            draft.name = name;
        }
        if let Some(display_name) = patch.display_name {
            draft.display_name = display_name;
        }
        if let Some(url) = patch.url {
            draft.url = url;
        }
        if let Some(credential) = patch.credential {
            draft.credential = credential;
        }
        if let Some(enabled) = patch.enabled {
            draft.enabled = enabled;
        }
        self.check(&draft).await?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .update(&audit, id, expected_version, &draft)
            .await
            .map_err(store_failure)
    }

    pub async fn delete(
        &self,
        actor: &Actor,
        id: UiPluginId,
        expected_version: Option<u64>,
    ) -> Result<(), AdminFailure> {
        let current = self.load_for_write(actor, id).await?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .delete(&audit, id, expected_version.unwrap_or(current.version))
            .await
            .map_err(store_failure)
    }

    async fn enabled(&self, name: &str) -> Result<UiPluginRow, PluginError> {
        match self.repo.by_name(name).await {
            Ok(Some(row)) if row.draft.enabled => Ok(row),
            Ok(_) => Err(PluginError::NotFound),
            Err(error) => {
                tracing::error!(%error, "a ui plugin lookup failed");
                Err(PluginError::Unavailable)
            }
        }
    }

    /// The enabled plugins, for any signed-in caller.
    pub async fn public_list(&self) -> Result<Vec<PublicPlugin>, PluginError> {
        let mut out = Vec::new();
        let mut after = None;
        loop {
            let page = self.repo.list(after, 200).await.map_err(|error| {
                tracing::error!(%error, "the ui plugins could not be listed");
                PluginError::Unavailable
            })?;
            let Some(last) = page.last().map(|row| row.id) else {
                return Ok(out);
            };
            after = Some(last);
            out.extend(page.into_iter().filter(|row| row.draft.enabled).map(|row| {
                PublicPlugin {
                    display_name: row
                        .draft
                        .display_name
                        .clone()
                        .unwrap_or_else(|| row.draft.name.clone()),
                    name: row.draft.name,
                    url: row.draft.url,
                }
            }));
        }
    }

    /// The identity claim of the caller for one plugin: sealed under the plugin token subkey and
    /// bound to the plugin's name, good for the configured claim lifetime.
    pub async fn auth_token(&self, actor: &Actor, plugin: &str) -> Result<String, PluginError> {
        let row = self.enabled(plugin).await?;
        let claim = IdentityClaim {
            plugin: row.draft.name.clone(),
            user_id: acting_user(actor)
                .map(|user| user.to_string())
                .unwrap_or_default(),
            user_role: role_name(&actor.subject).to_owned(),
            exp: self.clock.now().as_second() + self.settings.claim_lifetime_seconds,
        };
        let plain = serde_json::to_vec(&claim).map_err(|_| PluginError::Unavailable)?;
        let sealed = self
            .sealer
            .seal(&claim_aad(&row.draft.name), &plain)
            .map_err(|_| PluginError::Unavailable)?;
        Ok(URL_SAFE_NO_PAD.encode(sealed))
    }

    /// The claim in `token`, for the plugin that presents its own key. A plugin without a key, a
    /// wrong key and an unknown plugin all answer `Unauthorized`; a token sealed for another plugin,
    /// altered or expired answers `InvalidToken`.
    pub async fn verify_token(
        &self,
        plugin: &str,
        presented_key: &SecretValue,
        token: &str,
    ) -> Result<IdentityClaim, PluginError> {
        let row = self.enabled(plugin).await.map_err(|error| match error {
            PluginError::NotFound => PluginError::Unauthorized,
            other => other,
        })?;
        let credential = row.draft.credential.ok_or(PluginError::Unauthorized)?;
        let key = self
            .keys
            .open(credential)
            .await
            .map_err(|_| PluginError::Unavailable)?;
        if digest(key.expose()) != digest(presented_key.expose()) {
            return Err(PluginError::Unauthorized);
        }
        if token.is_empty() || token.len() > MAX_TOKEN_CHARS {
            return Err(PluginError::InvalidToken);
        }
        let sealed = URL_SAFE_NO_PAD
            .decode(token)
            .map_err(|_| PluginError::InvalidToken)?;
        let opened = self
            .sealer
            .open(&claim_aad(&row.draft.name), &sealed)
            .map_err(|_| PluginError::Unavailable)?
            .ok_or(PluginError::InvalidToken)?;
        let claim: IdentityClaim =
            serde_json::from_slice(&opened).map_err(|_| PluginError::InvalidToken)?;
        if claim.holds_for(
            &row.draft.name,
            self.clock.now().as_second(),
            self.settings.claim_lifetime_seconds,
        ) {
            Ok(claim)
        } else {
            Err(PluginError::InvalidToken)
        }
    }

    /// Whether a proxied write carries the caller's own identity claim for this plugin, still
    /// good: the alternative to the CSRF header for a request the plugin's script sends with the
    /// session cookie. The claim names the user, so another user's claim and a claim for another
    /// plugin are both refused; the role check comes first, as in [`UiPlugins::proxy`].
    pub async fn authorize_write(
        &self,
        actor: &Actor,
        plugin: &str,
        token: &str,
    ) -> Result<(), PluginError> {
        if !allowed(actor, Action::Write(AdminResource::UiPlugins), None) {
            return Err(PluginError::Forbidden);
        }
        let user = acting_user(actor)
            .ok_or(PluginError::Forbidden)?
            .to_string();
        if token.is_empty() || token.len() > MAX_TOKEN_CHARS {
            return Err(PluginError::InvalidToken);
        }
        let sealed = URL_SAFE_NO_PAD
            .decode(token)
            .map_err(|_| PluginError::InvalidToken)?;
        let opened = self
            .sealer
            .open(&claim_aad(plugin), &sealed)
            .map_err(|_| PluginError::Unavailable)?
            .ok_or(PluginError::InvalidToken)?;
        let claim: IdentityClaim =
            serde_json::from_slice(&opened).map_err(|_| PluginError::InvalidToken)?;
        let good = claim.holds_for(
            plugin,
            self.clock.now().as_second(),
            self.settings.claim_lifetime_seconds,
        );
        if good && claim.user_id == user {
            Ok(())
        } else {
            Err(PluginError::InvalidToken)
        }
    }

    /// The most a proxied request or answer body may carry.
    pub fn max_body_bytes(&self) -> usize {
        self.settings.max_body_bytes
    }

    /// One request carried to the plugin. The platform administrator check comes first, before the
    /// plugin is looked up, so a viewer or an organization's administrator learns nothing about
    /// which plugins exist.
    pub async fn proxy(
        &self,
        actor: &Actor,
        request: ProxyRequest,
    ) -> Result<ProxyReply, PluginError> {
        if !allowed(actor, Action::Write(AdminResource::UiPlugins), None) {
            return Err(PluginError::Forbidden);
        }
        if request.body.len() > self.settings.max_body_bytes {
            return Err(PluginError::BadRequest);
        }
        let row = self.enabled(&request.plugin).await?;
        let url = proxy_target(&row.draft.url, &request.path, request.query.as_deref())
            .map_err(|_| PluginError::BadRequest)?;
        let mut headers =
            strip_request_headers(&request.headers, &self.settings.custom_key_headers);
        if let Some(user) = acting_user(actor) {
            headers.push(("x-litellm-user-id".to_owned(), user.to_string()));
        }
        let role = role_name(&actor.subject);
        if !role.is_empty() {
            headers.push(("x-litellm-user-role".to_owned(), role.to_owned()));
        }
        let bearer = match row.draft.credential {
            Some(credential) => Some(self.keys.open(credential).await.map_err(|error| {
                tracing::error!(%error, plugin = %row.draft.name, "the plugin key could not be opened");
                PluginError::Unavailable
            })?),
            None => None,
        };
        let call = UpstreamCall {
            method: request.method,
            url,
            headers,
            bearer,
            body: request.body,
        };
        match self.upstream.call(call).await {
            Ok(reply) => {
                let mut headers = reply.headers;
                rewrite_response_headers(&mut headers);
                Ok(ProxyReply {
                    status: reply.status,
                    headers,
                    body: reply.body,
                })
            }
            Err(fault) => {
                self.record_failure(actor, row.id, fault).await;
                Err(PluginError::BadGateway)
            }
        }
    }

    async fn record_failure(&self, actor: &Actor, id: UiPluginId, fault: UpstreamFault) {
        let reason = match fault {
            UpstreamFault::Refused => "refused",
            UpstreamFault::TooLarge => "too_large",
            UpstreamFault::Failed => "failed",
        };
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        if let Err(error) = self.repo.audit_failure(&audit, id, reason).await {
            tracing::error!(%error, plugin = %id, reason, "a plugin proxy failure was not audited");
        }
    }
}

/// The fields of a plugin a PATCH changes; `display_name` and `credential` can be cleared.
#[derive(Debug, Clone, Default)]
pub struct UiPluginPatch {
    pub name: Option<String>,
    pub display_name: Option<Option<String>>,
    pub url: Option<Url>,
    pub credential: Option<Option<CredentialId>>,
    pub enabled: Option<bool>,
}

/// What the HTTP layer needs from the plugin use cases.
pub trait UiPluginFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        after: Option<UiPluginId>,
        limit: u32,
    ) -> impl std::future::Future<Output = Result<Vec<UiPluginRow>, AdminFailure>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: UiPluginId,
    ) -> impl std::future::Future<Output = Result<UiPluginRow, AdminFailure>> + Send;

    fn create(
        &self,
        actor: &Actor,
        draft: UiPluginDraft,
    ) -> impl std::future::Future<Output = Result<UiPluginRow, AdminFailure>> + Send;

    fn update(
        &self,
        actor: &Actor,
        id: UiPluginId,
        expected_version: u64,
        patch: UiPluginPatch,
    ) -> impl std::future::Future<Output = Result<UiPluginRow, AdminFailure>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: UiPluginId,
        expected_version: Option<u64>,
    ) -> impl std::future::Future<Output = Result<(), AdminFailure>> + Send;

    fn public_list(
        &self,
    ) -> impl std::future::Future<Output = Result<Vec<PublicPlugin>, PluginError>> + Send;

    fn auth_token(
        &self,
        actor: &Actor,
        plugin: &str,
    ) -> impl std::future::Future<Output = Result<String, PluginError>> + Send;

    fn verify_token(
        &self,
        plugin: &str,
        presented_key: &SecretValue,
        token: &str,
    ) -> impl std::future::Future<Output = Result<IdentityClaim, PluginError>> + Send;

    fn authorize_write(
        &self,
        actor: &Actor,
        plugin: &str,
        token: &str,
    ) -> impl std::future::Future<Output = Result<(), PluginError>> + Send;

    fn max_body_bytes(&self) -> usize;

    fn proxy(
        &self,
        actor: &Actor,
        request: ProxyRequest,
    ) -> impl std::future::Future<Output = Result<ProxyReply, PluginError>> + Send;
}

impl<R, K, U, S, C, G> UiPluginFlows for UiPlugins<R, K, U, S, C, G>
where
    R: UiPluginRepo + 'static,
    K: PluginKeys + 'static,
    U: PluginUpstream + 'static,
    S: SubkeySource + 'static,
    C: Clock + 'static,
    G: IdGen + 'static,
{
    async fn list(
        &self,
        actor: &Actor,
        after: Option<UiPluginId>,
        limit: u32,
    ) -> Result<Vec<UiPluginRow>, AdminFailure> {
        UiPlugins::list(self, actor, after, limit).await
    }

    async fn get(&self, actor: &Actor, id: UiPluginId) -> Result<UiPluginRow, AdminFailure> {
        UiPlugins::get(self, actor, id).await
    }

    async fn create(
        &self,
        actor: &Actor,
        draft: UiPluginDraft,
    ) -> Result<UiPluginRow, AdminFailure> {
        UiPlugins::create(self, actor, draft).await
    }

    async fn update(
        &self,
        actor: &Actor,
        id: UiPluginId,
        expected_version: u64,
        patch: UiPluginPatch,
    ) -> Result<UiPluginRow, AdminFailure> {
        UiPlugins::update(self, actor, id, expected_version, patch).await
    }

    async fn delete(
        &self,
        actor: &Actor,
        id: UiPluginId,
        expected_version: Option<u64>,
    ) -> Result<(), AdminFailure> {
        UiPlugins::delete(self, actor, id, expected_version).await
    }

    async fn public_list(&self) -> Result<Vec<PublicPlugin>, PluginError> {
        UiPlugins::public_list(self).await
    }

    async fn auth_token(&self, actor: &Actor, plugin: &str) -> Result<String, PluginError> {
        UiPlugins::auth_token(self, actor, plugin).await
    }

    async fn verify_token(
        &self,
        plugin: &str,
        presented_key: &SecretValue,
        token: &str,
    ) -> Result<IdentityClaim, PluginError> {
        UiPlugins::verify_token(self, plugin, presented_key, token).await
    }

    async fn authorize_write(
        &self,
        actor: &Actor,
        plugin: &str,
        token: &str,
    ) -> Result<(), PluginError> {
        UiPlugins::authorize_write(self, actor, plugin, token).await
    }

    fn max_body_bytes(&self) -> usize {
        UiPlugins::max_body_bytes(self)
    }

    async fn proxy(&self, actor: &Actor, request: ProxyRequest) -> Result<ProxyReply, PluginError> {
        UiPlugins::proxy(self, actor, request).await
    }
}

/// The `plugin_key` of a plugin: an API-key credential of the gateway itself, opened through the
/// credential service. A credential of an organization or a user is never a plugin's key.
pub struct CredentialPluginKeys<
    R: CredentialRepo,
    E: Envelope,
    S: SecretResolver,
    C: CredentialRows,
> {
    service: Arc<CredentialService<R, E>>,
    resolver: S,
    rows: C,
}

impl<R: CredentialRepo, E: Envelope, S: SecretResolver, C: CredentialRows>
    CredentialPluginKeys<R, E, S, C>
{
    pub fn new(service: Arc<CredentialService<R, E>>, resolver: S, rows: C) -> Self {
        Self {
            service,
            resolver,
            rows,
        }
    }
}

impl<R: CredentialRepo, E: Envelope, S: SecretResolver, C: CredentialRows> PluginKeys
    for CredentialPluginKeys<R, E, S, C>
{
    async fn open(&self, credential: CredentialId) -> Result<SecretValue, PluginKeyError> {
        let row = self.rows.row(credential).ok_or(PluginKeyError::Unusable)?;
        if row.owner_org.is_some() || row.owner_user_id.is_some() {
            return Err(PluginKeyError::Unusable);
        }
        let payload = self.service.open(&row).await.map_err(|error| {
            tracing::error!(%credential, %error, "a plugin credential is unreadable");
            PluginKeyError::Unusable
        })?;
        let CredentialPayload::ApiKey(key) = payload else {
            return Err(PluginKeyError::Unusable);
        };
        match key.api_key {
            SecretField::Inline(value) => Ok(value),
            SecretField::Reference(reference) => {
                self.resolver
                    .resolve(&reference)
                    .await
                    .map_err(|error| match error {
                        SecretError::Transport(_) => PluginKeyError::Unavailable,
                        _ => PluginKeyError::Unusable,
                    })
            }
        }
    }
}
