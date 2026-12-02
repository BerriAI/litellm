//! Contracts of UI plugins (design §8.23.21): the registry of plugins, the key a plugin
//! authenticates with and the egress of the plugin proxy.

use std::future::Future;

use bytes::Bytes;
use litellm_domain::ids::{CredentialId, UiPluginId};
use litellm_util::secret::SecretValue;
use url::Url;

use crate::tenancy::AuditEntry;

/// What a plugin is: its name (a path segment and the audience of its claims), what the console
/// shows, the root its frame and proxy go to, and the credential holding its `plugin_key`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UiPluginDraft {
    pub name: String,
    pub display_name: Option<String>,
    pub url: Url,
    pub credential: Option<CredentialId>,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UiPluginRow {
    pub id: UiPluginId,
    pub version: u64,
    pub draft: UiPluginDraft,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum UiPluginStoreError {
    #[error("no such plugin")]
    NotFound,
    #[error("the plugin changed since it was read")]
    Conflict,
    /// The database refused the values (a check or foreign key).
    #[error("the plugin is not valid")]
    Invalid,
    /// Another live plugin has the name.
    #[error("the name is taken")]
    NameTaken,
    #[error("plugin storage failed: {0}")]
    Db(String),
}

/// The registry of plugins. Every write records its audit row in the same transaction. Only
/// gateway-wide plugins exist: there is no owner column to read or write.
pub trait UiPluginRepo: Send + Sync {
    fn get(
        &self,
        id: UiPluginId,
    ) -> impl Future<Output = Result<UiPluginRow, UiPluginStoreError>> + Send;

    /// The live plugin of that name, if any.
    fn by_name(
        &self,
        name: &str,
    ) -> impl Future<Output = Result<Option<UiPluginRow>, UiPluginStoreError>> + Send;

    fn list(
        &self,
        after: Option<UiPluginId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<UiPluginRow>, UiPluginStoreError>> + Send;

    fn create(
        &self,
        audit: &AuditEntry,
        id: UiPluginId,
        draft: &UiPluginDraft,
    ) -> impl Future<Output = Result<UiPluginRow, UiPluginStoreError>> + Send;

    /// Replaces the plugin while it is at `expected_version`.
    fn update(
        &self,
        audit: &AuditEntry,
        id: UiPluginId,
        expected_version: u64,
        draft: &UiPluginDraft,
    ) -> impl Future<Output = Result<UiPluginRow, UiPluginStoreError>> + Send;

    /// Soft-deletes the plugin at `expected_version`, which frees its name.
    fn delete(
        &self,
        audit: &AuditEntry,
        id: UiPluginId,
        expected_version: u64,
    ) -> impl Future<Output = Result<(), UiPluginStoreError>> + Send;

    /// Records that a call of the plugin proxy did not reach the plugin or got no usable answer.
    /// `reason` is a fixed word, never a URL.
    fn audit_failure(
        &self,
        audit: &AuditEntry,
        id: UiPluginId,
        reason: &'static str,
    ) -> impl Future<Output = Result<(), UiPluginStoreError>> + Send;

    /// The owner of a credential: `None` when there is no such credential, `Some(None)` for a
    /// gateway-wide one.
    fn credential_owner(
        &self,
        id: CredentialId,
    ) -> impl Future<Output = Result<Option<Option<litellm_domain::ids::OrgId>>, UiPluginStoreError>>
    + Send;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PluginKeyError {
    /// The credential is missing, not gateway-wide or not an API key.
    #[error("the plugin's credential is not usable")]
    Unusable,
    #[error("the credential store is unavailable")]
    Unavailable,
}

/// The `plugin_key` a credential holds, opened for one use.
pub trait PluginKeys: Send + Sync {
    fn open(
        &self,
        credential: CredentialId,
    ) -> impl Future<Output = Result<SecretValue, PluginKeyError>> + Send;
}

/// One request of the plugin proxy. `bearer` is the plugin's key; the headers already passed the
/// strip list.
pub struct UpstreamCall {
    pub method: String,
    pub url: Url,
    pub headers: Vec<(String, String)>,
    pub bearer: Option<SecretValue>,
    pub body: Bytes,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpstreamReply {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Bytes,
}

/// Why no reply came. None of the variants names the URL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum UpstreamFault {
    #[error("the address is not one the gateway may call")]
    Refused,
    #[error("the answer is larger than the proxy carries")]
    TooLarge,
    #[error("the plugin did not answer")]
    Failed,
}

/// The egress of the plugin proxy: the URL policy applies to every resolution, a redirect is
/// returned and never followed, and a call with a key reaches only the plugin's own origin.
pub trait PluginUpstream: Send + Sync {
    fn call(
        &self,
        call: UpstreamCall,
    ) -> impl Future<Output = Result<UpstreamReply, UpstreamFault>> + Send;
}
