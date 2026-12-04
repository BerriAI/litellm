//! The Claude Code plugin marketplace (design §8.23.16): the administrator's registry of plugins
//! (metadata and a source reference; the gateway never fetches or hosts plugin files) and the
//! public `skill_hub` listing of §8.23.17.
//!
//! Authority is `claude_code_plugins:read` / `:write` on the plugin's owner: a global plugin
//! (no owner organization) is a platform administrator's, an organization's private plugin its
//! organization administrator's. A plugin the actor may not read is `NotFound`.

use std::future::Future;

use litellm_domain::admin::settings::{ClaudeCodeMarketplaceSettings, HubSettings};
use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::ids::{ClaudeCodePluginId, EventId, OrgId};
use litellm_domain::platform::marketplace::{
    ManifestIssue, allowed_by_layers, validate_manifest, validate_name,
};
use litellm_ports::clock::IdGen;
pub use litellm_ports::platform::{ClaudeCodePlugin, MarketplaceReader};
use litellm_ports::platform::{
    ClaudeCodePluginRepo, ClaudeCodePluginRepoError, ClaudeCodePluginSpec, MarketplaceRepo,
};
use litellm_ports::settings::SettingsRepo;
use litellm_ports::tenancy::Actor;
use serde_json::Value;

use crate::admin::tenancy::audit_entry;
use crate::platform::{admin_reach, allowed};

const FIELD_MAX_CHARS: usize = 20_000;
const MANIFEST_MAX_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PluginError {
    #[error("not found")]
    NotFound,
    #[error("not permitted")]
    Forbidden,
    #[error("the plugin is not valid: {0}")]
    Invalid(ManifestIssue),
    #[error("a text field is empty or too long")]
    InvalidField,
    #[error("a plugin of this owner already uses the name")]
    Duplicate,
    #[error("the plugin changed since it was read")]
    VersionConflict,
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<ClaudeCodePluginRepoError> for PluginError {
    fn from(error: ClaudeCodePluginRepoError) -> PluginError {
        match error {
            ClaudeCodePluginRepoError::NotFound => PluginError::NotFound,
            ClaudeCodePluginRepoError::DuplicateName => PluginError::Duplicate,
            ClaudeCodePluginRepoError::VersionConflict => PluginError::VersionConflict,
            ClaudeCodePluginRepoError::Db(detail) => {
                tracing::error!(event = "claude_code_plugin_store_failed", %detail);
                PluginError::Unavailable
            }
        }
    }
}

/// A plugin as an administrator submits it; the owner and the name are fixed at creation.
#[derive(Debug, Clone, PartialEq)]
pub struct PluginSubmission {
    pub plugin_version: Option<String>,
    pub description: Option<String>,
    pub manifest: Value,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewPlugin {
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub plugin: PluginSubmission,
}

pub trait PluginAdminFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<ClaudeCodePlugin>, PluginError>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: ClaudeCodePluginId,
    ) -> impl Future<Output = Result<ClaudeCodePlugin, PluginError>> + Send;

    fn create(
        &self,
        actor: &Actor,
        new: NewPlugin,
    ) -> impl Future<Output = Result<ClaudeCodePlugin, PluginError>> + Send;

    fn replace(
        &self,
        actor: &Actor,
        id: ClaudeCodePluginId,
        version: u64,
        plugin: PluginSubmission,
    ) -> impl Future<Output = Result<ClaudeCodePlugin, PluginError>> + Send;

    fn set_enabled(
        &self,
        actor: &Actor,
        id: ClaudeCodePluginId,
        version: u64,
        enabled: bool,
    ) -> impl Future<Output = Result<ClaudeCodePlugin, PluginError>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: ClaudeCodePluginId,
    ) -> impl Future<Output = Result<(), PluginError>> + Send;
}

pub struct PluginAdmin<R, G> {
    repo: R,
    ids: G,
}

impl<R, G> PluginAdmin<R, G> {
    pub fn new(repo: R, ids: G) -> PluginAdmin<R, G> {
        PluginAdmin { repo, ids }
    }
}

fn text_ok(text: &Option<String>) -> bool {
    text.as_ref()
        .is_none_or(|text| !text.trim().is_empty() && text.chars().count() <= FIELD_MAX_CHARS)
}

fn checked(plugin: PluginSubmission) -> Result<ClaudeCodePluginSpec, PluginError> {
    if !text_ok(&plugin.plugin_version) || !text_ok(&plugin.description) {
        return Err(PluginError::InvalidField);
    }
    let size = serde_json::to_vec(&plugin.manifest).map_or(usize::MAX, |bytes| bytes.len());
    if size > MANIFEST_MAX_BYTES {
        return Err(PluginError::InvalidField);
    }
    validate_manifest(&plugin.manifest).map_err(PluginError::Invalid)?;
    Ok(ClaudeCodePluginSpec {
        plugin_version: plugin.plugin_version,
        description: plugin.description,
        manifest: plugin.manifest,
        enabled: plugin.enabled,
    })
}

impl<R, G> PluginAdmin<R, G>
where
    R: ClaudeCodePluginRepo,
    G: IdGen,
{
    /// The plugin when the actor may read it; otherwise it does not exist for the actor.
    async fn readable(
        &self,
        actor: &Actor,
        id: ClaudeCodePluginId,
    ) -> Result<ClaudeCodePlugin, PluginError> {
        let plugin = self.repo.get(id).await?.ok_or(PluginError::NotFound)?;
        if allowed(
            actor,
            Action::Read(AdminResource::ClaudeCodePlugins),
            plugin.owner_org,
        ) {
            Ok(plugin)
        } else {
            Err(PluginError::NotFound)
        }
    }

    async fn writable(
        &self,
        actor: &Actor,
        id: ClaudeCodePluginId,
    ) -> Result<ClaudeCodePlugin, PluginError> {
        let plugin = self.readable(actor, id).await?;
        if allowed(
            actor,
            Action::Write(AdminResource::ClaudeCodePlugins),
            plugin.owner_org,
        ) {
            Ok(plugin)
        } else {
            Err(PluginError::Forbidden)
        }
    }
}

impl<R, G> PluginAdminFlows for PluginAdmin<R, G>
where
    R: ClaudeCodePluginRepo + 'static,
    G: IdGen + 'static,
{
    async fn list(&self, actor: &Actor) -> Result<Vec<ClaudeCodePlugin>, PluginError> {
        let reach =
            admin_reach(actor, AdminResource::ClaudeCodePlugins).ok_or(PluginError::Forbidden)?;
        Ok(self.repo.list_in(&reach).await?)
    }

    async fn get(
        &self,
        actor: &Actor,
        id: ClaudeCodePluginId,
    ) -> Result<ClaudeCodePlugin, PluginError> {
        self.readable(actor, id).await
    }

    async fn create(&self, actor: &Actor, new: NewPlugin) -> Result<ClaudeCodePlugin, PluginError> {
        if !allowed(
            actor,
            Action::Write(AdminResource::ClaudeCodePlugins),
            new.owner_org,
        ) {
            return Err(PluginError::Forbidden);
        }
        validate_name(&new.name).map_err(PluginError::Invalid)?;
        let spec = checked(new.plugin)?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        let id = ClaudeCodePluginId::new(self.ids.ulid());
        Ok(self
            .repo
            .create(&audit, id, new.owner_org, &new.name, &spec)
            .await?)
    }

    async fn replace(
        &self,
        actor: &Actor,
        id: ClaudeCodePluginId,
        version: u64,
        plugin: PluginSubmission,
    ) -> Result<ClaudeCodePlugin, PluginError> {
        self.writable(actor, id).await?;
        let spec = checked(plugin)?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.replace(&audit, id, version, &spec).await?)
    }

    async fn set_enabled(
        &self,
        actor: &Actor,
        id: ClaudeCodePluginId,
        version: u64,
        enabled: bool,
    ) -> Result<ClaudeCodePlugin, PluginError> {
        self.writable(actor, id).await?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.set_enabled(&audit, id, version, enabled).await?)
    }

    async fn delete(&self, actor: &Actor, id: ClaudeCodePluginId) -> Result<(), PluginError> {
        self.writable(actor, id).await?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.delete(&audit, id).await?)
    }
}

/// Why the public skill hub answers nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SkillHubError {
    #[error("the public skill hub is switched off")]
    Disabled,
    #[error("the service is unavailable")]
    Unavailable,
}

/// Whether the gateway publishes its hub. It is off unless the hub settings switch it on (the same
/// switch as the public model catalog); a setting that cannot be read is `Unavailable`.
pub trait SkillHubSwitch: Send + Sync + 'static {
    fn enabled(&self) -> impl Future<Output = Result<bool, SkillHubError>> + Send;

    /// Whether the platform requires a key for the marketplace; the public hub then lists nothing.
    fn marketplace_requires_auth(&self)
    -> impl Future<Output = Result<bool, SkillHubError>> + Send;
}

/// What the public route needs: the enabled global plugins, nothing else.
pub trait PublicSkillHubFlows: Send + Sync + 'static {
    fn plugins(&self) -> impl Future<Output = Result<Vec<ClaudeCodePlugin>, SkillHubError>> + Send;
}

pub struct SkillHub<R, W> {
    repo: R,
    switch: W,
}

impl<R, W> SkillHub<R, W> {
    pub fn new(repo: R, switch: W) -> SkillHub<R, W> {
        SkillHub { repo, switch }
    }
}

impl<R, W> PublicSkillHubFlows for SkillHub<R, W>
where
    R: ClaudeCodePluginRepo + 'static,
    W: SkillHubSwitch,
{
    async fn plugins(&self) -> Result<Vec<ClaudeCodePlugin>, SkillHubError> {
        if !self.switch.enabled().await? {
            return Err(SkillHubError::Disabled);
        }
        if self.switch.marketplace_requires_auth().await? {
            return Ok(Vec::new());
        }
        self.repo.enabled_global().await.map_err(|error| {
            tracing::error!(event = "skill_hub_read_failed", %error);
            SkillHubError::Unavailable
        })
    }
}

/// How the reader sent its key: in a header, or in the `?key=` query of a URL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeySource {
    Header,
    Query,
}

/// Why `marketplace.json` answers nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum MarketplaceError {
    /// The platform or the reader's organization requires a key in a header and the request has
    /// none (anonymous, or the key came in the URL).
    #[error("a key in a header is required")]
    AuthRequired,
    /// A setting or a list could not be read; no plugin is served.
    #[error("the marketplace is unavailable")]
    Unavailable,
}

pub trait MarketplaceFlows: Send + Sync + 'static {
    /// The plugins an anonymous reader sees: the enabled global ones, unless the platform
    /// requires a key.
    fn anonymous(
        &self,
    ) -> impl Future<Output = Result<Vec<ClaudeCodePlugin>, MarketplaceError>> + Send;

    /// The plugins the authenticated reader sees: the candidates of its organization restricted by
    /// the allowed lists of its key, project and team. A list that cannot be found means none.
    fn keyed(
        &self,
        reader: MarketplaceReader,
        source: KeySource,
    ) -> impl Future<Output = Result<Vec<ClaudeCodePlugin>, MarketplaceError>> + Send;
}

pub struct Marketplace<R, S> {
    repo: R,
    settings: S,
}

impl<R, S> Marketplace<R, S> {
    pub fn new(repo: R, settings: S) -> Marketplace<R, S> {
        Marketplace { repo, settings }
    }
}

impl<R, S> Marketplace<R, S>
where
    S: SettingsRepo,
{
    async fn auth_required(
        &self,
        org: Option<OrgId>,
    ) -> Result<ClaudeCodeMarketplaceSettings, MarketplaceError> {
        let row = self
            .settings
            .get("claude-code-marketplace", org, None)
            .await
            .map_err(|error| {
                tracing::error!(event = "marketplace_setting_unreadable", ?error);
                MarketplaceError::Unavailable
            })?;
        row.map_or(Ok(ClaudeCodeMarketplaceSettings::default()), |row| {
            serde_json::from_value(row.value).map_err(|error| {
                tracing::error!(event = "marketplace_setting_invalid", %error);
                MarketplaceError::Unavailable
            })
        })
    }
}

impl<R, S> MarketplaceFlows for Marketplace<R, S>
where
    R: ClaudeCodePluginRepo + MarketplaceRepo + 'static,
    S: SettingsRepo + 'static,
{
    async fn anonymous(&self) -> Result<Vec<ClaudeCodePlugin>, MarketplaceError> {
        if self.auth_required(None).await?.auth_required {
            return Err(MarketplaceError::AuthRequired);
        }
        self.repo.enabled_global().await.map_err(|error| {
            tracing::error!(event = "marketplace_read_failed", %error);
            MarketplaceError::Unavailable
        })
    }

    async fn keyed(
        &self,
        reader: MarketplaceReader,
        source: KeySource,
    ) -> Result<Vec<ClaudeCodePlugin>, MarketplaceError> {
        let platform = self.auth_required(None).await?;
        let org = self.auth_required(Some(reader.org)).await?;
        let effective = ClaudeCodeMarketplaceSettings::effective(platform, Some(org));
        if effective.auth_required && source == KeySource::Query {
            return Err(MarketplaceError::AuthRequired);
        }
        let unavailable = |error: ClaudeCodePluginRepoError| {
            tracing::error!(event = "marketplace_read_failed", %error);
            MarketplaceError::Unavailable
        };
        let Some(lists) = self
            .repo
            .allowed_lists(&reader)
            .await
            .map_err(unavailable)?
        else {
            tracing::warn!(event = "marketplace_reader_unknown");
            return Ok(Vec::new());
        };
        let candidates = self.repo.candidates(&reader).await.map_err(unavailable)?;
        let layers = [
            lists.key.as_slice(),
            lists.project.as_slice(),
            lists.team.as_slice(),
        ];
        Ok(candidates
            .into_iter()
            .filter(|plugin| allowed_by_layers(&plugin.name, &layers))
            .collect())
    }
}

/// The hub switch over the settings of the public model catalog: the same `hub` namespace and the
/// same `public_catalog` flag, so one setting publishes both. A row that was never written, or
/// one that says off, keeps the hub off; one that cannot be read is `Unavailable`.
pub struct HubSettingsSwitch<S> {
    settings: S,
}

impl<S> HubSettingsSwitch<S> {
    pub fn new(settings: S) -> HubSettingsSwitch<S> {
        HubSettingsSwitch { settings }
    }
}

impl<S: SettingsRepo + 'static> SkillHubSwitch for HubSettingsSwitch<S> {
    async fn enabled(&self) -> Result<bool, SkillHubError> {
        let row = self
            .settings
            .get("hub", None, None)
            .await
            .map_err(|error| {
                tracing::error!(event = "hub_setting_unreadable", ?error);
                SkillHubError::Unavailable
            })?;
        let Some(row) = row else { return Ok(false) };
        serde_json::from_value::<HubSettings>(row.value)
            .map(|hub| hub.public_catalog)
            .map_err(|error| {
                tracing::error!(event = "hub_setting_invalid", %error);
                SkillHubError::Unavailable
            })
    }

    async fn marketplace_requires_auth(&self) -> Result<bool, SkillHubError> {
        self.read_marketplace().await
    }
}

impl<S: SettingsRepo + 'static> HubSettingsSwitch<S> {
    async fn read_marketplace(&self) -> Result<bool, SkillHubError> {
        let row = self
            .settings
            .get("claude-code-marketplace", None, None)
            .await
            .map_err(|error| {
                tracing::error!(event = "marketplace_setting_unreadable", ?error);
                SkillHubError::Unavailable
            })?;
        let Some(row) = row else { return Ok(false) };
        serde_json::from_value::<ClaudeCodeMarketplaceSettings>(row.value)
            .map(|setting| setting.auth_required)
            .map_err(|error| {
                tracing::error!(event = "marketplace_setting_invalid", %error);
                SkillHubError::Unavailable
            })
    }
}
