//! Settings of semantic tool discovery (design §8.10.11): the platform document and the override
//! of each organization. Only a platform administrator writes the platform document; an
//! organization's override is also its own organization administrator's (§8.10.23, ruling 137).
//! An override can only narrow the platform setting, and what an organization runs under is its
//! override clamped by the platform setting as it stands now.

use std::future::Future;

use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::ids::{EventId, OrgId};
use litellm_domain::mcp::exposure::{
    ClientAllowlist, ClientAllowlistOverride, PublicCatalogSettings, ToolSearchOverride,
    ToolSearchSettings,
};
use litellm_domain::mcp::semantic::{
    SemanticFilterOverride, SemanticFilterSettings, SettingsInvalid,
};
use litellm_ports::clock::IdGen;
use litellm_ports::mcp::{McpSettingsRepo, McpSettingsRepoError, StoredMcpSettings};
use litellm_ports::tenancy::Actor;
use serde_json::Value;

use crate::admin::tenancy::audit_entry;
use crate::platform::allowed;

const SEMANTIC_FILTER: &str = "semantic_filter";

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SettingsError {
    #[error("not permitted")]
    Forbidden,
    #[error("not found")]
    NotFound,
    #[error(transparent)]
    Invalid(SettingsInvalid),
    #[error("the settings changed since they were read")]
    VersionConflict,
    #[error("the stored settings are unreadable")]
    Unreadable,
    #[error("the settings are not valid: {0}")]
    Rejected(String),
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<McpSettingsRepoError> for SettingsError {
    fn from(error: McpSettingsRepoError) -> SettingsError {
        match error {
            McpSettingsRepoError::VersionConflict => SettingsError::VersionConflict,
            McpSettingsRepoError::UnknownOrg => SettingsError::NotFound,
            McpSettingsRepoError::Db(detail) => {
                tracing::error!(event = "mcp_settings_store_failed", %detail);
                SettingsError::Unavailable
            }
        }
    }
}

/// The platform settings with the version to send back as `If-Match` (`None` before the first
/// write, when the defaults apply).
#[derive(Debug, Clone, PartialEq)]
pub struct PlatformSemanticSettings {
    pub settings: SemanticFilterSettings,
    pub version: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OrgSemanticSettings {
    pub over: Option<SemanticFilterOverride>,
    pub version: Option<u64>,
    pub effective: SemanticFilterSettings,
}

pub trait SettingsFlows: Send + Sync + 'static {
    fn platform(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<PlatformSemanticSettings, SettingsError>> + Send;

    fn put_platform(
        &self,
        actor: &Actor,
        settings: SemanticFilterSettings,
        expected: Option<u64>,
    ) -> impl Future<Output = Result<PlatformSemanticSettings, SettingsError>> + Send;

    fn org(
        &self,
        actor: &Actor,
        org: OrgId,
    ) -> impl Future<Output = Result<OrgSemanticSettings, SettingsError>> + Send;

    fn put_org(
        &self,
        actor: &Actor,
        org: OrgId,
        over: SemanticFilterOverride,
        expected: Option<u64>,
    ) -> impl Future<Output = Result<OrgSemanticSettings, SettingsError>> + Send;
}

pub struct SettingsService<R, G> {
    repo: R,
    ids: G,
    bootstrap_clients: ClientAllowlist,
}

impl<R: McpSettingsRepo, G: IdGen> SettingsService<R, G> {
    pub fn new(repo: R, ids: G) -> SettingsService<R, G> {
        SettingsService {
            repo,
            ids,
            bootstrap_clients: ClientAllowlist::default(),
        }
    }

    /// The client allowlist of `mcp.allowed_clients`: what the platform list is until a platform
    /// document sets one.
    pub fn with_bootstrap_allowlist(mut self, list: ClientAllowlist) -> SettingsService<R, G> {
        self.bootstrap_clients = list;
        self
    }

    /// What an organization's requests run under. Unreadable stored settings fail closed: the
    /// filter does not run, rather than running on a guess.
    pub async fn effective(&self, org: OrgId) -> Result<SemanticFilterSettings, SettingsError> {
        let platform = self.read_platform().await?;
        if !platform.settings.enabled {
            return Ok(platform.settings);
        }
        match self.read_override(org).await? {
            Some((over, _)) => Ok(platform.settings.clamped_by(&over)),
            None => Ok(platform.settings),
        }
    }

    async fn read_platform(&self) -> Result<PlatformSemanticSettings, SettingsError> {
        match self.repo.get(None).await? {
            None => Ok(PlatformSemanticSettings {
                settings: SemanticFilterSettings::default(),
                version: None,
            }),
            Some(stored) => {
                let settings: SemanticFilterSettings = section(&stored)?;
                settings.validate().map_err(|_| SettingsError::Unreadable)?;
                Ok(PlatformSemanticSettings {
                    settings,
                    version: Some(stored.version),
                })
            }
        }
    }

    async fn read_override(
        &self,
        org: OrgId,
    ) -> Result<Option<(SemanticFilterOverride, u64)>, SettingsError> {
        let Some(stored) = self.repo.get(Some(org)).await? else {
            return Ok(None);
        };
        let over: SemanticFilterOverride = section(&stored)?;
        Ok(Some((over, stored.version)))
    }

    fn view_of(
        platform: &SemanticFilterSettings,
        over: Option<(SemanticFilterOverride, u64)>,
    ) -> OrgSemanticSettings {
        match over {
            Some((over, version)) => OrgSemanticSettings {
                effective: platform.clamped_by(&over),
                over: Some(over),
                version: Some(version),
            },
            None => OrgSemanticSettings {
                over: None,
                version: None,
                effective: platform.clone(),
            },
        }
    }
}

/// The semantic filter part of a stored document; the document of another section alone leaves it
/// at its default.
fn section<T: serde::de::DeserializeOwned + Default>(
    stored: &StoredMcpSettings,
) -> Result<T, SettingsError> {
    match stored.value.get(SEMANTIC_FILTER) {
        None => Ok(T::default()),
        Some(part) => serde_json::from_value(part.clone()).map_err(|_| SettingsError::Unreadable),
    }
}

fn document<T: serde::Serialize>(
    current: Option<&StoredMcpSettings>,
    key: &str,
    value: &T,
) -> Result<Value, SettingsError> {
    let part = serde_json::to_value(value).map_err(|_| SettingsError::Unavailable)?;
    merged(current, key, part)
}

/// The stored document with one section replaced: the other sections stay as they are.
fn merged(
    current: Option<&StoredMcpSettings>,
    key: &str,
    part: Value,
) -> Result<Value, SettingsError> {
    let mut doc = match current {
        Some(stored) => stored
            .value
            .as_object()
            .cloned()
            .ok_or(SettingsError::Unreadable)?,
        None => serde_json::Map::new(),
    };
    doc.insert(key.to_owned(), part);
    Ok(Value::Object(doc))
}

/// `org = None` is the platform document, `Some` that organization's override.
fn permit(actor: &Actor, action: Action, org: Option<OrgId>) -> Result<(), SettingsError> {
    if allowed(actor, action, org) {
        Ok(())
    } else {
        Err(SettingsError::Forbidden)
    }
}

impl<R: McpSettingsRepo + 'static, G: IdGen + 'static> SettingsFlows for SettingsService<R, G> {
    async fn platform(&self, actor: &Actor) -> Result<PlatformSemanticSettings, SettingsError> {
        permit(actor, Action::Read(AdminResource::McpSettings), None)?;
        self.read_platform().await
    }

    async fn put_platform(
        &self,
        actor: &Actor,
        settings: SemanticFilterSettings,
        expected: Option<u64>,
    ) -> Result<PlatformSemanticSettings, SettingsError> {
        permit(actor, Action::Write(AdminResource::McpSettings), None)?;
        settings.validate().map_err(SettingsError::Invalid)?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        let current = self.repo.get(None).await?;
        let doc = document(current.as_ref(), SEMANTIC_FILTER, &settings)?;
        let stored = self.repo.put(&audit, None, &doc, expected).await?;
        Ok(PlatformSemanticSettings {
            settings,
            version: Some(stored.version),
        })
    }

    async fn org(&self, actor: &Actor, org: OrgId) -> Result<OrgSemanticSettings, SettingsError> {
        permit(actor, Action::Read(AdminResource::McpSettings), Some(org))?;
        let platform = self.read_platform().await?;
        Ok(Self::view_of(
            &platform.settings,
            self.read_override(org).await?,
        ))
    }

    async fn put_org(
        &self,
        actor: &Actor,
        org: OrgId,
        over: SemanticFilterOverride,
        expected: Option<u64>,
    ) -> Result<OrgSemanticSettings, SettingsError> {
        permit(actor, Action::Write(AdminResource::McpSettings), Some(org))?;
        let platform = self.read_platform().await?;
        platform
            .settings
            .narrowed_by(&over)
            .map_err(SettingsError::Invalid)?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        let current = self.repo.get(Some(org)).await?;
        let doc = document(current.as_ref(), SEMANTIC_FILTER, &over)?;
        let stored = self.repo.put(&audit, Some(org), &doc, expected).await?;
        Ok(Self::view_of(
            &platform.settings,
            Some((over, stored.version)),
        ))
    }
}

/// The sections of an MCP settings document besides the semantic filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Section {
    ToolSearch,
    ClientAllowlist,
    PublicCatalog,
}

impl Section {
    pub fn key(self) -> &'static str {
        match self {
            Section::ToolSearch => "tool_search",
            Section::ClientAllowlist => "client_allowlist",
            Section::PublicCatalog => "public_catalog",
        }
    }
}

/// One section of the platform document or of an organization's: what is stored (`value`; the
/// override, or `null` when an organization has none), what the scope runs under (`effective`)
/// and the version of the whole document to send back as `If-Match`.
#[derive(Debug, Clone, PartialEq)]
pub struct SectionView {
    pub value: Value,
    pub effective: Value,
    pub version: Option<u64>,
}

pub trait SectionFlows: Send + Sync + 'static {
    /// `org = None` reads the platform document.
    fn read(
        &self,
        actor: &Actor,
        section: Section,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<SectionView, SettingsError>> + Send;

    fn write(
        &self,
        actor: &Actor,
        section: Section,
        org: Option<OrgId>,
        value: Value,
        expected: Option<u64>,
    ) -> impl Future<Output = Result<SectionView, SettingsError>> + Send;
}

fn json_of<T: serde::Serialize>(value: &T) -> Result<Value, SettingsError> {
    serde_json::to_value(value).map_err(|_| SettingsError::Unavailable)
}

fn typed<T: serde::de::DeserializeOwned>(value: &Value) -> Result<T, SettingsError> {
    serde_json::from_value(value.clone()).map_err(|_| SettingsError::Unreadable)
}

/// A request body that is not a valid section is the caller's mistake, a stored one that is not
/// is the store's.
fn submitted<T: serde::de::DeserializeOwned>(value: &Value) -> Result<T, SettingsError> {
    serde_json::from_value(value.clone())
        .map_err(|error| SettingsError::Rejected(error.to_string()))
}

impl<R: McpSettingsRepo, G: IdGen> SettingsService<R, G> {
    /// The platform value of `section`: stored, else its default.
    fn platform_value(
        &self,
        section: Section,
        doc: Option<&StoredMcpSettings>,
    ) -> Result<Value, SettingsError> {
        if let Some(part) = doc.and_then(|stored| stored.value.get(section.key())) {
            return Ok(part.clone());
        }
        match section {
            Section::ToolSearch => json_of(&ToolSearchSettings::default()),
            Section::PublicCatalog => json_of(&PublicCatalogSettings::default()),
            Section::ClientAllowlist => json_of(&ClientAllowlist {
                enabled: !self.bootstrap_clients.allowed.is_empty(),
                allowed: self.bootstrap_clients.allowed.clone(),
            }),
        }
    }

    /// What an organization's requests run under for a section that has an override.
    fn clamp(
        section: Section,
        platform: &Value,
        over: Option<&Value>,
    ) -> Result<Value, SettingsError> {
        match section {
            Section::ToolSearch => {
                let base: ToolSearchSettings = typed(platform)?;
                match over {
                    Some(over) => json_of(&base.clamped_by(&typed::<ToolSearchOverride>(over)?)),
                    None => json_of(&base),
                }
            }
            Section::ClientAllowlist => {
                let base: ClientAllowlist = typed(platform)?;
                match over {
                    Some(over) => {
                        json_of(&base.clamped_by(&typed::<ClientAllowlistOverride>(over)?))
                    }
                    None => json_of(&base),
                }
            }
            Section::PublicCatalog => Ok(platform.clone()),
        }
    }

    /// The tool search presentation an organization runs under. Unreadable stored settings fail
    /// closed: the tools are not hidden behind a search that cannot be trusted.
    pub async fn effective_tool_search(
        &self,
        org: OrgId,
    ) -> Result<ToolSearchSettings, SettingsError> {
        let platform_doc = self.repo.get(None).await?;
        let platform = self.platform_value(Section::ToolSearch, platform_doc.as_ref())?;
        let over = self.repo.get(Some(org)).await?;
        let over = over
            .as_ref()
            .and_then(|stored| stored.value.get(Section::ToolSearch.key()));
        typed(&Self::clamp(Section::ToolSearch, &platform, over)?)
    }

    /// The client allowlist an organization's connections are checked against. Unreadable stored
    /// settings are an error, never an open list.
    pub async fn effective_client_allowlist(
        &self,
        org: OrgId,
    ) -> Result<ClientAllowlist, SettingsError> {
        let platform_doc = self.repo.get(None).await?;
        let platform = self.platform_value(Section::ClientAllowlist, platform_doc.as_ref())?;
        let over = self.repo.get(Some(org)).await?;
        let over = over
            .as_ref()
            .and_then(|stored| stored.value.get(Section::ClientAllowlist.key()));
        typed(&Self::clamp(Section::ClientAllowlist, &platform, over)?)
    }

    /// Whether the public catalog may be served. A platform document that cannot be read keeps
    /// it closed.
    pub async fn public_catalog_enabled(&self) -> bool {
        let Ok(doc) = self.repo.get(None).await else {
            return false;
        };
        self.platform_value(Section::PublicCatalog, doc.as_ref())
            .and_then(|value| typed::<PublicCatalogSettings>(&value))
            .is_ok_and(|settings| settings.enabled)
    }
}

impl<R: McpSettingsRepo + 'static, G: IdGen + 'static> SectionFlows for SettingsService<R, G> {
    async fn read(
        &self,
        actor: &Actor,
        section: Section,
        org: Option<OrgId>,
    ) -> Result<SectionView, SettingsError> {
        permit(actor, Action::Read(AdminResource::McpSettings), org)?;
        let platform_doc = self.repo.get(None).await?;
        let platform = self.platform_value(section, platform_doc.as_ref())?;
        let Some(org) = org else {
            return Ok(SectionView {
                value: platform.clone(),
                effective: platform,
                version: platform_doc.map(|stored| stored.version),
            });
        };
        if section == Section::PublicCatalog {
            return Err(SettingsError::NotFound);
        }
        let doc = self.repo.get(Some(org)).await?;
        let over = doc
            .as_ref()
            .and_then(|stored| stored.value.get(section.key()));
        Ok(SectionView {
            value: over.cloned().unwrap_or(Value::Null),
            effective: Self::clamp(section, &platform, over)?,
            version: doc.as_ref().map(|stored| stored.version),
        })
    }

    async fn write(
        &self,
        actor: &Actor,
        section: Section,
        org: Option<OrgId>,
        value: Value,
        expected: Option<u64>,
    ) -> Result<SectionView, SettingsError> {
        permit(actor, Action::Write(AdminResource::McpSettings), org)?;
        let platform_doc = self.repo.get(None).await?;
        let platform = self.platform_value(section, platform_doc.as_ref())?;
        let (value, effective) = match (org, section) {
            (None, Section::ToolSearch) => {
                let settings: ToolSearchSettings = submitted(&value)?;
                (json_of(&settings)?, json_of(&settings)?)
            }
            (None, Section::PublicCatalog) => {
                let settings: PublicCatalogSettings = submitted(&value)?;
                (json_of(&settings)?, json_of(&settings)?)
            }
            (None, Section::ClientAllowlist) => {
                let list: ClientAllowlist = submitted(&value)?;
                list.validate().map_err(SettingsError::Invalid)?;
                (json_of(&list)?, json_of(&list)?)
            }
            (Some(_), Section::PublicCatalog) => return Err(SettingsError::NotFound),
            (Some(_), Section::ToolSearch) => {
                let over: ToolSearchOverride = submitted(&value)?;
                typed::<ToolSearchSettings>(&platform)?
                    .narrowed_by(&over)
                    .map_err(SettingsError::Invalid)?;
                (
                    json_of(&over)?,
                    Self::clamp(section, &platform, Some(&json_of(&over)?))?,
                )
            }
            (Some(_), Section::ClientAllowlist) => {
                let over: ClientAllowlistOverride = submitted(&value)?;
                typed::<ClientAllowlist>(&platform)?
                    .narrowed_by(&over)
                    .map_err(SettingsError::Invalid)?;
                (
                    json_of(&over)?,
                    Self::clamp(section, &platform, Some(&json_of(&over)?))?,
                )
            }
        };
        let current = self.repo.get(org).await?;
        let doc = merged(current.as_ref(), section.key(), value.clone())?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        let stored = self.repo.put(&audit, org, &doc, expected).await?;
        Ok(SectionView {
            value,
            effective,
            version: Some(stored.version),
        })
    }
}

impl<R: McpSettingsRepo, G: IdGen> super::public_registry::PublicCatalogSwitch
    for SettingsService<R, G>
{
    async fn enabled(&self) -> bool {
        self.public_catalog_enabled().await
    }
}
