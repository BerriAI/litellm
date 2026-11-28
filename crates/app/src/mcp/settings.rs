//! Settings of semantic tool discovery (design §8.10.11): the platform document and the override
//! of each organization. Only a platform administrator writes them. An override can only narrow
//! the platform setting, and what an organization runs under is its override clamped by the
//! platform setting as it stands now.

use std::future::Future;

use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::ids::{EventId, OrgId};
use litellm_domain::mcp::semantic::{
    SemanticFilterOverride, SemanticFilterSettings, SettingsInvalid,
};
use litellm_ports::clock::IdGen;
use litellm_ports::mcp::{McpSettingsRepo, McpSettingsRepoError, StoredMcpSettings};
use litellm_ports::tenancy::Actor;
use serde_json::{Value, json};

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
}

impl<R: McpSettingsRepo, G: IdGen> SettingsService<R, G> {
    pub fn new(repo: R, ids: G) -> SettingsService<R, G> {
        SettingsService { repo, ids }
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

fn section<T: serde::de::DeserializeOwned>(stored: &StoredMcpSettings) -> Result<T, SettingsError> {
    let part = stored
        .value
        .get(SEMANTIC_FILTER)
        .cloned()
        .unwrap_or_else(|| json!({}));
    serde_json::from_value(part).map_err(|_| SettingsError::Unreadable)
}

fn document<T: serde::Serialize>(value: &T) -> Result<Value, SettingsError> {
    let part = serde_json::to_value(value).map_err(|_| SettingsError::Unavailable)?;
    Ok(json!({ SEMANTIC_FILTER: part }))
}

fn permit(actor: &Actor, action: Action) -> Result<(), SettingsError> {
    if allowed(actor, action, None) {
        Ok(())
    } else {
        Err(SettingsError::Forbidden)
    }
}

impl<R: McpSettingsRepo + 'static, G: IdGen + 'static> SettingsFlows for SettingsService<R, G> {
    async fn platform(&self, actor: &Actor) -> Result<PlatformSemanticSettings, SettingsError> {
        permit(actor, Action::Read(AdminResource::McpSettings))?;
        self.read_platform().await
    }

    async fn put_platform(
        &self,
        actor: &Actor,
        settings: SemanticFilterSettings,
        expected: Option<u64>,
    ) -> Result<PlatformSemanticSettings, SettingsError> {
        permit(actor, Action::Write(AdminResource::McpSettings))?;
        settings.validate().map_err(SettingsError::Invalid)?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        let stored = self
            .repo
            .put(&audit, None, &document(&settings)?, expected)
            .await?;
        Ok(PlatformSemanticSettings {
            settings,
            version: Some(stored.version),
        })
    }

    async fn org(&self, actor: &Actor, org: OrgId) -> Result<OrgSemanticSettings, SettingsError> {
        permit(actor, Action::Read(AdminResource::McpSettings))?;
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
        permit(actor, Action::Write(AdminResource::McpSettings))?;
        let platform = self.read_platform().await?;
        platform
            .settings
            .narrowed_by(&over)
            .map_err(SettingsError::Invalid)?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        let stored = self
            .repo
            .put(&audit, Some(org), &document(&over)?, expected)
            .await?;
        Ok(Self::view_of(
            &platform.settings,
            Some((over, stored.version)),
        ))
    }
}
