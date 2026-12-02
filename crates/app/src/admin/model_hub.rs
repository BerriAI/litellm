//! The public model catalog (design §8.23.17): the global model groups an administrator marked
//! public, shown without a login while the platform's hub settings switch the catalog on. A group
//! of an organization never appears; a group shows its name, the providers of its enabled
//! deployments and the latest probe result, and nothing of an endpoint, credential, price or limit.
//! A catalog that was never switched on answers like one that is off.

use std::future::Future;

use litellm_domain::admin::settings::HubSettings;
use litellm_ports::admin::{PublicModelGroup, PublicModelGroups};
use litellm_ports::settings::SettingsRepo;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HubError {
    /// The catalog is off: the hub settings were never written, or `public_catalog` is false.
    #[error("the public catalog is not enabled")]
    Disabled,
    #[error("the catalog source is unavailable")]
    Unavailable,
}

/// What `/public/model_hub/info` shows: the hub's introduction and links.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubInfo {
    pub introduction: Option<String>,
    pub useful_links: Vec<String>,
}

pub trait PublicModelHubFlows: Send + Sync + 'static {
    fn groups(&self) -> impl Future<Output = Result<Vec<PublicModelGroup>, HubError>> + Send;
    fn info(&self) -> impl Future<Output = Result<HubInfo, HubError>> + Send;
}

pub struct PublicModelHub<G, S> {
    groups: G,
    settings: S,
}

impl<G: PublicModelGroups, S: SettingsRepo> PublicModelHub<G, S> {
    pub fn new(groups: G, settings: S) -> PublicModelHub<G, S> {
        PublicModelHub { groups, settings }
    }

    /// The hub settings, once the catalog is on.
    async fn enabled_settings(&self) -> Result<HubSettings, HubError> {
        let stored = self
            .settings
            .get("hub", None, None)
            .await
            .map_err(|error| {
                tracing::error!(%error, "public_hub_settings_read_failed");
                HubError::Unavailable
            })?
            .ok_or(HubError::Disabled)?;
        let hub = serde_json::from_value::<HubSettings>(stored.value).map_err(|error| {
            tracing::error!(%error, "public_hub_settings_unreadable");
            HubError::Disabled
        })?;
        if hub.public_catalog {
            Ok(hub)
        } else {
            Err(HubError::Disabled)
        }
    }
}

impl<G: PublicModelGroups + 'static, S: SettingsRepo + 'static> PublicModelHubFlows
    for PublicModelHub<G, S>
{
    async fn groups(&self) -> Result<Vec<PublicModelGroup>, HubError> {
        self.enabled_settings().await?;
        self.groups.list().await.map_err(|error| {
            tracing::error!(%error, "public_hub_groups_read_failed");
            HubError::Unavailable
        })
    }

    async fn info(&self) -> Result<HubInfo, HubError> {
        let hub = self.enabled_settings().await?;
        Ok(HubInfo {
            introduction: hub.introduction,
            useful_links: hub.useful_links,
        })
    }
}
