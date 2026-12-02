//! The public catalog (design §8.23.17): the global model groups and agents an administrator marked
//! public, shown without a login while the platform's hub settings switch the catalog on. A group
//! or agent of an organization never appears. A group shows its name, the providers of its enabled
//! deployments, its modes and features and the latest probe result; an agent shows the card its own
//! card route serves (the endpoint is the gateway's). Nothing of an endpoint, credential, upstream
//! model name, price or limit is in either. A catalog that was never switched on answers like one
//! that is off.
//!
//! Modes and features are the union over the group's enabled global deployments of what the
//! catalog says of the model each one serves; a deployment whose model has no catalog entry
//! contributes nothing.

use std::collections::BTreeSet;
use std::future::Future;
use std::sync::Arc;

use litellm_domain::admin::settings::HubSettings;
use litellm_domain::platform::agent::card::{gateway_agent_url, served};
use litellm_ports::admin::{
    ModelInfoSource, PublicAgents, PublicGroupHealth, PublicModelGroup, PublicModelGroups,
};
use litellm_ports::settings::SettingsRepo;
use serde_json::Value;
use url::Url;

/// The page size of the `/public/v1` lists when the caller names none, and the most it may name.
pub const PAGE_SIZE_DEFAULT: u64 = 50;
pub const PAGE_SIZE_MAX: u64 = 100;

/// The prefix the catalog may put on a capability name; the public name is without it.
const FEATURE_PREFIX: &str = "supports_";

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

/// A public model group as the catalog shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicGroup {
    pub name: String,
    pub providers: Vec<String>,
    pub modes: Vec<String>,
    pub features: Vec<String>,
    pub health: Option<PublicGroupHealth>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortField {
    ModelGroup,
    Providers,
    Mode,
    Features,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SortKey {
    pub field: SortField,
    pub descending: bool,
}

/// A parsed list or facet request. Each filter keeps the groups that have any of the named values
/// (empty: no filter); `search` is a case-insensitive substring of the group name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubQuery {
    pub search: Option<String>,
    pub providers: Vec<String>,
    pub modes: Vec<String>,
    pub features: Vec<String>,
    pub sort: Vec<SortKey>,
    pub page: u64,
    pub page_size: u64,
}

/// One page, and whether another follows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubPage<T> {
    pub data: Vec<T>,
    pub page: u64,
    pub page_size: u64,
    pub has_more: bool,
}

/// The hub settings while the public catalog is on: the one switch every public catalog route
/// obeys. A hub setting that was never written, or cannot be read as one, is off; a settings
/// store that cannot answer is `Unavailable`.
pub async fn enabled_hub_settings<S: SettingsRepo>(settings: &S) -> Result<HubSettings, HubError> {
    let stored = settings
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

/// Whether `held` has any of `wanted` (everything matches an empty `wanted`).
fn any_of(held: &[String], wanted: &[String]) -> bool {
    wanted.is_empty() || held.iter().any(|value| wanted.contains(value))
}

/// The groups that match `query`, ordered by its sort keys with the name as the last key.
fn matching(groups: Vec<PublicGroup>, query: &HubQuery) -> Vec<PublicGroup> {
    let needle = query.search.as_ref().map(|s| s.to_lowercase());
    let mut found: Vec<PublicGroup> = groups
        .into_iter()
        .filter(|g| {
            needle
                .as_ref()
                .is_none_or(|n| g.name.to_lowercase().contains(n))
                && any_of(&g.providers, &query.providers)
                && any_of(&g.modes, &query.modes)
                && any_of(&g.features, &query.features)
        })
        .collect();
    found.sort_by(|a, b| {
        for key in &query.sort {
            let ordering = match key.field {
                SortField::ModelGroup => a.name.cmp(&b.name),
                SortField::Providers => a.providers.cmp(&b.providers),
                SortField::Mode => a.modes.cmp(&b.modes),
                SortField::Features => a.features.cmp(&b.features),
            };
            let ordering = if key.descending {
                ordering.reverse()
            } else {
                ordering
            };
            if ordering.is_ne() {
                return ordering;
            }
        }
        a.name.cmp(&b.name)
    });
    found
}

/// The page `query` names of `rows`: one more than the page is looked at to know whether a next
/// page exists.
fn paged<T>(rows: Vec<T>, query: &HubQuery) -> HubPage<T> {
    let skip =
        usize::try_from((query.page - 1).saturating_mul(query.page_size)).unwrap_or(usize::MAX);
    let size = usize::try_from(query.page_size).unwrap_or(usize::MAX);
    let mut window: Vec<T> = rows
        .into_iter()
        .skip(skip)
        .take(size.saturating_add(1))
        .collect();
    let has_more = window.len() > size;
    window.truncate(size);
    HubPage {
        data: window,
        page: query.page,
        page_size: query.page_size,
        has_more,
    }
}

/// The facets a catalog serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Facet {
    Providers,
    Modes,
    Features,
}

impl Facet {
    pub fn parse(name: &str) -> Option<Facet> {
        match name {
            "providers" => Some(Facet::Providers),
            "modes" => Some(Facet::Modes),
            "features" => Some(Facet::Features),
            _ => None,
        }
    }

    fn values(self, group: PublicGroup) -> Vec<String> {
        match self {
            Facet::Providers => group.providers,
            Facet::Modes => group.modes,
            Facet::Features => group.features,
        }
    }
}

pub trait PublicModelHubFlows: Send + Sync + 'static {
    fn groups(&self) -> impl Future<Output = Result<Vec<PublicGroup>, HubError>> + Send;
    fn group_page(
        &self,
        query: &HubQuery,
    ) -> impl Future<Output = Result<HubPage<PublicGroup>, HubError>> + Send;
    /// The distinct values of `facet` over the groups that match `query`, sorted.
    fn facet(
        &self,
        facet: Facet,
        query: &HubQuery,
    ) -> impl Future<Output = Result<HubPage<String>, HubError>> + Send;
    /// The public agents' cards as their own card routes serve them.
    fn agents(&self) -> impl Future<Output = Result<Vec<Value>, HubError>> + Send;
    fn info(&self) -> impl Future<Output = Result<HubInfo, HubError>> + Send;
}

pub struct PublicModelHub<G, A, S> {
    groups: G,
    agents: A,
    settings: S,
    catalog: Arc<dyn ModelInfoSource>,
    base: Url,
}

impl<G: PublicModelGroups, A: PublicAgents, S: SettingsRepo> PublicModelHub<G, A, S> {
    /// `catalog` answers for the models of global deployments (no owner organization); `base` is
    /// the externally reachable origin of the gateway (`public_base_url`): the agents' cards name
    /// their gateway endpoint under it.
    pub fn new(
        groups: G,
        agents: A,
        settings: S,
        catalog: Arc<dyn ModelInfoSource>,
        base: Url,
    ) -> PublicModelHub<G, A, S> {
        PublicModelHub {
            groups,
            agents,
            settings,
            catalog,
            base,
        }
    }

    /// The hub settings, once the catalog is on.
    async fn enabled_settings(&self) -> Result<HubSettings, HubError> {
        enabled_hub_settings(&self.settings).await
    }

    /// The union of the catalog's mode and capability names over the group's deployments.
    fn shown(&self, group: PublicModelGroup) -> PublicGroup {
        let mut modes = BTreeSet::new();
        let mut features = BTreeSet::new();
        for (provider, model) in &group.upstream {
            let Some(info) = self.catalog.info(None, provider, model) else {
                continue;
            };
            modes.extend(info.mode);
            features.extend(info.supports.into_iter().map(|name| {
                name.strip_prefix(FEATURE_PREFIX)
                    .map_or(name.clone(), str::to_owned)
            }));
        }
        PublicGroup {
            name: group.name,
            providers: group.providers,
            modes: modes.into_iter().collect(),
            features: features.into_iter().collect(),
            health: group.health,
        }
    }

    async fn listed_groups(&self) -> Result<Vec<PublicGroup>, HubError> {
        self.enabled_settings().await?;
        let groups = self.groups.list().await.map_err(|error| {
            tracing::error!(%error, "public_hub_groups_read_failed");
            HubError::Unavailable
        })?;
        Ok(groups.into_iter().map(|g| self.shown(g)).collect())
    }
}

impl<G: PublicModelGroups + 'static, A: PublicAgents + 'static, S: SettingsRepo + 'static>
    PublicModelHubFlows for PublicModelHub<G, A, S>
{
    async fn groups(&self) -> Result<Vec<PublicGroup>, HubError> {
        self.listed_groups().await
    }

    async fn group_page(&self, query: &HubQuery) -> Result<HubPage<PublicGroup>, HubError> {
        Ok(paged(matching(self.listed_groups().await?, query), query))
    }

    async fn facet(&self, facet: Facet, query: &HubQuery) -> Result<HubPage<String>, HubError> {
        let mut values: Vec<String> = matching(self.listed_groups().await?, query)
            .into_iter()
            .flat_map(|g| facet.values(g))
            .collect();
        values.sort();
        values.dedup();
        Ok(paged(values, query))
    }

    async fn agents(&self) -> Result<Vec<Value>, HubError> {
        self.enabled_settings().await?;
        let agents = self.agents.list().await.map_err(|error| {
            tracing::error!(%error, "public_hub_agents_read_failed");
            HubError::Unavailable
        })?;
        agents
            .into_iter()
            .map(|agent| {
                let url =
                    gateway_agent_url(&self.base, &agent.id.to_string()).ok_or_else(|| {
                        tracing::error!("public_hub_base_url_cannot_hold_a_path");
                        HubError::Unavailable
                    })?;
                Ok(served(&agent.card, &url, agent.card_version))
            })
            .collect()
    }

    async fn info(&self) -> Result<HubInfo, HubError> {
        let hub = self.enabled_settings().await?;
        Ok(HubInfo {
            introduction: hub.introduction,
            useful_links: hub.useful_links,
        })
    }
}
