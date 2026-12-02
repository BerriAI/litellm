//! The public catalog (design §8.23.17): the global model groups and agents an administrator marked
//! public, shown without a login while the platform's hub settings switch the catalog on. A group
//! or agent of an organization never appears. A group shows its name, the providers of its enabled
//! deployments and the latest probe result; an agent shows the card its own card route serves (the
//! endpoint is the gateway's). Nothing of an endpoint, credential, price or limit is in either.
//! A catalog that was never switched on answers like one that is off.

use std::future::Future;

use litellm_domain::admin::settings::HubSettings;
use litellm_domain::platform::agent::card::{gateway_agent_url, served};
use litellm_ports::admin::{PublicAgents, PublicModelGroup, PublicModelGroups};
use litellm_ports::settings::SettingsRepo;
use serde_json::Value;
use url::Url;

/// The page size of the `/public/v1` lists when the caller names none, and the most it may name.
pub const PAGE_SIZE_DEFAULT: u64 = 50;
pub const PAGE_SIZE_MAX: u64 = 100;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortField {
    ModelGroup,
    Providers,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SortKey {
    pub field: SortField,
    pub descending: bool,
}

/// A parsed list or facet request. `providers` keeps the groups that have any of the named
/// providers (empty: no filter); `search` is a case-insensitive substring of the group name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubQuery {
    pub search: Option<String>,
    pub providers: Vec<String>,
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

/// The groups that match `query`, ordered by its sort keys with the name as the last key.
fn matching(groups: Vec<PublicModelGroup>, query: &HubQuery) -> Vec<PublicModelGroup> {
    let needle = query.search.as_ref().map(|s| s.to_lowercase());
    let mut found: Vec<PublicModelGroup> = groups
        .into_iter()
        .filter(|g| {
            needle
                .as_ref()
                .is_none_or(|n| g.name.to_lowercase().contains(n))
                && (query.providers.is_empty()
                    || g.providers.iter().any(|p| query.providers.contains(p)))
        })
        .collect();
    found.sort_by(|a, b| {
        for key in &query.sort {
            let ordering = match key.field {
                SortField::ModelGroup => a.name.cmp(&b.name),
                SortField::Providers => a.providers.cmp(&b.providers),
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

pub trait PublicModelHubFlows: Send + Sync + 'static {
    fn groups(&self) -> impl Future<Output = Result<Vec<PublicModelGroup>, HubError>> + Send;
    fn group_page(
        &self,
        query: &HubQuery,
    ) -> impl Future<Output = Result<HubPage<PublicModelGroup>, HubError>> + Send;
    /// The distinct providers of the groups that match `query`, sorted.
    fn provider_facet(
        &self,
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
    base: Url,
}

impl<G: PublicModelGroups, A: PublicAgents, S: SettingsRepo> PublicModelHub<G, A, S> {
    /// `base` is the externally reachable origin of the gateway (`public_base_url`): the agents'
    /// cards name their gateway endpoint under it.
    pub fn new(groups: G, agents: A, settings: S, base: Url) -> PublicModelHub<G, A, S> {
        PublicModelHub {
            groups,
            agents,
            settings,
            base,
        }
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

    async fn listed_groups(&self) -> Result<Vec<PublicModelGroup>, HubError> {
        self.enabled_settings().await?;
        self.groups.list().await.map_err(|error| {
            tracing::error!(%error, "public_hub_groups_read_failed");
            HubError::Unavailable
        })
    }
}

impl<G: PublicModelGroups + 'static, A: PublicAgents + 'static, S: SettingsRepo + 'static>
    PublicModelHubFlows for PublicModelHub<G, A, S>
{
    async fn groups(&self) -> Result<Vec<PublicModelGroup>, HubError> {
        self.listed_groups().await
    }

    async fn group_page(&self, query: &HubQuery) -> Result<HubPage<PublicModelGroup>, HubError> {
        Ok(paged(matching(self.listed_groups().await?, query), query))
    }

    async fn provider_facet(&self, query: &HubQuery) -> Result<HubPage<String>, HubError> {
        let mut providers: Vec<String> = matching(self.listed_groups().await?, query)
            .into_iter()
            .flat_map(|g| g.providers)
            .collect();
        providers.sort();
        providers.dedup();
        Ok(paged(providers, query))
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
