//! Routing policy, cache policy and fallback chains of model groups, and the global routing
//! defaults (design §8.23.18, §8.11.4; plan P10 Task 18). A fallback write is checked against the
//! whole graph before it is stored, so a stored chain never names a group that does not exist, is
//! not reachable by its owner, or closes a cycle; the snapshot never meets a bad document.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;

use litellm_domain::admin::fallback_graph::{
    FallbackError, FallbackGraph, GroupOwner, MAX_CHAIN_LEN, check, check_defaults, every_target,
};
use litellm_domain::admin::settings::RoutingDefaults;
use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::cache::CachePolicy;
use litellm_domain::ids::{EventId, ModelGroupId, OrgId};
use litellm_domain::router::fallback::FallbackPolicy;
use litellm_domain::router::policy::RoutingPolicy;
use litellm_ports::admin::{GroupRecord, ModelAdminRepo};
use litellm_ports::clock::IdGen;
use litellm_ports::tenancy::{Actor, AuditEntry};
use serde_json::Value;

use super::failure::{AdminFailure, FieldError};
use super::models::{Fields, allowed, field, missing_write, repo_failure};
use super::settings::{Namespace, SettingView, SettingsFlows};
use super::tenancy::audit_entry;

/// A fallback target as a client names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GroupRef {
    Id(ModelGroupId),
    /// A group name or alias, resolved by the rules of the group being written: its owner's
    /// private groups first, then the global ones (§6.3).
    Name(String),
}

/// The four chains of a group as a client sends them.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FallbackDraft {
    pub generic: Vec<GroupRef>,
    pub context_window: Vec<GroupRef>,
    pub content_policy: Vec<GroupRef>,
    pub budget: Vec<GroupRef>,
}

/// The one rule of the global routing defaults, shared by every route that writes them: the value
/// is a routing-defaults document and its fallback chains name live global groups only.
pub fn check_defaults_value(
    global: &BTreeSet<ModelGroupId>,
    value: &Value,
) -> Result<(), AdminFailure> {
    let parsed: RoutingDefaults = serde_json::from_value(value.clone())
        .map_err(|e| field("routing_defaults", &e.to_string()))?;
    check_defaults(&parsed.fallbacks, global).map_err(graph_failure)
}

fn graph_failure(error: FallbackError) -> AdminFailure {
    let (path, reason) = match error {
        FallbackError::SelfReference => (
            "fallbacks",
            "a model group cannot fall back to itself".to_owned(),
        ),
        FallbackError::Cycle(path) => (
            "fallbacks",
            format!(
                "the fallback chains form a cycle: {}",
                path.iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(" -> ")
            ),
        ),
        FallbackError::TargetNotAvailable(target) => (
            "fallbacks",
            format!("model group {target} is not available as a fallback of this group"),
        ),
    };
    AdminFailure::Validation {
        fields: vec![FieldError {
            path: path.to_owned(),
            reason,
        }],
    }
}

pub struct RoutingAdmin<R, G, S> {
    repo: R,
    ids: G,
    settings: S,
}

impl<R: ModelAdminRepo, G: IdGen, S: SettingsFlows> RoutingAdmin<R, G, S> {
    pub fn new(repo: R, ids: G, settings: S) -> Self {
        Self {
            repo,
            ids,
            settings,
        }
    }

    fn audit(&self, actor: &Actor) -> AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }

    async fn readable(&self, actor: &Actor, id: ModelGroupId) -> Result<GroupRecord, AdminFailure> {
        let group = self
            .repo
            .group(id)
            .await
            .map_err(repo_failure)?
            .ok_or(AdminFailure::NotFound)?;
        if allowed(actor, Action::Read(AdminResource::Routing), group.owner_org) {
            Ok(group)
        } else {
            Err(AdminFailure::NotFound)
        }
    }

    async fn writable(&self, actor: &Actor, id: ModelGroupId) -> Result<GroupRecord, AdminFailure> {
        let group = self
            .repo
            .group(id)
            .await
            .map_err(repo_failure)?
            .ok_or_else(|| missing_write(actor, AdminResource::Routing))?;
        if allowed(
            actor,
            Action::Write(AdminResource::Routing),
            group.owner_org,
        ) {
            Ok(group)
        } else {
            Err(AdminFailure::Forbidden)
        }
    }

    pub async fn fallbacks(
        &self,
        actor: &Actor,
        id: ModelGroupId,
    ) -> Result<(FallbackPolicy, u64), AdminFailure> {
        let group = self.readable(actor, id).await?;
        Ok((group.routing.fallbacks, group.version))
    }

    pub async fn routing_policy(
        &self,
        actor: &Actor,
        id: ModelGroupId,
    ) -> Result<(RoutingPolicy, u64), AdminFailure> {
        let group = self.readable(actor, id).await?;
        Ok((group.routing, group.version))
    }

    pub async fn cache_policy(
        &self,
        actor: &Actor,
        id: ModelGroupId,
    ) -> Result<(CachePolicy, u64), AdminFailure> {
        let group = self.readable(actor, id).await?;
        Ok((group.cache, group.version))
    }

    /// Resolves a client's reference to a group id: an id is checked later against the graph, a
    /// name by the rules of the owner of the group being written.
    async fn resolve(
        &self,
        owner: Option<OrgId>,
        reference: &GroupRef,
    ) -> Result<ModelGroupId, AdminFailure> {
        match reference {
            GroupRef::Id(id) => Ok(*id),
            GroupRef::Name(name) => {
                let mut found = self
                    .repo
                    .group_by_name(owner, name)
                    .await
                    .map_err(repo_failure)?;
                if found.is_none() && owner.is_some() {
                    found = self
                        .repo
                        .group_by_name(None, name)
                        .await
                        .map_err(repo_failure)?;
                }
                found
                    .ok_or_else(|| field("fallbacks", &format!("no model group is named `{name}`")))
            }
        }
    }

    async fn resolve_chain(
        &self,
        owner: Option<OrgId>,
        path: &str,
        chain: &[GroupRef],
    ) -> Result<Vec<ModelGroupId>, AdminFailure> {
        if chain.len() > MAX_CHAIN_LEN {
            return Err(field(path, "a chain holds at most 5 groups"));
        }
        let mut ids = Vec::with_capacity(chain.len());
        for reference in chain {
            ids.push(self.resolve(owner, reference).await?);
        }
        Ok(ids)
    }

    /// Replaces the four chains of a group at `expected_version`.
    pub async fn put_fallbacks(
        &self,
        actor: &Actor,
        id: ModelGroupId,
        expected_version: u64,
        draft: FallbackDraft,
    ) -> Result<(FallbackPolicy, u64), AdminFailure> {
        let current = self.writable(actor, id).await?;
        if current.version != expected_version {
            return Err(AdminFailure::VersionConflict);
        }
        let chains = FallbackPolicy {
            generic: self
                .resolve_chain(current.owner_org, "general", &draft.generic)
                .await?,
            context_window: self
                .resolve_chain(current.owner_org, "context_window", &draft.context_window)
                .await?,
            content_policy: self
                .resolve_chain(current.owner_org, "content_policy", &draft.content_policy)
                .await?,
            budget: self
                .resolve_chain(current.owner_org, "budget", &draft.budget)
                .await?,
        };
        self.check_graph(&current, &chains).await?;
        let mut next = current;
        next.routing.fallbacks = chains;
        self.store(actor, next, expected_version, "model_group.fallbacks")
            .await
    }

    /// Checks `chains` as the chains of `group` against every stored group.
    async fn check_graph(
        &self,
        group: &GroupRecord,
        chains: &FallbackPolicy,
    ) -> Result<(), AdminFailure> {
        let stored = self.repo.fallback_chains().await.map_err(repo_failure)?;
        let owners: BTreeMap<ModelGroupId, GroupOwner> = stored
            .iter()
            .map(|(id, owner, _)| (*id, owner.map_or(GroupOwner::Global, GroupOwner::Org)))
            .collect();
        let graph = FallbackGraph::from_chains(stored.iter().map(|(id, _, chains)| (*id, chains)));
        let own = group.owner_org.map_or(GroupOwner::Global, GroupOwner::Org);
        let mut granted: BTreeSet<ModelGroupId> = BTreeSet::new();
        if let GroupOwner::Org(org) = own {
            for target in every_target(chains) {
                if owners.get(target) == Some(&GroupOwner::Global)
                    && self
                        .repo
                        .granted_to(*target, org)
                        .await
                        .map_err(repo_failure)?
                {
                    granted.insert(*target);
                }
            }
        }
        check(
            &graph,
            group.id,
            own,
            chains,
            &|target| owners.get(&target).copied(),
            &|target, _org| granted.contains(&target),
        )
        .map_err(graph_failure)
    }

    async fn store(
        &self,
        actor: &Actor,
        next: GroupRecord,
        expected_version: u64,
        action: &'static str,
    ) -> Result<(FallbackPolicy, u64), AdminFailure> {
        let version = self
            .repo
            .update_group(&self.audit(actor), &next, expected_version, action)
            .await
            .map_err(repo_failure)?;
        Ok((next.routing.fallbacks, version))
    }

    /// Replaces the routing policy of a group. The fallback chains are written through
    /// [`RoutingAdmin::put_fallbacks`] only: a policy that carries different chains is refused.
    pub async fn put_routing_policy(
        &self,
        actor: &Actor,
        id: ModelGroupId,
        expected_version: u64,
        value: &Value,
    ) -> Result<(RoutingPolicy, u64), AdminFailure> {
        let current = self.writable(actor, id).await?;
        if current.version != expected_version {
            return Err(AdminFailure::VersionConflict);
        }
        let policy: RoutingPolicy = serde_json::from_value(value.clone())
            .map_err(|e| field("routing_policy", &e.to_string()))?;
        let mut fields = Fields::default();
        fields.check("routing_policy", policy.validate());
        if policy.fallbacks != current.routing.fallbacks {
            fields.fail(
                "routing_policy.fallbacks",
                "fallback chains are written through the fallbacks resource",
            );
        }
        fields.finish()?;
        let mut next = current;
        next.routing = policy;
        let routing = next.routing.clone();
        let version = self
            .repo
            .update_group(
                &self.audit(actor),
                &next,
                expected_version,
                "model_group.routing_policy",
            )
            .await
            .map_err(repo_failure)?;
        Ok((routing, version))
    }

    pub async fn put_cache_policy(
        &self,
        actor: &Actor,
        id: ModelGroupId,
        expected_version: u64,
        value: &Value,
    ) -> Result<(CachePolicy, u64), AdminFailure> {
        let current = self.writable(actor, id).await?;
        if current.version != expected_version {
            return Err(AdminFailure::VersionConflict);
        }
        let policy: CachePolicy = serde_json::from_value(value.clone())
            .map_err(|e| field("cache_policy", &e.to_string()))?;
        let mut next = current;
        next.cache = policy.clone();
        let version = self
            .repo
            .update_group(
                &self.audit(actor),
                &next,
                expected_version,
                "model_group.cache_policy",
            )
            .await
            .map_err(repo_failure)?;
        Ok((policy, version))
    }

    pub async fn defaults(&self, actor: &Actor) -> Result<SettingView, AdminFailure> {
        self.settings.get(actor, Namespace::RoutingDefaults).await
    }

    /// Writes the global routing defaults (platform only). The global fallbacks must name live
    /// global groups, and the chains must not close a cycle among them.
    pub async fn put_defaults(
        &self,
        actor: &Actor,
        value: &Value,
        expected_version: Option<u64>,
    ) -> Result<SettingView, AdminFailure> {
        if !allowed(actor, Action::Write(AdminResource::Routing), None) {
            return Err(AdminFailure::Forbidden);
        }
        let global: BTreeSet<ModelGroupId> = self
            .repo
            .fallback_chains()
            .await
            .map_err(repo_failure)?
            .into_iter()
            .filter(|(_, owner, _)| owner.is_none())
            .map(|(id, _, _)| id)
            .collect();
        check_defaults_value(&global, value)?;
        self.settings
            .put(actor, Namespace::RoutingDefaults, value, expected_version)
            .await
    }
}

/// What the HTTP layer needs from routing management.
pub trait RoutingFlows: Send + Sync + 'static {
    fn fallbacks(
        &self,
        actor: &Actor,
        id: ModelGroupId,
    ) -> impl Future<Output = Result<(FallbackPolicy, u64), AdminFailure>> + Send;
    fn routing_policy(
        &self,
        actor: &Actor,
        id: ModelGroupId,
    ) -> impl Future<Output = Result<(RoutingPolicy, u64), AdminFailure>> + Send;
    fn cache_policy(
        &self,
        actor: &Actor,
        id: ModelGroupId,
    ) -> impl Future<Output = Result<(CachePolicy, u64), AdminFailure>> + Send;
    fn put_fallbacks(
        &self,
        actor: &Actor,
        id: ModelGroupId,
        expected_version: u64,
        draft: FallbackDraft,
    ) -> impl Future<Output = Result<(FallbackPolicy, u64), AdminFailure>> + Send;
    fn put_routing_policy(
        &self,
        actor: &Actor,
        id: ModelGroupId,
        expected_version: u64,
        value: &Value,
    ) -> impl Future<Output = Result<(RoutingPolicy, u64), AdminFailure>> + Send;
    fn put_cache_policy(
        &self,
        actor: &Actor,
        id: ModelGroupId,
        expected_version: u64,
        value: &Value,
    ) -> impl Future<Output = Result<(CachePolicy, u64), AdminFailure>> + Send;
    fn defaults(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<SettingView, AdminFailure>> + Send;
    fn put_defaults(
        &self,
        actor: &Actor,
        value: &Value,
        expected_version: Option<u64>,
    ) -> impl Future<Output = Result<SettingView, AdminFailure>> + Send;
}

impl<R, G, S> RoutingFlows for RoutingAdmin<R, G, S>
where
    R: ModelAdminRepo + 'static,
    G: IdGen + 'static,
    S: SettingsFlows,
{
    async fn fallbacks(
        &self,
        actor: &Actor,
        id: ModelGroupId,
    ) -> Result<(FallbackPolicy, u64), AdminFailure> {
        RoutingAdmin::fallbacks(self, actor, id).await
    }

    async fn routing_policy(
        &self,
        actor: &Actor,
        id: ModelGroupId,
    ) -> Result<(RoutingPolicy, u64), AdminFailure> {
        RoutingAdmin::routing_policy(self, actor, id).await
    }

    async fn cache_policy(
        &self,
        actor: &Actor,
        id: ModelGroupId,
    ) -> Result<(CachePolicy, u64), AdminFailure> {
        RoutingAdmin::cache_policy(self, actor, id).await
    }

    async fn put_fallbacks(
        &self,
        actor: &Actor,
        id: ModelGroupId,
        expected_version: u64,
        draft: FallbackDraft,
    ) -> Result<(FallbackPolicy, u64), AdminFailure> {
        RoutingAdmin::put_fallbacks(self, actor, id, expected_version, draft).await
    }

    async fn put_routing_policy(
        &self,
        actor: &Actor,
        id: ModelGroupId,
        expected_version: u64,
        value: &Value,
    ) -> Result<(RoutingPolicy, u64), AdminFailure> {
        RoutingAdmin::put_routing_policy(self, actor, id, expected_version, value).await
    }

    async fn put_cache_policy(
        &self,
        actor: &Actor,
        id: ModelGroupId,
        expected_version: u64,
        value: &Value,
    ) -> Result<(CachePolicy, u64), AdminFailure> {
        RoutingAdmin::put_cache_policy(self, actor, id, expected_version, value).await
    }

    async fn defaults(&self, actor: &Actor) -> Result<SettingView, AdminFailure> {
        RoutingAdmin::defaults(self, actor).await
    }

    async fn put_defaults(
        &self,
        actor: &Actor,
        value: &Value,
        expected_version: Option<u64>,
    ) -> Result<SettingView, AdminFailure> {
        RoutingAdmin::put_defaults(self, actor, value, expected_version).await
    }
}
