//! Scope expansion of one request (design §8.2, §6.3; plan Task 5): which limit scopes apply, in
//! which order, and whether the principal may use the served model group at all.

use std::collections::BTreeSet;

use crate::ids::ModelGroupId;
use crate::limits::{Budget, LimitPolicy, LimitScope, RateLimits};
use crate::resource::ResourceRef;

/// What admission needs to know about one entity of the principal's chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityFacts {
    pub scope: LimitScope,
    pub policy: Option<LimitPolicy>,
    pub policy_version: u64,
    pub blocked: bool,
    pub expired: bool,
    pub allowed_models: AllowedModels,
}

/// The model groups one entity allows (D20).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum AllowedModels {
    /// No restriction of its own: the upper layers decide (an empty `allowed_models` list).
    #[default]
    Inherit,
    /// Exactly these groups; an empty set allows none (a list whose names no longer resolve).
    Only(BTreeSet<ModelGroupId>),
}

/// The entity chain of one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrincipalFacts {
    /// `None` for a caller without a virtual key (D2): no key-level limits or budgets apply.
    pub key: Option<EntityFacts>,
    pub project: Option<EntityFacts>,
    pub team: EntityFacts,
    pub membership: Option<EntityFacts>,
    pub org: EntityFacts,
    pub end_user: Option<EntityFacts>,
    pub tags: Vec<EntityFacts>,
}

impl PrincipalFacts {
    /// Fixed admission order: `key?, project?, team, membership?, org, end_user?, tag*`.
    fn entities(&self) -> impl Iterator<Item = &EntityFacts> {
        self.key
            .iter()
            .chain(self.project.as_ref())
            .chain(std::iter::once(&self.team))
            .chain(self.membership.as_ref())
            .chain(std::iter::once(&self.org))
            .chain(self.end_user.as_ref())
            .chain(self.tags.iter())
    }
}

/// One scope a request is admitted against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveScope {
    pub scope: LimitScope,
    pub budget: Option<Budget>,
    pub rate: Option<RateLimits>,
    pub policy_version: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScopeRejection {
    Blocked(LimitScope),
    Expired(LimitScope),
    ModelNotAllowed,
}

/// The scopes `served` is admitted against, in fixed order. An entity contributes its own
/// scope when its policy has a budget or a rate, followed by a model scope when the policy carries a budget or rate for `served`.
/// The first blocked or expired entity (in that order) rejects; then the model must be allowed.
pub fn admission_scopes(
    p: &PrincipalFacts,
    served: ModelGroupId,
) -> Result<Vec<EffectiveScope>, ScopeRejection> {
    ensure_entities_usable(p)?;
    if allowed_models(p).is_some_and(|allowed| !allowed.contains(&served)) {
        return Err(ScopeRejection::ModelNotAllowed);
    }
    Ok(expand_scopes(p, served))
}

/// The scopes a read of a resource the caller owns is counted against (design §8.15, §4.2
/// Resource shape): the same expansion as [`admission_scopes`], without the model permission. The
/// resource is judged by who owns it, and an owner may read what it created even after its
/// access to the model group ended.
pub fn owned_resource_scopes(
    p: &PrincipalFacts,
    served: ModelGroupId,
) -> Result<Vec<EffectiveScope>, ScopeRejection> {
    ensure_entities_usable(p)?;
    Ok(expand_scopes(p, served))
}

/// The scopes of the principal's own entities, with no resource scope: what a call that names no
/// model group is admitted against. The first blocked or expired entity rejects.
pub fn principal_scopes(p: &PrincipalFacts) -> Result<Vec<EffectiveScope>, ScopeRejection> {
    ensure_entities_usable(p)?;
    Ok(p.entities()
        .filter_map(|entity| {
            own_scope(
                &entity.scope,
                entity.policy.as_ref()?,
                entity.policy_version,
            )
        })
        .collect())
}

/// The budgets the chain keeps on `resource` itself (§8.18.8: an attached operation counts
/// against its own resource): the per-resource scopes only, without rates and without the
/// entities' own scopes.
pub fn resource_budget_scopes(p: &PrincipalFacts, resource: ResourceRef) -> Vec<EffectiveScope> {
    p.entities()
        .filter_map(|entity| {
            let policy = entity.policy.as_ref()?;
            let budget = policy.resource_budgets.get(&resource).copied()?;
            Some(EffectiveScope {
                scope: entity.scope.clone().with_resource(resource),
                budget: Some(budget),
                rate: None,
                policy_version: entity.policy_version,
            })
        })
        .collect()
}

fn ensure_entities_usable(p: &PrincipalFacts) -> Result<(), ScopeRejection> {
    for entity in p.entities() {
        if entity.blocked {
            return Err(ScopeRejection::Blocked(entity.scope.clone()));
        }
        if entity.expired {
            return Err(ScopeRejection::Expired(entity.scope.clone()));
        }
    }
    Ok(())
}

fn expand_scopes(p: &PrincipalFacts, served: ModelGroupId) -> Vec<EffectiveScope> {
    let resource = ResourceRef::ModelGroup(served);
    let mut scopes = Vec::new();
    for entity in p.entities() {
        if let Some(policy) = &entity.policy {
            scopes.extend(entity_scopes(
                &entity.scope,
                policy,
                entity.policy_version,
                resource,
            ));
        }
    }
    scopes
}

fn own_scope(
    scope: &LimitScope,
    policy: &LimitPolicy,
    policy_version: u64,
) -> Option<EffectiveScope> {
    (policy.budget.is_some() || policy.rate.is_some()).then(|| EffectiveScope {
        scope: scope.clone(),
        budget: policy.budget,
        rate: policy.rate,
        policy_version,
    })
}

/// The scopes one entity's `policy` contributes for `resource`: its own scope when the policy
/// has a budget or a rate, followed by its scope on `resource` when the policy carries a budget
/// or rate for it.
pub fn entity_scopes(
    scope: &LimitScope,
    policy: &LimitPolicy,
    policy_version: u64,
    resource: ResourceRef,
) -> Vec<EffectiveScope> {
    let mut scopes: Vec<EffectiveScope> = own_scope(scope, policy, policy_version)
        .into_iter()
        .collect();
    let budget = policy.resource_budgets.get(&resource).copied();
    let rate = policy.resource_rates.get(&resource).copied();
    if budget.is_some() || rate.is_some() {
        scopes.push(EffectiveScope {
            scope: scope.clone().with_resource(resource),
            budget,
            rate,
            policy_version,
        });
    }
    scopes
}

/// The scopes that cap the tokens queued in batches, with the cap of each: the key and the team
/// whose own policy sets `enqueued_tokens` (design §8.18.6.4).
pub fn enqueued_quotas(p: &PrincipalFacts) -> Vec<(LimitScope, u64)> {
    p.key
        .iter()
        .chain(std::iter::once(&p.team))
        .filter_map(|entity| {
            let cap = entity.policy.as_ref()?.rate?.enqueued_tokens?;
            Some((entity.scope.clone(), cap))
        })
        .collect()
}

/// Intersection of every restricting layer's set; `None` = unrestricted.
pub fn allowed_models(p: &PrincipalFacts) -> Option<BTreeSet<ModelGroupId>> {
    p.entities()
        .filter_map(|e| match &e.allowed_models {
            AllowedModels::Inherit => None,
            AllowedModels::Only(set) => Some(set),
        })
        .fold(None, |acc: Option<BTreeSet<ModelGroupId>>, set| {
            Some(match acc {
                None => set.clone(),
                Some(acc) => acc.intersection(set).copied().collect(),
            })
        })
}
