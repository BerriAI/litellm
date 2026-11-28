//! Collects the policies of one request (design §8.23.2): the attachments that match it, the
//! policies attached to its key, project, team and user, and the ones its body names. Production
//! versions and attachments come from the configuration snapshot, so the common request costs no
//! database round trip; a draft or published version a caller that may test policies names is read
//! by id into a bounded cache.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use litellm_domain::ids::{OrgId, PolicyId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::platform::policy::condition::CelRunner;
use litellm_domain::platform::policy::inherit::{
    InheritanceGraph, PolicyNode, applies, resolve_guardrails,
};
use litellm_domain::platform::policy::matcher::{Attachment, MatchCtx, PolicyMatcher};
use litellm_domain::platform::policy::pipeline::Pipeline;
use litellm_domain::platform::policy::wire::{RequestedPolicy, parse_requested};
use litellm_ports::config::{OrgConfig, PolicyConfigs, PolicyRow};
use litellm_ports::guardrail::{PolicyFailure, ResolveCtx};
use litellm_ports::platform::PolicyRepo;
use moka::future::Cache;

use crate::config::Snapshot;
use crate::license::{RuntimeDecision, RuntimeGate};

const VIA_DIRECT: &str = "direct";
const VIA_REQUEST: &str = "request";

/// How many draft and published versions an instance keeps, and for how long: a draft can be
/// edited, so an entry is never trusted past `ttl`.
#[derive(Debug, Clone, Copy)]
pub struct DraftCache {
    pub capacity: u64,
    pub ttl: Duration,
}

/// A policy that applies to a request, in application order.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedPolicy {
    pub name: String,
    /// Why it applies, as `x-litellm-policy-sources` shows it.
    pub via: String,
    /// The names of the guardrails it mounts, after inheritance.
    pub guardrails: Vec<String>,
    pub pipeline: Option<Pipeline>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ResolvedPolicies {
    pub policies: Vec<ResolvedPolicy>,
}

pub struct PolicyResolver<R> {
    repo: R,
    cel: Arc<dyn CelRunner>,
    gate: Arc<dyn RuntimeGate>,
    drafts: Cache<PolicyId, Arc<PolicyRow>>,
}

/// The policy rows one organization can see: the gateway-wide ones and its own, an own policy
/// shadowing a gateway-wide one of the same name.
struct Visible<'a> {
    org: OrgId,
    config: &'a OrgConfig,
    global: &'a PolicyConfigs,
}

impl Visible<'_> {
    fn production(&self) -> impl Iterator<Item = &PolicyRow> {
        let global = self
            .global
            .production
            .iter()
            .filter(|row| row.owner_org.is_none());
        let own = self
            .config
            .policies
            .production
            .iter()
            .filter(|row| row.owner_org == Some(self.org));
        global.chain(own)
    }

    fn attachments(&self) -> Vec<Attachment> {
        let global = self
            .global
            .attachments
            .iter()
            .filter(|row| row.owner_org.is_none())
            .filter(|row| row.scope_orgs.is_empty() || row.scope_orgs.contains(&self.org));
        let own = self
            .config
            .policies
            .attachments
            .iter()
            .filter(|row| row.owner_org == Some(self.org));
        global
            .chain(own)
            .map(|row| Attachment {
                policy: row.policy.clone(),
                global: row.global,
                teams: row.teams.clone(),
                keys: row.keys.clone(),
                models: row.models.clone(),
                tags: row.tags.clone(),
                priority: row.priority,
                is_default: row.is_default,
            })
            .collect()
    }
}

fn node(row: &PolicyRow) -> PolicyNode {
    PolicyNode {
        inherit: row.inherit.clone(),
        add: row.add.clone(),
        remove: row.remove.clone(),
        condition: row.condition.clone(),
    }
}

/// The policies a request can use by name, with the versions named by id laid over them.
struct Book {
    graph: InheritanceGraph,
    pipelines: BTreeMap<String, Pipeline>,
}

impl Book {
    fn of(view: &Visible<'_>) -> Book {
        let mut book = Book {
            graph: InheritanceGraph::new(),
            pipelines: BTreeMap::new(),
        };
        view.production().for_each(|row| book.put(row));
        book
    }

    fn put(&mut self, row: &PolicyRow) {
        self.graph.insert(row.name.clone(), node(row));
        match &row.pipeline {
            Some(pipeline) => self.pipelines.insert(row.name.clone(), pipeline.clone()),
            None => self.pipelines.remove(&row.name),
        };
    }
}

fn match_ctx(ctx: &ResolveCtx, config: &OrgConfig) -> MatchCtx {
    MatchCtx {
        team_alias: ctx
            .team
            .and_then(|id| config.teams.iter().find(|team| team.id == id))
            .map(|team| team.name.clone()),
        team_id: ctx.team.map(|id| id.to_string()),
        key_alias: ctx.policy.key_alias.clone(),
        key_id: ctx.key.map(|id| id.to_string()),
        model: ctx.policy.model.clone(),
        tags: ctx.tags.clone(),
        org: Some(config.org.name.clone()),
        route: ctx.policy.route.clone(),
        metadata: ctx.policy.metadata.clone(),
    }
}

/// Decides, once per policy, whether the condition of some layer of its chain holds. A condition
/// that cannot be decided is remembered as the failure of the whole collection.
struct Conditions<'a> {
    graph: &'a InheritanceGraph,
    ctx: &'a MatchCtx,
    cel: &'a dyn CelRunner,
    memo: RefCell<BTreeMap<String, bool>>,
    failure: Cell<Option<PolicyFailure>>,
}

impl Conditions<'_> {
    fn holds(&self, name: &str) -> bool {
        if let Some(known) = self.memo.borrow().get(name) {
            return *known;
        }
        let holds = applies(self.graph, name, self.ctx, self.cel).unwrap_or_else(|error| {
            tracing::error!(
                event = "policy_condition_failed",
                policy = name,
                reason = %error.0,
                "a policy condition could not be decided"
            );
            self.failure.set(Some(PolicyFailure::Unresolvable));
            false
        });
        self.memo.borrow_mut().insert(name.to_owned(), holds);
        holds
    }

    fn settled(&self) -> Result<(), PolicyFailure> {
        self.failure.get().map_or(Ok(()), Err)
    }
}

impl<R: PolicyRepo> PolicyResolver<R> {
    pub fn new(
        repo: R,
        cel: Arc<dyn CelRunner>,
        gate: Arc<dyn RuntimeGate>,
        drafts: DraftCache,
    ) -> PolicyResolver<R> {
        PolicyResolver {
            repo,
            cel,
            gate,
            drafts: Cache::builder()
                .max_capacity(drafts.capacity)
                .time_to_live(drafts.ttl)
                .build(),
        }
    }

    /// The policies that apply to the request `ctx` describes, in application order: matching
    /// attachments, then the direct attachments of its entities, then the ones its body names.
    /// A policy another organization owns, an unknown name, and a version named by id by a caller
    /// that may not test policies never apply and are never silently skipped.
    pub async fn collect(
        &self,
        snapshot: &Snapshot,
        ctx: &ResolveCtx,
    ) -> Result<ResolvedPolicies, PolicyFailure> {
        let Some(org) = ctx.org else {
            return Ok(ResolvedPolicies::default());
        };
        let Some(config) = snapshot.orgs.get(&org) else {
            return Ok(ResolvedPolicies::default());
        };
        let view = Visible {
            org,
            config,
            global: &snapshot.global.policies,
        };
        let direct = self.direct(org, &ctx.policy.direct)?;
        let mut book = Book::of(&view);
        let requested = self.requested(&mut book, org, ctx).await?;
        self.select(
            &view,
            &book,
            &match_ctx(ctx, config),
            (direct, requested.as_slice()),
        )
    }

    fn direct<'a>(&self, org: OrgId, names: &'a [String]) -> Result<&'a [String], PolicyFailure> {
        if names.is_empty() {
            return Ok(names);
        }
        let scope = format!("policy_direct:{org}");
        match self.gate.runtime(FeatureId::ScopedPolicies, &scope) {
            RuntimeDecision::Allowed => Ok(names),
            RuntimeDecision::Skip => Ok(&[]),
            RuntimeDecision::Block => Err(PolicyFailure::LicenseRequired {
                feature: FeatureId::ScopedPolicies,
            }),
        }
    }

    /// The names the request's `policies` resolve to; a version named by id is laid over the
    /// production version of its name for this request.
    async fn requested(
        &self,
        book: &mut Book,
        org: OrgId,
        ctx: &ResolveCtx,
    ) -> Result<Vec<String>, PolicyFailure> {
        let mut names = Vec::new();
        for entry in &ctx.policy.requested {
            match parse_requested(entry) {
                RequestedPolicy::Named(name) => names.push(name),
                RequestedPolicy::Version(id) => {
                    if !ctx.policy.may_test {
                        return Err(PolicyFailure::TestForbidden);
                    }
                    let row = self.version(org, id).await?;
                    book.put(&row);
                    names.push(row.name.clone());
                }
            }
        }
        Ok(names)
    }

    async fn version(&self, org: OrgId, id: PolicyId) -> Result<Arc<PolicyRow>, PolicyFailure> {
        let row = self
            .drafts
            .try_get_with(id, async {
                match self.repo.version(id).await {
                    Ok(Some(row)) => Ok(Arc::new(row)),
                    Ok(None) => Err(PolicyFailure::UnknownPolicy),
                    Err(error) => {
                        tracing::error!(event = "policy_version_unreadable", %error);
                        Err(PolicyFailure::Unresolvable)
                    }
                }
            })
            .await
            .map_err(|failure| *failure)?;
        if row.owner_org.is_some_and(|owner| owner != org) {
            return Err(PolicyFailure::UnknownPolicy);
        }
        Ok(row)
    }

    fn select(
        &self,
        view: &Visible<'_>,
        book: &Book,
        ctx: &MatchCtx,
        (direct, requested): (&[String], &[String]),
    ) -> Result<ResolvedPolicies, PolicyFailure> {
        let conditions = Conditions {
            graph: &book.graph,
            ctx,
            cel: self.cel.as_ref(),
            memo: RefCell::default(),
            failure: Cell::new(None),
        };
        let attachments = view.attachments();
        let mut picked: Vec<(String, String)> =
            PolicyMatcher::select(&attachments, ctx, |name| conditions.holds(name))
                .into_iter()
                .map(|matched| (matched.attachment.policy, matched.via.0))
                .collect();
        for name in direct {
            if !book.graph.contains_key(name) {
                tracing::warn!(
                    event = "policy_direct_attachment_unknown",
                    policy = name.as_str(),
                    "a policy attached to an entity is not visible to the request's organization"
                );
            } else if conditions.holds(name) {
                picked.push((name.clone(), VIA_DIRECT.to_owned()));
            }
        }
        for name in requested {
            if !book.graph.contains_key(name) {
                return Err(PolicyFailure::UnknownPolicy);
            }
            if conditions.holds(name) {
                picked.push((name.clone(), VIA_REQUEST.to_owned()));
            }
        }
        conditions.settled()?;
        let mut seen = BTreeSet::new();
        picked.retain(|(name, _)| seen.insert(name.clone()));
        let policies = picked
            .into_iter()
            .map(|(name, via)| {
                let resolved = resolve_guardrails(&book.graph, &name, ctx, self.cel.as_ref())
                    .map_err(|_| PolicyFailure::Unresolvable)?;
                Ok(ResolvedPolicy {
                    pipeline: book.pipelines.get(&name).cloned(),
                    guardrails: resolved.guardrails.into_iter().collect(),
                    name,
                    via,
                })
            })
            .collect::<Result<_, PolicyFailure>>()?;
        Ok(ResolvedPolicies { policies })
    }
}
