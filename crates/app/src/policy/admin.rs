//! The management use cases of the policy engine (design §8.23.2): policies and their versions,
//! attachments, the impact estimate, and the policies attached directly to a team, project or
//! user. Every write is validated before it is stored, so that the request path never meets a
//! policy it cannot resolve. A row the caller cannot read is `NotFound`, exactly like one that does
//! not exist.

use std::collections::BTreeSet;

use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::ids::{EventId, OrgId, PolicyAttachmentId, PolicyId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::GatedConfig;
use litellm_domain::platform::limits::MAX_BOUND_POLICIES;
use litellm_domain::platform::policy::condition::NoCel;
use litellm_domain::platform::policy::condition::{ConditionInvalid, validate_condition};
use litellm_domain::platform::policy::inherit::{
    InheritanceGraph, PolicyNode, ensure_acyclic, resolve_chain, resolve_guardrails,
};
use litellm_domain::platform::policy::matcher::{Attachment, MatchCtx, PolicyMatcher};
use litellm_domain::platform::policy::pipeline::{
    Pipeline, PipelineInvalid, validate as validate_pipeline,
};
use litellm_domain::platform::policy::state::{IllegalTransition, PolicyStatus};
use litellm_domain::platform::policy::wire::{parse_condition, parse_pipeline, valid_policy_name};
use litellm_ports::clock::IdGen;
use litellm_ports::license::LicenseRepo;
use litellm_ports::platform::{
    AdminReach, DirectCounts, NewAttachment, NewPolicyVersion, PolicyAdminError, PolicyAdminRepo,
    PolicyBindingRepo,
};
use litellm_ports::tenancy::Actor;
use serde_json::Value;

use crate::admin::tenancy::audit_entry;
use crate::license::{Gate, GatedObject, LicenseError};
use crate::platform::admin_reach;

/// How many shapes of past requests an impact estimate reads.
pub const IMPACT_SHAPE_LIMIT: u32 = 10_000;
pub const IMPACT_MAX_DAYS: u32 = 90;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PolicyError {
    #[error("not found")]
    NotFound,
    #[error("not permitted")]
    Forbidden,
    #[error("{0}")]
    Invalid(&'static str),
    #[error("a guardrail the policy adds does not exist")]
    UnknownGuardrail { name: String },
    #[error("the policy inherits from itself")]
    InheritanceCycle,
    /// The policy reaches `MAX_INHERITANCE_DEPTH` parents up its chain.
    #[error("the inheritance chain is too deep")]
    InheritanceTooDeep,
    /// A validated policy inherits from a name that is neither validated with it nor a
    /// production policy its owner sees.
    #[error("the parent policy does not exist")]
    UnknownParent { name: String },
    /// A validated policy's pipeline runs a guardrail its `guardrails_add` does not name.
    #[error("a pipeline step runs a guardrail the policy does not add")]
    PipelineGuardrailNotAdded { name: String },
    #[error("{0}")]
    Condition(ConditionInvalid),
    #[error("{0}")]
    Pipeline(PipelineInvalid),
    #[error("{0}")]
    Transition(IllegalTransition),
    #[error("the policy is managed by the seed import")]
    SeedManaged,
    #[error("the policy has no production version")]
    PolicyMissing,
    #[error("the two versions are not versions of one policy")]
    NotComparable,
    #[error("only a draft can be edited")]
    NotDraft,
    #[error("a production version cannot be deleted")]
    ProductionDelete,
    #[error("the row changed since it was read")]
    VersionConflict,
    #[error("the feature {feature:?} needs a license")]
    LicenseRequired { feature: FeatureId },
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<PolicyAdminError> for PolicyError {
    fn from(error: PolicyAdminError) -> PolicyError {
        match error {
            PolicyAdminError::NotFound => PolicyError::NotFound,
            PolicyAdminError::VersionConflict => PolicyError::VersionConflict,
            PolicyAdminError::NotDraft => PolicyError::NotDraft,
            PolicyAdminError::Transition(illegal) => PolicyError::Transition(illegal),
            PolicyAdminError::ProductionDelete => PolicyError::ProductionDelete,
            PolicyAdminError::SeedManaged => PolicyError::SeedManaged,
            PolicyAdminError::Corrupt | PolicyAdminError::Db(_) => {
                tracing::error!(event = "policy_store_failed", detail = %error);
                PolicyError::Unavailable
            }
        }
    }
}

/// What a create writes.
#[derive(Debug, Clone, PartialEq)]
pub struct CreatePolicy {
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub inherit: Option<String>,
    pub description: Option<String>,
    pub add: Vec<String>,
    pub remove: Vec<String>,
    pub condition: Option<Value>,
    pub pipeline: Option<Value>,
}

/// The most policies one validation checks; more are refused, never cut.
pub const MAX_VALIDATED_POLICIES: usize = 100;

/// The most parents a policy chain may climb (the reference refuses a chain of 100 hops).
pub const MAX_INHERITANCE_DEPTH: usize = 100;

/// One policy of a validation, as a create would take it.
#[derive(Debug, Clone, PartialEq)]
pub struct PolicyCandidate {
    pub name: String,
    pub inherit: Option<String>,
    pub description: Option<String>,
    pub add: Vec<String>,
    pub remove: Vec<String>,
    pub condition: Option<Value>,
    pub pipeline: Option<Value>,
}

/// A blocking finding of a validation, about the policy `policy`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyFinding {
    pub policy: String,
    pub error: PolicyError,
}

/// A non-blocking finding of a validation, about the policy `policy`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyWarning {
    pub policy: String,
    pub message: String,
}

/// Everything a validation found: valid when `errors` is empty.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PolicyValidation {
    pub errors: Vec<PolicyFinding>,
    pub warnings: Vec<PolicyWarning>,
}

/// A stored version with what the write found worth saying: a removed guardrail that does not
/// exist is a warning, not an error.
#[derive(Debug, Clone, PartialEq)]
pub struct Saved {
    pub record: PolicyRecord,
    pub warnings: Vec<String>,
}

/// How many requests of a period an attachment would have applied to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Impact {
    pub requests: u64,
    pub shapes: u64,
    pub truncated: bool,
}

fn decision(actor: &Actor, action: Action, owner: Option<OrgId>) -> bool {
    let target = Target {
        org: owner,
        ..Target::default()
    };
    matches!(authorize(&actor.subject, &action, &target), Decision::Allow)
}

/// The organizations `actor` reads `resource` in, from the visible-scope SSOT
/// (`platform::admin_reach`): `Some(None)` reaches every organization (a platform reader),
/// `Some(Some)` only these, `None` nothing at all.
fn reach(actor: &Actor, resource: AdminResource) -> Option<Option<Vec<OrgId>>> {
    admin_reach(actor, resource).map(|reach| match reach {
        AdminReach::All => None,
        AdminReach::Orgs(orgs) => Some(orgs),
    })
}

fn node_of(record: &PolicyRecord) -> PolicyNode {
    PolicyNode {
        inherit: record.row.inherit.clone(),
        add: record.row.add.clone(),
        remove: record.row.remove.clone(),
        condition: None,
    }
}

/// Two versions of one policy and the fields in which they differ.
#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    pub left: PolicyRecord,
    pub right: PolicyRecord,
    pub changed: Vec<&'static str>,
}

/// What a version resolves to by inheritance, conditions aside: its guardrails and the chain it
/// inherits through, from the root down.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedVersion {
    pub guardrails: Vec<String>,
    pub chain: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StatusCounts {
    pub draft: u64,
    pub published: u64,
    pub production: u64,
}

/// How much of the policy engine is in use, for the callers it reaches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Overview {
    pub versions: StatusCounts,
    pub attachments: u64,
    pub global_attachments: u64,
    pub direct: DirectCounts,
}

pub struct PolicyAdmin<R, G> {
    repo: R,
    ids: G,
}

struct Parts<'a> {
    owner: Option<OrgId>,
    name: &'a str,
    inherit: Option<&'a str>,
    add: &'a [String],
    remove: &'a [String],
    condition: Option<&'a Value>,
    pipeline: Option<&'a Value>,
}

impl<'a> Parts<'a> {
    fn of(owner: Option<OrgId>, candidate: &'a PolicyCandidate) -> Parts<'a> {
        Parts {
            owner,
            name: &candidate.name,
            inherit: candidate.inherit.as_deref(),
            add: &candidate.add,
            remove: &candidate.remove,
            condition: candidate.condition.as_ref(),
            pipeline: candidate.pipeline.as_ref(),
        }
    }
}

/// The checks of a policy that need no store: its names, its condition and its pipeline. Returns
/// the parsed pipeline.
fn syntax(parts: &Parts<'_>) -> Result<Option<Pipeline>, PolicyError> {
    if !valid_policy_name(parts.name) {
        return Err(PolicyError::Invalid("the policy name is not valid"));
    }
    if parts
        .inherit
        .is_some_and(|parent| !valid_policy_name(parent))
    {
        return Err(PolicyError::Invalid("the parent policy name is not valid"));
    }
    if parts
        .add
        .iter()
        .chain(parts.remove)
        .any(|name| !valid_policy_name(name))
    {
        return Err(PolicyError::Invalid("a guardrail name is not valid"));
    }
    if let Some(value) = parts.condition {
        let condition = parse_condition(value)
            .map_err(|_| PolicyError::Invalid("the condition is malformed"))?;
        validate_condition(&condition).map_err(PolicyError::Condition)?;
    }
    parts
        .pipeline
        .map(|value| {
            let pipeline = parse_pipeline(value)
                .map_err(|_| PolicyError::Invalid("the pipeline is malformed"))?;
            validate_pipeline(&pipeline).map_err(PolicyError::Pipeline)?;
            Ok(pipeline)
        })
        .transpose()
}

/// How many parents `name` climbs through the graph, counting at most `MAX_INHERITANCE_DEPTH`
/// so a cycle cannot loop; a parent missing from the graph ends the chain.
fn parent_hops(graph: &InheritanceGraph, name: &str) -> usize {
    let mut hops = 0;
    let mut next = graph.get(name).and_then(|node| node.inherit.as_deref());
    while let Some(parent) = next.filter(|parent| graph.contains_key(*parent)) {
        hops += 1;
        if hops >= MAX_INHERITANCE_DEPTH {
            break;
        }
        next = graph.get(parent).and_then(|node| node.inherit.as_deref());
    }
    hops
}

impl<R: PolicyAdminRepo, G: IdGen> PolicyAdmin<R, G> {
    pub fn new(repo: R, ids: G) -> PolicyAdmin<R, G> {
        PolicyAdmin { repo, ids }
    }

    fn readable(actor: &Actor, record: &PolicyRecord) -> bool {
        decision(
            actor,
            Action::Read(AdminResource::Policies),
            record.row.owner_org,
        )
    }

    async fn load(&self, actor: &Actor, id: PolicyId) -> Result<PolicyRecord, PolicyError> {
        let record = self.repo.get(id).await?.ok_or(PolicyError::NotFound)?;
        if Self::readable(actor, &record) {
            Ok(record)
        } else {
            Err(PolicyError::NotFound)
        }
    }

    async fn load_for_write(
        &self,
        actor: &Actor,
        id: PolicyId,
    ) -> Result<PolicyRecord, PolicyError> {
        let record = self.load(actor, id).await?;
        if decision(
            actor,
            Action::Write(AdminResource::Policies),
            record.row.owner_org,
        ) {
            if record.managed_by_seed {
                return Err(PolicyError::SeedManaged);
            }
            Ok(record)
        } else {
            Err(PolicyError::Forbidden)
        }
    }

    pub async fn list(&self, actor: &Actor) -> Result<Vec<PolicyRecord>, PolicyError> {
        let Some(orgs) = reach(actor, AdminResource::Policies) else {
            return Ok(Vec::new());
        };
        let records = self.repo.list(orgs.as_deref()).await?;
        Ok(records
            .into_iter()
            .filter(|record| Self::readable(actor, record))
            .collect())
    }

    pub async fn get(&self, actor: &Actor, id: PolicyId) -> Result<PolicyRecord, PolicyError> {
        self.load(actor, id).await
    }

    /// The versions of the policy `id` belongs to, oldest first.
    pub async fn versions(
        &self,
        actor: &Actor,
        id: PolicyId,
    ) -> Result<Vec<PolicyRecord>, PolicyError> {
        let record = self.load(actor, id).await?;
        let owner = record.row.owner_org;
        let all = self
            .repo
            .list(Some(owner.as_slice()))
            .await?
            .into_iter()
            .filter(|other| other.row.owner_org == owner && other.row.name == record.row.name)
            .collect();
        Ok(all)
    }

    async fn graph(&self, owner: Option<OrgId>) -> Result<InheritanceGraph, PolicyError> {
        let visible = self.repo.list(Some(owner.as_slice())).await?;
        let mut graph = InheritanceGraph::new();
        for record in visible
            .iter()
            .filter(|record| record.row.status == PolicyStatus::Production)
        {
            graph.insert(record.row.name.clone(), node_of(record));
        }
        Ok(graph)
    }

    /// Checks everything a stored policy must satisfy, and returns the warnings of a removal of a
    /// guardrail that does not exist. The first finding refuses.
    async fn validate(&self, parts: Parts<'_>) -> Result<Vec<String>, PolicyError> {
        let pipeline = syntax(&parts)?;
        let graph = match parts.inherit {
            Some(parent) => {
                let mut graph = self.graph(parts.owner).await?;
                graph.insert(
                    parts.name.to_owned(),
                    PolicyNode {
                        inherit: Some(parent.to_owned()),
                        ..PolicyNode::default()
                    },
                );
                graph
            }
            None => InheritanceGraph::new(),
        };
        let (errors, warnings) = self.semantic(&parts, pipeline.as_ref(), &graph).await?;
        match errors.into_iter().next() {
            Some(first) => Err(first),
            None => Ok(warnings),
        }
    }

    /// The checks of a policy against the store, every finding collected in the order a create
    /// meets them: an inheritance cycle through `graph` (which holds the policy), each added
    /// guardrail that does not exist, each pipeline step's guardrail that does not exist. A removed
    /// guardrail that does not exist is a warning. Only a store failure is the error.
    async fn semantic(
        &self,
        parts: &Parts<'_>,
        pipeline: Option<&Pipeline>,
        graph: &InheritanceGraph,
    ) -> Result<(Vec<PolicyError>, Vec<String>), PolicyError> {
        let mut errors = Vec::new();
        if parts.inherit.is_some() {
            if ensure_acyclic(graph, parts.name).is_err() {
                errors.push(PolicyError::InheritanceCycle);
            } else if parent_hops(graph, parts.name) >= MAX_INHERITANCE_DEPTH {
                errors.push(PolicyError::InheritanceTooDeep);
            }
        }
        for name in parts.add {
            if !self.repo.guardrail_exists(parts.owner, name).await? {
                errors.push(PolicyError::UnknownGuardrail { name: name.clone() });
            }
        }
        let mut warnings = Vec::new();
        for name in parts.remove {
            if !self.repo.guardrail_exists(parts.owner, name).await? {
                warnings.push(format!("the removed guardrail `{name}` does not exist"));
            }
        }
        for step in pipeline.map_or(&[][..], |pipeline| pipeline.steps.as_slice()) {
            if !self
                .repo
                .guardrail_exists(parts.owner, &step.guardrail)
                .await?
            {
                errors.push(PolicyError::UnknownGuardrail {
                    name: step.guardrail.clone(),
                });
            }
        }
        Ok((errors, warnings))
    }

    /// Every check a create of `request` runs, in its order, before anything is stored: the
    /// warnings the create gives, or its refusal. A caller that may not write the policy is
    /// `Forbidden`.
    async fn validate_create(
        &self,
        actor: &Actor,
        request: &CreatePolicy,
    ) -> Result<Vec<String>, PolicyError> {
        if !decision(
            actor,
            Action::Write(AdminResource::Policies),
            request.owner_org,
        ) {
            return Err(PolicyError::Forbidden);
        }
        let existing = self.repo.list(Some(request.owner_org.as_slice())).await?;
        if existing.iter().any(|other| {
            other.row.owner_org == request.owner_org
                && other.row.name == request.name
                && other.managed_by_seed
        }) {
            return Err(PolicyError::SeedManaged);
        }
        self.validate(Parts {
            owner: request.owner_org,
            name: &request.name,
            inherit: request.inherit.as_deref(),
            add: &request.add,
            remove: &request.remove,
            condition: request.condition.as_ref(),
            pipeline: request.pipeline.as_ref(),
        })
        .await
    }

    /// The legacy `/policy/validate` (reference `PolicyValidator.validate_policy_config`): checks a
    /// set of policies of one owner together, stores nothing, and collects every finding instead
    /// of stopping at the first. A policy that fails the store-free checks of a create ends the
    /// validation after that pass, as a parse failure does in the reference. Then, per policy: a
    /// seed-managed name, a parent that is neither in the set nor a production policy the owner
    /// sees, a pipeline step whose guardrail the policy does not add, and the store checks of a
    /// create, with the inheritance cycle judged over the stored policies and the whole set. The
    /// caller must be able to write policies of the owner; 1 to `MAX_VALIDATED_POLICIES` policies
    /// with distinct names, otherwise the request is refused.
    pub async fn validate_policies(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
        candidates: &[PolicyCandidate],
    ) -> Result<PolicyValidation, PolicyError> {
        if candidates.is_empty() || candidates.len() > MAX_VALIDATED_POLICIES {
            return Err(PolicyError::Invalid("a validation names 1 to 100 policies"));
        }
        let names: BTreeSet<&str> = candidates.iter().map(|c| c.name.as_str()).collect();
        if names.len() != candidates.len() {
            return Err(PolicyError::Invalid("a validation names each policy once"));
        }
        if !decision(actor, Action::Write(AdminResource::Policies), owner) {
            return Err(PolicyError::Forbidden);
        }
        let mut found = PolicyValidation::default();
        let mut pipelines = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            match syntax(&Parts::of(owner, candidate)) {
                Ok(pipeline) => pipelines.push(pipeline),
                Err(error) => found.errors.push(PolicyFinding {
                    policy: candidate.name.clone(),
                    error,
                }),
            }
        }
        if !found.errors.is_empty() {
            return Ok(found);
        }
        let existing = self.repo.list(Some(owner.as_slice())).await?;
        let mut graph = self.graph(owner).await?;
        for candidate in candidates {
            graph.insert(
                candidate.name.clone(),
                PolicyNode {
                    inherit: candidate.inherit.clone(),
                    ..PolicyNode::default()
                },
            );
        }
        for (candidate, pipeline) in candidates.iter().zip(&pipelines) {
            let policy = || candidate.name.clone();
            let mut errors = Vec::new();
            if existing.iter().any(|other| {
                other.row.owner_org == owner
                    && other.row.name == candidate.name
                    && other.managed_by_seed
            }) {
                errors.push(PolicyError::SeedManaged);
            }
            if let Some(parent) = candidate
                .inherit
                .as_ref()
                .filter(|parent| !graph.contains_key(*parent))
            {
                errors.push(PolicyError::UnknownParent {
                    name: parent.clone(),
                });
            }
            for step in pipeline.iter().flat_map(|pipeline| &pipeline.steps) {
                if !candidate.add.contains(&step.guardrail) {
                    errors.push(PolicyError::PipelineGuardrailNotAdded {
                        name: step.guardrail.clone(),
                    });
                }
            }
            let (stored, warnings) = self
                .semantic(&Parts::of(owner, candidate), pipeline.as_ref(), &graph)
                .await?;
            errors.extend(stored);
            found
                .errors
                .extend(errors.into_iter().map(|error| PolicyFinding {
                    policy: policy(),
                    error,
                }));
            found
                .warnings
                .extend(warnings.into_iter().map(|message| PolicyWarning {
                    policy: policy(),
                    message,
                }));
        }
        Ok(found)
    }

    pub async fn create(&self, actor: &Actor, request: CreatePolicy) -> Result<Saved, PolicyError> {
        let warnings = self.validate_create(actor, &request).await?;
        let new = NewPolicyVersion {
            id: PolicyId::new(self.ids.ulid()),
            owner_org: request.owner_org,
            name: request.name,
            inherit: request.inherit,
            description: request.description,
            add: request.add,
            remove: request.remove,
            condition: request.condition,
            pipeline: request.pipeline,
        };
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        let record = self.repo.create_version(&audit, &new).await?;
        Ok(Saved { record, warnings })
    }

    pub async fn patch(
        &self,
        actor: &Actor,
        id: PolicyId,
        expected: u64,
        change: DraftChange,
    ) -> Result<Saved, PolicyError> {
        let current = self.load_for_write(actor, id).await?;
        let inherit = change
            .inherit
            .clone()
            .unwrap_or_else(|| current.row.inherit.clone());
        let add = change
            .add
            .clone()
            .unwrap_or_else(|| current.row.add.clone());
        let remove = change
            .remove
            .clone()
            .unwrap_or_else(|| current.row.remove.clone());
        let condition = change
            .condition
            .clone()
            .unwrap_or_else(|| current.condition.clone());
        let pipeline = change
            .pipeline
            .clone()
            .unwrap_or_else(|| current.pipeline.clone());
        let warnings = self
            .validate(Parts {
                owner: current.row.owner_org,
                name: &current.row.name,
                inherit: inherit.as_deref(),
                add: &add,
                remove: &remove,
                condition: condition.as_ref(),
                pipeline: pipeline.as_ref(),
            })
            .await?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        let record = self
            .repo
            .update_draft(&audit, id, expected, &change)
            .await?;
        Ok(Saved { record, warnings })
    }

    /// Moves a version along the status machine; a promotion to production demotes the version
    /// that was in production, in the same transaction.
    pub async fn set_status(
        &self,
        actor: &Actor,
        id: PolicyId,
        expected: u64,
        to: PolicyStatus,
    ) -> Result<PolicyRecord, PolicyError> {
        self.load_for_write(actor, id).await?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.set_status(&audit, id, expected, to).await?)
    }

    pub async fn delete(&self, actor: &Actor, id: PolicyId) -> Result<(), PolicyError> {
        self.load_for_write(actor, id).await?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.delete(&audit, id).await?)
    }

    /// Deletes every version of the policy `id` belongs to, under the rules of a one-version
    /// delete: the caller must be able to write `id`, and none of the versions may be in
    /// production. Returns how many versions went.
    pub async fn delete_versions(&self, actor: &Actor, id: PolicyId) -> Result<u32, PolicyError> {
        self.load_for_write(actor, id).await?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.delete_versions(&audit, id).await?)
    }

    /// How two versions of one policy differ.
    pub async fn compare(
        &self,
        actor: &Actor,
        left: PolicyId,
        right: PolicyId,
    ) -> Result<Comparison, PolicyError> {
        let (left, right) = (
            self.load(actor, left).await?,
            self.load(actor, right).await?,
        );
        if left.row.owner_org != right.row.owner_org || left.row.name != right.row.name {
            return Err(PolicyError::NotComparable);
        }
        let differs = [
            ("inherit", left.row.inherit != right.row.inherit),
            ("description", left.description != right.description),
            ("guardrails_add", left.row.add != right.row.add),
            ("guardrails_remove", left.row.remove != right.row.remove),
            ("condition", left.condition != right.condition),
            ("pipeline", left.pipeline != right.pipeline),
        ];
        let changed = differs
            .into_iter()
            .filter_map(|(field, differs)| differs.then_some(field))
            .collect();
        Ok(Comparison {
            left,
            right,
            changed,
        })
    }

    /// The guardrails `id` resolves to through its inheritance, with the production versions of
    /// its parents.
    pub async fn resolved_guardrails(
        &self,
        actor: &Actor,
        id: PolicyId,
    ) -> Result<ResolvedVersion, PolicyError> {
        let record = self.load(actor, id).await?;
        let mut graph = self.graph(record.row.owner_org).await?;
        graph.insert(record.row.name.clone(), node_of(&record));
        let chain = resolve_chain(&graph, &record.row.name);
        let resolved = resolve_guardrails(&graph, &record.row.name, &MatchCtx::default(), &NoCel)
            .map_err(|_| PolicyError::Unavailable)?;
        Ok(ResolvedVersion {
            guardrails: resolved.guardrails.into_iter().collect(),
            chain,
        })
    }

    /// Counts of versions, attachments and direct attachments in the organizations the caller
    /// reaches.
    pub async fn overview(&self, actor: &Actor) -> Result<Overview, PolicyError> {
        // The direct counts are read per organization with no per-row check, so a caller with no
        // policy reach is refused rather than counted.
        let orgs = reach(actor, AdminResource::Policies).ok_or(PolicyError::Forbidden)?;
        let versions = self
            .repo
            .list(orgs.as_deref())
            .await?
            .into_iter()
            .filter(|record| Self::readable(actor, record))
            .fold(StatusCounts::default(), |mut counts, record| {
                match record.row.status {
                    PolicyStatus::Draft => counts.draft += 1,
                    PolicyStatus::Published => counts.published += 1,
                    PolicyStatus::Production => counts.production += 1,
                }
                counts
            });
        let attachments = self.attachments(actor).await?;
        let direct = self.repo.direct_counts(orgs.as_deref()).await?;
        Ok(Overview {
            versions,
            attachments: u64::try_from(attachments.len()).unwrap_or(u64::MAX),
            global_attachments: u64::try_from(
                attachments.iter().filter(|row| row.row.global).count(),
            )
            .unwrap_or(u64::MAX),
            direct,
        })
    }

    pub async fn attachments(&self, actor: &Actor) -> Result<Vec<AttachmentRecord>, PolicyError> {
        let Some(orgs) = reach(actor, AdminResource::PolicyAttachments) else {
            return Ok(Vec::new());
        };
        let rows = self.repo.attachments(orgs.as_deref()).await?;
        Ok(rows
            .into_iter()
            .filter(|row| {
                decision(
                    actor,
                    Action::Read(AdminResource::PolicyAttachments),
                    row.row.owner_org,
                )
            })
            .collect())
    }

    async fn load_attachment(
        &self,
        actor: &Actor,
        id: PolicyAttachmentId,
        action: Action,
    ) -> Result<AttachmentRecord, PolicyError> {
        let record = self
            .repo
            .attachment(id)
            .await?
            .ok_or(PolicyError::NotFound)?;
        let read = Action::Read(AdminResource::PolicyAttachments);
        if !decision(actor, read, record.row.owner_org) {
            return Err(PolicyError::NotFound);
        }
        if decision(actor, action, record.row.owner_org) {
            Ok(record)
        } else {
            Err(PolicyError::Forbidden)
        }
    }

    pub async fn attachment(
        &self,
        actor: &Actor,
        id: PolicyAttachmentId,
    ) -> Result<AttachmentRecord, PolicyError> {
        self.load_attachment(actor, id, Action::Read(AdminResource::PolicyAttachments))
            .await
    }

    fn check_attachment(row: &PolicyAttachmentRow) -> Result<(), PolicyError> {
        if !valid_policy_name(&row.policy) {
            return Err(PolicyError::Invalid("the policy name is not valid"));
        }
        if row.owner_org.is_some() && !row.scope_orgs.is_empty() {
            return Err(PolicyError::Invalid(
                "an organization's attachment cannot name other organizations",
            ));
        }
        Ok(())
    }

    /// The policy an attachment names must have a production version its owner can see: its own,
    /// or a gateway-wide one (attachments resolve against production versions).
    async fn require_production(&self, row: &PolicyAttachmentRow) -> Result<(), PolicyError> {
        let visible = self.repo.list(Some(row.owner_org.as_slice())).await?;
        let found = visible.iter().any(|record| {
            record.row.status == PolicyStatus::Production
                && record.row.name == row.policy
                && (record.row.owner_org.is_none() || record.row.owner_org == row.owner_org)
        });
        if found {
            Ok(())
        } else {
            Err(PolicyError::PolicyMissing)
        }
    }

    pub async fn create_attachment(
        &self,
        actor: &Actor,
        row: PolicyAttachmentRow,
    ) -> Result<AttachmentRecord, PolicyError> {
        if !decision(
            actor,
            Action::Write(AdminResource::PolicyAttachments),
            row.owner_org,
        ) {
            return Err(PolicyError::Forbidden);
        }
        Self::check_attachment(&row)?;
        self.require_production(&row).await?;
        let new = NewAttachment {
            id: PolicyAttachmentId::new(self.ids.ulid()),
            row,
        };
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.create_attachment(&audit, &new).await?)
    }

    pub async fn update_attachment(
        &self,
        actor: &Actor,
        id: PolicyAttachmentId,
        expected: u64,
        row: PolicyAttachmentRow,
    ) -> Result<AttachmentRecord, PolicyError> {
        let current = self
            .load_attachment(actor, id, Action::Write(AdminResource::PolicyAttachments))
            .await?;
        let row = PolicyAttachmentRow {
            owner_org: current.row.owner_org,
            ..row
        };
        Self::check_attachment(&row)?;
        self.require_production(&row).await?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self
            .repo
            .update_attachment(&audit, id, expected, &row)
            .await?)
    }

    pub async fn delete_attachment(
        &self,
        actor: &Actor,
        id: PolicyAttachmentId,
    ) -> Result<(), PolicyError> {
        self.load_attachment(actor, id, Action::Write(AdminResource::PolicyAttachments))
            .await?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.delete_attachment(&audit, id).await?)
    }

    /// The requests of the last `days` days that `row` would have applied to. Only the requests
    /// of organizations the caller reaches are counted, and an organization's attachment counts
    /// only that organization's.
    pub async fn estimate_impact(
        &self,
        actor: &Actor,
        row: &PolicyAttachmentRow,
        days: u32,
    ) -> Result<Impact, PolicyError> {
        if days == 0 || days > IMPACT_MAX_DAYS {
            return Err(PolicyError::Invalid("`days` is out of range"));
        }
        Self::check_attachment(row)?;
        let read = Action::Read(AdminResource::PolicyAttachments);
        if !decision(actor, read, row.owner_org) {
            return Err(PolicyError::Forbidden);
        }
        let reached = reach(actor, AdminResource::PolicyAttachments).unwrap_or(Some(Vec::new()));
        let orgs: Option<Vec<OrgId>> = match (row.owner_org, reached) {
            (Some(owner), _) => Some(vec![owner]),
            (None, reached) => reached,
        };
        let shapes = self
            .repo
            .request_shapes(orgs.as_deref(), days, IMPACT_SHAPE_LIMIT + 1)
            .await?;
        let truncated = shapes.len() > usize::try_from(IMPACT_SHAPE_LIMIT).unwrap_or(usize::MAX);
        let attachment = Attachment {
            policy: row.policy.clone(),
            global: row.global,
            teams: row.teams.clone(),
            keys: row.keys.clone(),
            models: row.models.clone(),
            tags: row.tags.clone(),
            priority: row.priority,
            is_default: row.is_default,
        };
        let applies = |shape: &litellm_ports::platform::RequestShape| {
            let listed = row.scope_orgs.is_empty() || row.scope_orgs.contains(&shape.org);
            listed
                && PolicyMatcher::matches(
                    &attachment,
                    &MatchCtx {
                        team_alias: Some(shape.team_alias.clone()),
                        team_id: Some(shape.team_id.to_string()),
                        key_alias: shape.key_alias.clone(),
                        key_id: shape.key_id.map(|id| id.to_string()),
                        model: shape.model.clone(),
                        tags: shape.tags.clone(),
                        ..MatchCtx::default()
                    },
                )
                .is_some()
        };
        let counted: Vec<_> = shapes.iter().filter(|shape| applies(shape)).collect();
        Ok(Impact {
            requests: counted.iter().map(|shape| shape.requests).sum(),
            shapes: u64::try_from(counted.len()).unwrap_or(u64::MAX),
            truncated,
        })
    }
}

/// The policies attached directly to a team, project or user: who may change them, what the license
/// gate says, and what the audit holds (hashes only).
pub struct PolicyBindings<R, L, G> {
    repo: R,
    gate: Gate<L, G>,
    ids: G,
}

impl<R, L, G> PolicyBindings<R, L, G>
where
    R: PolicyBindingRepo,
    L: LicenseRepo + 'static,
    G: IdGen + 'static,
{
    pub fn new(repo: R, gate: Gate<L, G>, ids: G) -> PolicyBindings<R, L, G> {
        PolicyBindings { repo, gate, ids }
    }

    fn resource(holder: PolicyHolder) -> AdminResource {
        match holder {
            PolicyHolder::Team(_) | PolicyHolder::Project(_) => AdminResource::Teams,
            PolicyHolder::User(_) => AdminResource::Users,
        }
    }

    fn target(
        holder: PolicyHolder,
        org: Option<OrgId>,
        team: Option<litellm_domain::ids::TeamId>,
    ) -> Target {
        Target {
            org,
            team,
            owner_user: match holder {
                PolicyHolder::User(user) => Some(user),
                PolicyHolder::Team(_) | PolicyHolder::Project(_) => None,
            },
            ..Target::default()
        }
    }

    async fn load(
        &self,
        actor: &Actor,
        holder: PolicyHolder,
    ) -> Result<(litellm_ports::platform::HolderBinding, Target), PolicyError> {
        let binding = self
            .repo
            .binding(holder)
            .await?
            .ok_or(PolicyError::NotFound)?;
        let target = Self::target(holder, binding.org, binding.team);
        let read = Action::Read(Self::resource(holder));
        if !matches!(authorize(&actor.subject, &read, &target), Decision::Allow) {
            return Err(PolicyError::NotFound);
        }
        Ok((binding, target))
    }

    pub async fn get(
        &self,
        actor: &Actor,
        holder: PolicyHolder,
    ) -> Result<Vec<String>, PolicyError> {
        Ok(self.load(actor, holder).await?.0.policies)
    }

    /// Replaces the policies attached to `holder`. Attaching the first policies or listing more
    /// than before needs the `scoped_policies` license; narrowing and clearing never do.
    pub async fn set(
        &self,
        actor: &Actor,
        holder: PolicyHolder,
        names: Vec<String>,
    ) -> Result<(), PolicyError> {
        let (current, target) = self.load(actor, holder).await?;
        let write = Action::Write(Self::resource(holder));
        if !matches!(authorize(&actor.subject, &write, &target), Decision::Allow) {
            return Err(PolicyError::Forbidden);
        }
        let mut names = names;
        names.sort();
        names.dedup();
        if names.len() > MAX_BOUND_POLICIES || names.iter().any(|name| !valid_policy_name(name)) {
            return Err(PolicyError::Invalid(
                "a policy name is not valid, or too many are listed",
            ));
        }
        let as_config = |list: &[String]| {
            (!list.is_empty()).then(|| GatedConfig::Names(list.iter().cloned().collect()))
        };
        let (kind, id) = match holder {
            PolicyHolder::Team(id) => ("team", id.to_string()),
            PolicyHolder::Project(id) => ("project", id.to_string()),
            PolicyHolder::User(id) => ("user", id.to_string()),
        };
        let object = GatedObject {
            kind,
            id,
            org: current.org,
        };
        self.gate
            .check_write(
                actor,
                FeatureId::ScopedPolicies,
                as_config(&current.policies).as_ref(),
                as_config(&names).as_ref(),
                &object,
            )
            .await
            .map_err(|error| match error {
                LicenseError::LicenseRequired { feature } => {
                    PolicyError::LicenseRequired { feature }
                }
                other => {
                    tracing::error!(event = "policy_binding_gate_failed", detail = %other);
                    PolicyError::Unavailable
                }
            })?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self
            .repo
            .set_binding(&audit, holder, &current.policies, &names)
            .await?)
    }
}

pub use litellm_ports::config::PolicyAttachmentRow;
pub use litellm_ports::platform::{AttachmentRecord, DraftChange, PolicyHolder, PolicyRecord};

/// What the HTTP edge of the policy engine calls, behind one trait so that a route group holds one
/// service type.
pub trait PolicyFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
    ) -> impl std::future::Future<Output = Result<Vec<PolicyRecord>, PolicyError>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: PolicyId,
    ) -> impl std::future::Future<Output = Result<PolicyRecord, PolicyError>> + Send;

    fn versions(
        &self,
        actor: &Actor,
        id: PolicyId,
    ) -> impl std::future::Future<Output = Result<Vec<PolicyRecord>, PolicyError>> + Send;

    fn create(
        &self,
        actor: &Actor,
        request: CreatePolicy,
    ) -> impl std::future::Future<Output = Result<Saved, PolicyError>> + Send;

    fn validate_policies(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
        candidates: &[PolicyCandidate],
    ) -> impl std::future::Future<Output = Result<PolicyValidation, PolicyError>> + Send;

    fn patch(
        &self,
        actor: &Actor,
        id: PolicyId,
        expected: u64,
        change: DraftChange,
    ) -> impl std::future::Future<Output = Result<Saved, PolicyError>> + Send;

    fn set_status(
        &self,
        actor: &Actor,
        id: PolicyId,
        expected: u64,
        to: PolicyStatus,
    ) -> impl std::future::Future<Output = Result<PolicyRecord, PolicyError>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: PolicyId,
    ) -> impl std::future::Future<Output = Result<(), PolicyError>> + Send;

    fn delete_versions(
        &self,
        actor: &Actor,
        id: PolicyId,
    ) -> impl std::future::Future<Output = Result<u32, PolicyError>> + Send;

    fn attachments(
        &self,
        actor: &Actor,
    ) -> impl std::future::Future<Output = Result<Vec<AttachmentRecord>, PolicyError>> + Send;

    fn attachment(
        &self,
        actor: &Actor,
        id: PolicyAttachmentId,
    ) -> impl std::future::Future<Output = Result<AttachmentRecord, PolicyError>> + Send;

    fn create_attachment(
        &self,
        actor: &Actor,
        row: PolicyAttachmentRow,
    ) -> impl std::future::Future<Output = Result<AttachmentRecord, PolicyError>> + Send;

    fn update_attachment(
        &self,
        actor: &Actor,
        id: PolicyAttachmentId,
        expected: u64,
        row: PolicyAttachmentRow,
    ) -> impl std::future::Future<Output = Result<AttachmentRecord, PolicyError>> + Send;

    fn delete_attachment(
        &self,
        actor: &Actor,
        id: PolicyAttachmentId,
    ) -> impl std::future::Future<Output = Result<(), PolicyError>> + Send;

    fn estimate_impact(
        &self,
        actor: &Actor,
        row: &PolicyAttachmentRow,
        days: u32,
    ) -> impl std::future::Future<Output = Result<Impact, PolicyError>> + Send;

    fn compare(
        &self,
        actor: &Actor,
        left: PolicyId,
        right: PolicyId,
    ) -> impl std::future::Future<Output = Result<Comparison, PolicyError>> + Send;

    fn resolved_guardrails(
        &self,
        actor: &Actor,
        id: PolicyId,
    ) -> impl std::future::Future<Output = Result<ResolvedVersion, PolicyError>> + Send;

    fn overview(
        &self,
        actor: &Actor,
    ) -> impl std::future::Future<Output = Result<Overview, PolicyError>> + Send;
}

impl<R, G> PolicyFlows for PolicyAdmin<R, G>
where
    R: PolicyAdminRepo + 'static,
    G: IdGen + Send + Sync + 'static,
{
    async fn list(&self, actor: &Actor) -> Result<Vec<PolicyRecord>, PolicyError> {
        PolicyAdmin::list(self, actor).await
    }

    async fn get(&self, actor: &Actor, id: PolicyId) -> Result<PolicyRecord, PolicyError> {
        PolicyAdmin::get(self, actor, id).await
    }

    async fn versions(
        &self,
        actor: &Actor,
        id: PolicyId,
    ) -> Result<Vec<PolicyRecord>, PolicyError> {
        PolicyAdmin::versions(self, actor, id).await
    }

    async fn create(&self, actor: &Actor, request: CreatePolicy) -> Result<Saved, PolicyError> {
        PolicyAdmin::create(self, actor, request).await
    }

    async fn validate_policies(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
        candidates: &[PolicyCandidate],
    ) -> Result<PolicyValidation, PolicyError> {
        PolicyAdmin::validate_policies(self, actor, owner, candidates).await
    }

    async fn patch(
        &self,
        actor: &Actor,
        id: PolicyId,
        expected: u64,
        change: DraftChange,
    ) -> Result<Saved, PolicyError> {
        PolicyAdmin::patch(self, actor, id, expected, change).await
    }

    async fn set_status(
        &self,
        actor: &Actor,
        id: PolicyId,
        expected: u64,
        to: PolicyStatus,
    ) -> Result<PolicyRecord, PolicyError> {
        PolicyAdmin::set_status(self, actor, id, expected, to).await
    }

    async fn delete(&self, actor: &Actor, id: PolicyId) -> Result<(), PolicyError> {
        PolicyAdmin::delete(self, actor, id).await
    }

    async fn delete_versions(&self, actor: &Actor, id: PolicyId) -> Result<u32, PolicyError> {
        PolicyAdmin::delete_versions(self, actor, id).await
    }

    async fn attachments(&self, actor: &Actor) -> Result<Vec<AttachmentRecord>, PolicyError> {
        PolicyAdmin::attachments(self, actor).await
    }

    async fn attachment(
        &self,
        actor: &Actor,
        id: PolicyAttachmentId,
    ) -> Result<AttachmentRecord, PolicyError> {
        PolicyAdmin::attachment(self, actor, id).await
    }

    async fn create_attachment(
        &self,
        actor: &Actor,
        row: PolicyAttachmentRow,
    ) -> Result<AttachmentRecord, PolicyError> {
        PolicyAdmin::create_attachment(self, actor, row).await
    }

    async fn update_attachment(
        &self,
        actor: &Actor,
        id: PolicyAttachmentId,
        expected: u64,
        row: PolicyAttachmentRow,
    ) -> Result<AttachmentRecord, PolicyError> {
        PolicyAdmin::update_attachment(self, actor, id, expected, row).await
    }

    async fn delete_attachment(
        &self,
        actor: &Actor,
        id: PolicyAttachmentId,
    ) -> Result<(), PolicyError> {
        PolicyAdmin::delete_attachment(self, actor, id).await
    }

    async fn estimate_impact(
        &self,
        actor: &Actor,
        row: &PolicyAttachmentRow,
        days: u32,
    ) -> Result<Impact, PolicyError> {
        PolicyAdmin::estimate_impact(self, actor, row, days).await
    }

    async fn compare(
        &self,
        actor: &Actor,
        left: PolicyId,
        right: PolicyId,
    ) -> Result<Comparison, PolicyError> {
        PolicyAdmin::compare(self, actor, left, right).await
    }

    async fn resolved_guardrails(
        &self,
        actor: &Actor,
        id: PolicyId,
    ) -> Result<ResolvedVersion, PolicyError> {
        PolicyAdmin::resolved_guardrails(self, actor, id).await
    }

    async fn overview(&self, actor: &Actor) -> Result<Overview, PolicyError> {
        PolicyAdmin::overview(self, actor).await
    }
}

/// The policies attached directly to a team, project or user, as the HTTP edge calls them.
pub trait PolicyBindingFlows: Send + Sync + 'static {
    fn get(
        &self,
        actor: &Actor,
        holder: PolicyHolder,
    ) -> impl std::future::Future<Output = Result<Vec<String>, PolicyError>> + Send;

    fn set(
        &self,
        actor: &Actor,
        holder: PolicyHolder,
        names: Vec<String>,
    ) -> impl std::future::Future<Output = Result<(), PolicyError>> + Send;
}

impl<R, L, G> PolicyBindingFlows for PolicyBindings<R, L, G>
where
    R: PolicyBindingRepo + 'static,
    L: LicenseRepo + 'static,
    G: IdGen + Send + Sync + 'static,
{
    async fn get(&self, actor: &Actor, holder: PolicyHolder) -> Result<Vec<String>, PolicyError> {
        PolicyBindings::get(self, actor, holder).await
    }

    async fn set(
        &self,
        actor: &Actor,
        holder: PolicyHolder,
        names: Vec<String>,
    ) -> Result<(), PolicyError> {
        PolicyBindings::set(self, actor, holder, names).await
    }
}
