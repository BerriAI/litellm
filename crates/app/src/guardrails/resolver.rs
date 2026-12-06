//! Mount resolution (§8.20.3, D21, D34): turns the guardrail rows of the configuration snapshot
//! and the facts of one request into the frozen set of guardrails that run. Everything it reads
//! is already in memory, so a request costs no database round trip. The pure parts (merge,
//! opt-out, order, modification permission) are `domain::guardrails::mounts`, which a preview
//! calls with the same inputs.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::mounts::{
    FrozenGuardrailSet, InstanceStatus, ModifyForbidden, MountCandidate, MountCandidates,
    MountSource, RequestGuardrailFields, RequestedGuardrail, ResolveOptions, TeamGuardrailFlags,
    may_modify, resolve,
};
use litellm_domain::ids::{DeploymentId, EventId, GuardrailId, OrgId, TeamId};
use litellm_domain::integrations::consent::{DataCategory, declared_categories};
use litellm_domain::license::feature::FeatureId;
use litellm_ports::audit::{AuditEntry, AuditSink};
use litellm_ports::clock::RandomDraw;
use litellm_ports::config::{GuardrailConfigRow, GuardrailConfigs, MountScope};
use litellm_ports::guardrail::{
    PipelinePlan, PolicyAttachment, PolicyFailure, PolicySource, ResolveCtx,
};
use litellm_ports::tenancy::AuditActorKind;
use serde_json::{Map, Value};

use crate::config::{Snapshot, SnapshotHandle};
use crate::guardrails::stream::StreamGuardError;
use crate::guardrails::view::GuardrailProtocolUnsupported;
use crate::license::{RuntimeDecision, RuntimeGate};

/// Why a request cannot be bound to its guardrails. No variant carries request content or
/// configuration values.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GuardrailBindError {
    #[error("feature `{}` requires a license", feature.id())]
    LicenseRequired { feature: FeatureId },
    #[error(transparent)]
    ModificationForbidden(#[from] ModifyForbidden),
    #[error("no such guardrail `{name}`")]
    UnknownGuardrail { name: String },
    #[error("guardrail `{guardrail}` does not allow overriding `{key}` from a request")]
    NotOverridable { guardrail: String, key: String },
    #[error("guardrail {guardrail} names the unregistered driver `{driver}`")]
    UnknownDriver {
        guardrail: GuardrailId,
        driver: String,
    },
    #[error(
        "a platform-enforced guardrail needs your organization's consent before requests can be served"
    )]
    EnforcedConsentRequired,
    #[error("guardrail {guardrail} has a configuration that cannot be bound")]
    InvalidInstance { guardrail: GuardrailId },
    #[error(transparent)]
    ProtocolUnsupported(#[from] GuardrailProtocolUnsupported),
    #[error(transparent)]
    StreamUnsupported(#[from] StreamGuardError),
    #[error(transparent)]
    Policy(PolicyFailure),
}

impl GuardrailBindError {
    pub fn status(&self) -> u16 {
        match self {
            GuardrailBindError::LicenseRequired { .. }
            | GuardrailBindError::EnforcedConsentRequired => 403,
            GuardrailBindError::ModificationForbidden(_) => ModifyForbidden::STATUS,
            GuardrailBindError::UnknownGuardrail { .. }
            | GuardrailBindError::NotOverridable { .. } => 400,
            GuardrailBindError::UnknownDriver { .. }
            | GuardrailBindError::InvalidInstance { .. } => 503,
            GuardrailBindError::ProtocolUnsupported(_) => GuardrailProtocolUnsupported::STATUS,
            GuardrailBindError::StreamUnsupported(_) => StreamGuardError::STATUS,
            GuardrailBindError::Policy(failure) => match failure {
                PolicyFailure::Unresolvable => 503,
                PolicyFailure::UnknownPolicy => 400,
                PolicyFailure::TestForbidden | PolicyFailure::LicenseRequired { .. } => 403,
            },
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            GuardrailBindError::LicenseRequired { .. } => "license_required",
            GuardrailBindError::EnforcedConsentRequired => "guardrail_consent_required",
            GuardrailBindError::ModificationForbidden(_) => ModifyForbidden::CODE,
            GuardrailBindError::UnknownGuardrail { .. } => "unknown_guardrail",
            GuardrailBindError::NotOverridable { .. } => "guardrail_param_not_overridable",
            GuardrailBindError::UnknownDriver { .. }
            | GuardrailBindError::InvalidInstance { .. } => "guardrail_unavailable",
            GuardrailBindError::ProtocolUnsupported(_) => GuardrailProtocolUnsupported::CODE,
            GuardrailBindError::StreamUnsupported(_) => "guardrail_stream_unsupported",
            GuardrailBindError::Policy(failure) => match failure {
                PolicyFailure::Unresolvable => "policy_unresolvable",
                PolicyFailure::UnknownPolicy => "unknown_policy",
                PolicyFailure::TestForbidden => "policy_test_forbidden",
                PolicyFailure::LicenseRequired { .. } => "license_required",
            },
        }
    }
}

/// Where in the request's life the set is wanted: deployment mounts join only once the serving
/// deployment is known (D34).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolveStage {
    PreCall,
    PostCall { deployment: DeploymentId },
}

/// `opts` and `team` come from the management plane. A request body reaches the resolver only as
/// `fields` and `requested`, so it can add guardrails but never remove one.
pub struct ResolveRequest<'a> {
    pub ctx: &'a ResolveCtx,
    pub stage: ResolveStage,
    pub team: TeamGuardrailFlags,
    pub opts: ResolveOptions,
    pub fields: RequestGuardrailFields,
    pub requested: &'a [RequestedGuardrail],
}

/// What of the caller an instance may be given: its identity (`end_user`, `email`) and its
/// request headers. A class is open only when the instance declares it and, for a gateway-wide
/// instance, the organization consented to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Disclosure {
    pub identity: bool,
    pub headers: bool,
}

/// A policy that applies to a request and why, for `x-litellm-applied-policies` and
/// `x-litellm-policy-sources`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppliedPolicy {
    pub name: String,
    pub via: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedGuardrails {
    pub set: FrozenGuardrailSet,
    pub instances: BTreeMap<GuardrailId, GuardrailConfigRow>,
    pub disclosure: BTreeMap<GuardrailId, Disclosure>,
    /// Request-supplied parameter overrides the license and the driver allow, by instance.
    pub overrides: BTreeMap<GuardrailId, Map<String, Value>>,
    /// The policies that apply to the request, in application order.
    pub policies: Vec<AppliedPolicy>,
    /// The pipelines of those policies.
    pub pipelines: Vec<PipelinePlan>,
    /// The guardrails the pipelines run step by step, which are not also run on their own.
    pub managed: BTreeSet<GuardrailId>,
}

impl ResolvedGuardrails {
    fn empty() -> ResolvedGuardrails {
        ResolvedGuardrails {
            set: FrozenGuardrailSet::default(),
            instances: BTreeMap::new(),
            disclosure: BTreeMap::new(),
            overrides: BTreeMap::new(),
            policies: Vec::new(),
            pipelines: Vec::new(),
            managed: BTreeSet::new(),
        }
    }
}

/// The values of `x-litellm-applied-policies` and `x-litellm-policy-sources`; none when no policy
/// applied.
pub fn policy_header_values(policies: &[AppliedPolicy]) -> Option<(String, String)> {
    if policies.is_empty() {
        return None;
    }
    let applied: Vec<&str> = policies.iter().map(|policy| policy.name.as_str()).collect();
    let sources: Vec<String> = policies
        .iter()
        .map(|policy| format!("{}={}", policy.name, policy.via))
        .collect();
    Some((applied.join(","), sources.join("; ")))
}

fn bind_failure(failure: PolicyFailure) -> GuardrailBindError {
    match failure {
        PolicyFailure::LicenseRequired { feature } => {
            GuardrailBindError::LicenseRequired { feature }
        }
        other => GuardrailBindError::Policy(other),
    }
}

/// The P8 production policy source: the policy engine arrives with P9 (OD-1).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoPolicySource;

impl PolicySource for NoPolicySource {
    fn attachments<'a>(
        &'a self,
        _ctx: &'a ResolveCtx,
    ) -> BoxFuture<'a, Result<Vec<PolicyAttachment>, PolicyFailure>> {
        Box::pin(std::future::ready(Ok(Vec::new())))
    }
}

pub struct GuardrailResolver {
    snapshot: SnapshotHandle,
    gate: Arc<dyn RuntimeGate>,
    policies: Arc<dyn PolicySource>,
    drivers: Arc<dyn DriverFacts>,
    draw: Arc<dyn RandomDraw>,
    /// Where each use of a licensed opt-out is recorded (ruling 138).
    audit: Arc<dyn AuditSink>,
}

/// What the resolver needs to know about a registered driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DriverRule {
    pub data_categories: &'static [DataCategory],
    pub request_overridable: &'static [&'static str],
    pub license_feature: Option<FeatureId>,
}

pub trait DriverFacts: Send + Sync {
    fn rule(&self, driver: &str) -> Option<DriverRule>;
}

/// The drivers of `infra-guardrails-core/manifest.toml`, through the generated `DriverKind`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ManifestDrivers;

impl DriverFacts for ManifestDrivers {
    fn rule(&self, driver: &str) -> Option<DriverRule> {
        let kind = DriverKind::from_name(driver)?;
        Some(DriverRule {
            data_categories: kind.data_categories(),
            request_overridable: kind.request_overridable(),
            license_feature: kind.license_feature(),
        })
    }
}

pub(crate) fn candidate(row: &GuardrailConfigRow, source: MountSource) -> MountCandidate {
    MountCandidate {
        guardrail: row.id,
        source,
        priority: row.priority,
        run_in_parallel: row.run_in_parallel,
        scan_raw_request: row.scan_raw_request,
    }
}

pub(crate) fn scope_key(scope: &MountScope) -> String {
    match scope {
        MountScope::Org(id) => format!("guardrail_mount:org:{id}"),
        MountScope::Team(id) => format!("guardrail_mount:team:{id}"),
        MountScope::Project(id) => format!("guardrail_mount:project:{id}"),
        MountScope::Key(id) => format!("guardrail_mount:key:{id}"),
        MountScope::ModelGroup(id) => format!("guardrail_mount:model_group:{id}"),
        MountScope::Deployment(id) => format!("guardrail_mount:deployment:{id}"),
    }
}

/// The guardrail rows one organization can see: the gateway-wide ones and its own.
struct Library<'a> {
    org: OrgId,
    drivers: &'a dyn DriverFacts,
    global: &'a GuardrailConfigs,
    own: Option<&'a GuardrailConfigs>,
}

impl<'a> Library<'a> {
    fn new(snapshot: &'a Snapshot, org: OrgId, drivers: &'a dyn DriverFacts) -> Library<'a> {
        Library {
            org,
            drivers,
            global: &snapshot.global.guardrails,
            own: snapshot.orgs.get(&org).map(|config| &config.guardrails),
        }
    }

    fn rule(&self, row: &GuardrailConfigRow) -> Result<DriverRule, GuardrailBindError> {
        self.drivers
            .rule(&row.driver)
            .ok_or_else(|| GuardrailBindError::UnknownDriver {
                guardrail: row.id,
                driver: row.driver.clone(),
            })
    }

    fn configs(&self) -> impl Iterator<Item = &'a GuardrailConfigs> {
        std::iter::once(self.global).chain(self.own)
    }

    fn instances(&self) -> impl Iterator<Item = &'a GuardrailConfigRow> {
        self.configs().flat_map(|configs| configs.instances.iter())
    }

    fn find(&self, id: GuardrailId) -> Option<&'a GuardrailConfigRow> {
        self.instances().find(|row| row.id == id)
    }

    fn admit(&self, row: &GuardrailConfigRow) -> Result<bool, GuardrailBindError> {
        if row.status != InstanceStatus::Active {
            return Ok(false);
        }
        match row.owner_org {
            Some(owner) => Ok(owner == self.org),
            None if row.enforced => {
                if self.consented(row)? {
                    Ok(true)
                } else {
                    Err(GuardrailBindError::EnforcedConsentRequired)
                }
            }
            None => self.consented(row),
        }
    }

    /// A gateway-wide instance reaches an organization's data only after that organization
    /// consented to every class of data the driver and the instance declare.
    fn consented(&self, row: &GuardrailConfigRow) -> Result<bool, GuardrailBindError> {
        let Some(consent) = self
            .own
            .and_then(|own| own.consents.iter().find(|c| c.guardrail == row.id))
        else {
            return Ok(false);
        };
        let rule = self.rule(row)?;
        let declared = declared_categories(rule.data_categories, &row.params)
            .map_err(|_| GuardrailBindError::InvalidInstance { guardrail: row.id })?;
        Ok(declared
            .iter()
            .all(|category| consent.categories.contains(category)))
    }

    /// The classes of the caller `row` may be given: the ones it declares and the organization
    /// may share with it (an instance the organization owns needs no consent).
    fn disclosure(&self, row: &GuardrailConfigRow) -> Result<Disclosure, GuardrailBindError> {
        let declared = declared_categories(self.rule(row)?.data_categories, &row.params)
            .map_err(|_| GuardrailBindError::InvalidInstance { guardrail: row.id })?;
        let open = |category: DataCategory| {
            declared.contains(&category)
                && match row.owner_org {
                    Some(owner) => owner == self.org,
                    None => self
                        .own
                        .and_then(|own| own.consents.iter().find(|c| c.guardrail == row.id))
                        .is_some_and(|consent| consent.categories.contains(&category)),
                }
        };
        Ok(Disclosure {
            identity: open(DataCategory::Identity),
            headers: open(DataCategory::Headers),
        })
    }

    fn admitted(
        &self,
        id: GuardrailId,
    ) -> Result<Option<&'a GuardrailConfigRow>, GuardrailBindError> {
        match self.find(id) {
            Some(row) if self.admit(row)? => Ok(Some(row)),
            Some(_) | None => Ok(None),
        }
    }

    fn named(&self, name: &str) -> Result<Option<&'a GuardrailConfigRow>, GuardrailBindError> {
        let mut found = self
            .instances()
            .filter(|row| row.name == name)
            .collect::<Vec<_>>();
        found.sort_by_key(|row| row.owner_org.is_none());
        for row in found {
            if self.admit(row)? {
                return Ok(Some(row));
            }
        }
        Ok(None)
    }

    fn instance_candidates(&self) -> Result<Vec<MountCandidate>, GuardrailBindError> {
        let mut out = Vec::new();
        for row in self.instances() {
            if !(row.enforced || row.default_on) || !self.admit(row)? {
                continue;
            }
            if row.enforced {
                out.push(candidate(row, MountSource::Enforced));
            }
            if row.default_on {
                out.push(candidate(row, MountSource::DefaultOn));
            }
        }
        Ok(out)
    }

    /// Mounts attached to the request's own entities, with the scopes that need the
    /// `scoped_guardrails` license.
    fn mount_candidates(
        &self,
        req: &ResolveRequest<'_>,
    ) -> Result<(Vec<MountCandidate>, BTreeSet<String>), GuardrailBindError> {
        let mut out = Vec::new();
        let mut licensed_scopes = BTreeSet::new();
        for mount in self.configs().flat_map(|configs| configs.mounts.iter()) {
            let Some(source) = mount_source(&mount.scope, req) else {
                continue;
            };
            let Some(row) = self.admitted(mount.guardrail)? else {
                continue;
            };
            if matches!(
                source,
                MountSource::Team | MountSource::Project | MountSource::Key
            ) {
                licensed_scopes.insert(scope_key(&mount.scope));
            }
            out.push(candidate(row, source));
        }
        Ok((out, licensed_scopes))
    }

    fn request_picks<'r>(
        &self,
        requested: &'r [RequestedGuardrail],
    ) -> Result<Vec<RequestPick<'a, 'r>>, GuardrailBindError> {
        requested
            .iter()
            .map(|item| {
                let row = self.named(&item.name)?.ok_or_else(|| {
                    GuardrailBindError::UnknownGuardrail {
                        name: item.name.clone(),
                    }
                })?;
                Ok(RequestPick {
                    candidate: candidate(row, MountSource::Request),
                    row,
                    extra_body: item.extra_body.as_ref(),
                })
            })
            .collect()
    }
}

struct RequestPick<'a, 'r> {
    candidate: MountCandidate,
    row: &'a GuardrailConfigRow,
    extra_body: Option<&'r Map<String, Value>>,
}

fn mount_source(scope: &MountScope, req: &ResolveRequest<'_>) -> Option<MountSource> {
    let ctx = req.ctx;
    match *scope {
        MountScope::Org(id) => (ctx.org == Some(id)).then_some(MountSource::Org),
        MountScope::Team(id) => (ctx.team == Some(id)).then_some(MountSource::Team),
        MountScope::Project(id) => (ctx.project == Some(id)).then_some(MountSource::Project),
        MountScope::Key(id) => (ctx.key == Some(id)).then_some(MountSource::Key),
        MountScope::ModelGroup(id) => {
            (ctx.model_group == Some(id)).then_some(MountSource::ModelGroup)
        }
        MountScope::Deployment(id) => match req.stage {
            ResolveStage::PostCall { deployment } if deployment == id => {
                Some(MountSource::Deployment)
            }
            ResolveStage::PostCall { .. } | ResolveStage::PreCall => None,
        },
    }
}

impl GuardrailResolver {
    pub fn new(
        snapshot: SnapshotHandle,
        gate: Arc<dyn RuntimeGate>,
        policies: Arc<dyn PolicySource>,
        drivers: Arc<dyn DriverFacts>,
        draw: Arc<dyn RandomDraw>,
        audit: Arc<dyn AuditSink>,
    ) -> GuardrailResolver {
        GuardrailResolver {
            snapshot,
            gate,
            policies,
            drivers,
            draw,
            audit,
        }
    }

    /// The management-plane controls of a caller: the team's modification flag and the opt-outs of
    /// its team and key, read from the snapshot taken now. A team the snapshot does not hold
    /// yields the closed values (no modification, no opt-out).
    pub fn controls(
        &self,
        org: OrgId,
        team: TeamId,
        key_disable_global: bool,
    ) -> (TeamGuardrailFlags, ResolveOptions) {
        let snapshot = self.snapshot.load();
        let row = snapshot
            .orgs
            .get(&org)
            .and_then(|config| config.teams.iter().find(|row| row.id == team));
        match row {
            Some(row) => (
                TeamGuardrailFlags {
                    allow_request_modification: row.allow_request_modification,
                },
                ResolveOptions {
                    disable_global: row.disable_global_guardrails || key_disable_global,
                    opted_out: row.opted_out_global_guardrails.clone(),
                },
            ),
            None => (
                TeamGuardrailFlags {
                    allow_request_modification: false,
                },
                ResolveOptions::default(),
            ),
        }
    }

    pub async fn resolve(
        &self,
        req: &ResolveRequest<'_>,
    ) -> Result<ResolvedGuardrails, GuardrailBindError> {
        may_modify(&req.team, &req.fields)?;
        let Some(org) = req.ctx.org else {
            return Ok(ResolvedGuardrails::empty());
        };
        let snapshot = self.snapshot.load();
        let library = Library::new(&snapshot, org, self.drivers.as_ref());
        let mut candidates = library.instance_candidates()?;
        let (mounted, licensed_scopes) = library.mount_candidates(req)?;
        candidates.extend(mounted);
        self.require_scoped_license(&licensed_scopes)?;
        let mut policies = Vec::new();
        let mut pipelines = Vec::new();
        let mut managed = BTreeSet::new();
        let attachments = self
            .policies
            .attachments(req.ctx)
            .await
            .map_err(bind_failure)?;
        for attachment in attachments {
            policies.push(AppliedPolicy {
                name: attachment.policy,
                via: attachment.via,
            });
            for mount in attachment.mounts {
                if library.admitted(mount.guardrail)?.is_some() {
                    candidates.push(mount);
                }
            }
            if let Some(plan) = attachment.pipeline {
                for id in plan.guardrails.values() {
                    let Some(row) = library.admitted(*id)? else {
                        continue;
                    };
                    managed.insert(row.id);
                    let mounted = candidates
                        .iter()
                        .any(|c| c.guardrail == row.id && c.source == MountSource::Policy);
                    if !mounted {
                        candidates.push(candidate(row, MountSource::Policy));
                    }
                }
                pipelines.push(plan);
            }
        }
        let picks = library.request_picks(req.requested)?;
        candidates.extend(picks.iter().map(|pick| pick.candidate));
        let replaced = self.pick_group_members(&library, &mut candidates);
        let chosen = |id: GuardrailId| replaced.get(&id).copied().unwrap_or(id);
        let managed: BTreeSet<GuardrailId> = managed.into_iter().map(chosen).collect();
        let pipelines: Vec<PipelinePlan> = pipelines
            .into_iter()
            .map(|plan: PipelinePlan| PipelinePlan {
                guardrails: plan
                    .guardrails
                    .into_iter()
                    .map(|(name, id)| (name, chosen(id)))
                    .collect(),
                ..plan
            })
            .collect();
        let opts = self.effective_opts(&req.opts, org)?;
        let opts = self.audited_opt_out(&candidates, opts, req.ctx, org).await;
        let (candidates, instances) = self.gate_members(&library, candidates, &opts)?;
        let mut overrides = self.overrides(&library, &picks, &replaced, org)?;
        overrides.retain(|id, _| instances.contains_key(id));
        let disclosure = instances
            .values()
            .map(|row| Ok((row.id, library.disclosure(row)?)))
            .collect::<Result<_, GuardrailBindError>>()?;
        Ok(ResolvedGuardrails {
            set: resolve(&candidates, &opts),
            instances,
            disclosure,
            overrides,
            policies,
            pipelines,
            managed,
        })
    }
}

/// One instance an organization can run by name, with the classes of the caller it may be given.
#[derive(Debug, Clone, PartialEq)]
pub struct NamedGuardrail {
    pub row: GuardrailConfigRow,
    pub disclosure: Disclosure,
}

impl GuardrailResolver {
    /// The instance `name` as `org` sees it: its own first, then a gateway-wide one it consented
    /// to. An instance that is not visible, not consented to or skipped by the license is `None`,
    /// the same answer as a name that does not exist.
    pub fn resolve_named(
        &self,
        org: OrgId,
        name: &str,
    ) -> Result<Option<NamedGuardrail>, GuardrailBindError> {
        let snapshot = self.snapshot.load();
        let library = Library::new(&snapshot, org, self.drivers.as_ref());
        let row = match library.named(name) {
            Ok(Some(row)) => row,
            Ok(None) | Err(GuardrailBindError::EnforcedConsentRequired) => return Ok(None),
            Err(error) => return Err(error),
        };
        let kept = match library.rule(row)?.license_feature {
            Some(feature) => self.decide(feature, &format!("guardrail:{}", row.id))?,
            None => true,
        };
        if !kept {
            return Ok(None);
        }
        Ok(Some(NamedGuardrail {
            row: row.clone(),
            disclosure: library.disclosure(row)?,
        }))
    }

    fn require_scoped_license(
        &self,
        licensed_scopes: &BTreeSet<String>,
    ) -> Result<(), GuardrailBindError> {
        for key in licensed_scopes {
            self.decide(FeatureId::ScopedGuardrails, key)?;
        }
        Ok(())
    }

    /// `Ok(true)` keeps the feature's use, `Ok(false)` skips it, a refusal is an error.
    fn decide(&self, feature: FeatureId, scope_key: &str) -> Result<bool, GuardrailBindError> {
        match self.gate.runtime(feature, scope_key) {
            RuntimeDecision::Allowed => Ok(true),
            RuntimeDecision::Skip => Ok(false),
            RuntimeDecision::Block => Err(GuardrailBindError::LicenseRequired { feature }),
        }
    }

    /// Opt-outs are honored only under the `guardrail_opt_out` license; without it they are
    /// ignored (and alerted), which leaves the global guardrails running.
    fn effective_opts(
        &self,
        opts: &ResolveOptions,
        org: OrgId,
    ) -> Result<ResolveOptions, GuardrailBindError> {
        if !opts.disable_global && opts.opted_out.is_empty() {
            return Ok(ResolveOptions::default());
        }
        let key = format!("guardrail_opt_out:{org}");
        if self.decide(FeatureId::GuardrailOptOut, &key)? {
            Ok(opts.clone())
        } else {
            Ok(ResolveOptions::default())
        }
    }

    /// Ruling 138: every use of a licensed opt-out writes one `audit_log` row per guardrail it
    /// removes (`guardrail.opt_out`, target the guardrail). Enforced and policy mounts are never
    /// removable (`MountSource::removable_by_opt_out`), so they are never named. An opt-out that
    /// cannot be audited is not honored: the guardrails run, and the failure is logged.
    async fn audited_opt_out(
        &self,
        candidates: &[MountCandidate],
        opts: ResolveOptions,
        ctx: &ResolveCtx,
        org: OrgId,
    ) -> ResolveOptions {
        if opts == ResolveOptions::default() {
            return opts;
        }
        let all = MountCandidates {
            items: candidates.to_vec(),
        };
        let kept: BTreeSet<GuardrailId> = resolve(&all, &opts)
            .members()
            .iter()
            .map(|member| member.guardrail)
            .collect();
        let removed: BTreeSet<GuardrailId> = resolve(&all, &ResolveOptions::default())
            .members()
            .iter()
            .map(|member| member.guardrail)
            .filter(|id| !kept.contains(id))
            .collect();
        let (actor_kind, actor_id) = match (ctx.key, ctx.team) {
            (Some(key), _) => (AuditActorKind::Key, key.to_string()),
            (None, Some(team)) => (AuditActorKind::System, format!("team:{team}")),
            (None, None) => (AuditActorKind::System, format!("org:{org}")),
        };
        for guardrail in removed {
            let entry = AuditEntry {
                id: EventId::new(ulid::Ulid::new()),
                actor_kind,
                actor_id: actor_id.clone(),
                action: "guardrail.opt_out",
                target_kind: "guardrail",
                target_id: guardrail.to_string(),
                org: Some(org),
                details: serde_json::json!({
                    "disable_global": opts.disable_global,
                    "team_id": ctx.team.map(|team| team.to_string()),
                }),
            };
            if let Err(error) = self.audit.record(entry).await {
                tracing::error!(event = "guardrail_opt_out_unaudited", %guardrail, %error,
                    "an opt-out that cannot be audited is not honored");
                return ResolveOptions::default();
            }
        }
        opts
    }

    /// Instances of one group are replicas of the same guardrail: one is drawn by weight and
    /// takes over the sources of the others. Returns which instance replaced which.
    fn pick_group_members(
        &self,
        library: &Library<'_>,
        candidates: &mut [MountCandidate],
    ) -> BTreeMap<GuardrailId, GuardrailId> {
        let mut groups: BTreeMap<&str, BTreeSet<GuardrailId>> = BTreeMap::new();
        for c in candidates.iter() {
            if let Some(group) = library
                .find(c.guardrail)
                .and_then(|row| row.group_name.as_deref())
            {
                groups.entry(group).or_default().insert(c.guardrail);
            }
        }
        let mut replaced = BTreeMap::new();
        for ids in groups.values().filter(|ids| ids.len() > 1) {
            let Some(chosen) = self.draw_weighted(library, ids) else {
                continue;
            };
            for id in ids.iter().filter(|id| **id != chosen) {
                replaced.insert(*id, chosen);
            }
        }
        for c in candidates.iter_mut() {
            let Some(chosen) = replaced.get(&c.guardrail) else {
                continue;
            };
            *c = match library.find(*chosen) {
                Some(row) if c.source != MountSource::Policy => candidate(row, c.source),
                Some(_) | None => MountCandidate {
                    guardrail: *chosen,
                    ..*c
                },
            };
        }
        replaced
    }

    fn draw_weighted(
        &self,
        library: &Library<'_>,
        ids: &BTreeSet<GuardrailId>,
    ) -> Option<GuardrailId> {
        let weights: Vec<(GuardrailId, u64)> = ids
            .iter()
            .map(|id| {
                let weight = library.find(*id).map_or(0, |row| u64::from(row.weight));
                (*id, weight)
            })
            .collect();
        let total: u64 = weights.iter().map(|(_, weight)| weight).sum();
        if total == 0 {
            return ids.first().copied();
        }
        let mut point = self.draw.draw() % total;
        for (id, weight) in weights {
            if point < weight {
                return Some(id);
            }
            point -= weight;
        }
        ids.first().copied()
    }

    /// Licenses and registrations of the guardrails that remain after the opt-outs. A member
    /// whose feature is skipped is dropped, one whose feature is blocked refuses the request.
    fn gate_members(
        &self,
        library: &Library<'_>,
        candidates: Vec<MountCandidate>,
        opts: &ResolveOptions,
    ) -> Result<(MountCandidates, BTreeMap<GuardrailId, GuardrailConfigRow>), GuardrailBindError>
    {
        let mut candidates = MountCandidates { items: candidates };
        let mut instances = BTreeMap::new();
        let mut skipped = BTreeSet::new();
        for member in resolve(&candidates, opts).members() {
            let Some(row) = library.find(member.guardrail) else {
                continue;
            };
            let kept = match library.rule(row)?.license_feature {
                Some(feature) => self.decide(feature, &format!("guardrail:{}", row.id))?,
                None => true,
            };
            if kept {
                instances.insert(row.id, row.clone());
            } else {
                skipped.insert(row.id);
            }
        }
        candidates.items.retain(|c| !skipped.contains(&c.guardrail));
        Ok((candidates, instances))
    }

    /// `extra_body` of a requested guardrail, under the `guardrail_dynamic_params` license. An
    /// unlicensed request keeps the configured values; a licensed one may set only the keys the
    /// driver declares `request_overridable`.
    fn overrides(
        &self,
        library: &Library<'_>,
        picks: &[RequestPick<'_, '_>],
        replaced: &BTreeMap<GuardrailId, GuardrailId>,
        org: OrgId,
    ) -> Result<BTreeMap<GuardrailId, Map<String, Value>>, GuardrailBindError> {
        let with_body: Vec<_> = picks
            .iter()
            .filter_map(|pick| {
                let body = pick.extra_body.filter(|body| !body.is_empty())?;
                Some((pick, body))
            })
            .collect();
        let key = format!("guardrail_dynamic_params:{org}");
        if with_body.is_empty() || !self.decide(FeatureId::GuardrailDynamicParams, &key)? {
            return Ok(BTreeMap::new());
        }
        let mut out: BTreeMap<GuardrailId, Map<String, Value>> = BTreeMap::new();
        for (pick, body) in with_body {
            let rule = library.rule(pick.row)?;
            if let Some(key) = body
                .keys()
                .find(|key| !rule.request_overridable.contains(&key.as_str()))
            {
                return Err(GuardrailBindError::NotOverridable {
                    guardrail: pick.row.name.clone(),
                    key: key.clone(),
                });
            }
            let target = replaced.get(&pick.row.id).copied().unwrap_or(pick.row.id);
            out.entry(target)
                .or_default()
                .extend(body.iter().map(|(key, value)| (key.clone(), value.clone())));
        }
        Ok(out)
    }
}
