//! Previews of the policy engine (design §8.23.2): which policies a described request would get,
//! and a dry run of a pipeline against a text. The resolve preview calls the very resolver the
//! request path calls, over the same snapshot, so what it shows is what a request gets.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::authz::{Action, AdminResource, Decision, RoleScope, Target, authorize};
use litellm_domain::guardrails::input::RequestFacts;
use litellm_domain::guardrails::mounts::{FrozenMember, InstanceStatus, MountSource};
use litellm_domain::ids::{ModelGroupId, OrgId};
use litellm_domain::platform::policy::block::PipelineStepResult;
use litellm_domain::platform::policy::pipeline::{Pipeline, validate as validate_pipeline};
use litellm_domain::platform::policy::wire::parse_pipeline;
use litellm_ports::config::GuardrailConfigRow;
use litellm_ports::guardrail::{PiiVault, PolicyFacts, PolicyFailure, ResolveCtx};
use litellm_ports::platform::PolicyRepo;
use litellm_ports::provider::Protocol;
use litellm_ports::tenancy::Actor;
use serde_json::{Map, Value};
use ulid::Ulid;

use super::admin::PolicyError;
use super::pipeline::{PipelineExecutor, PipelinePlugin};
use super::resolver::{PolicyResolver, ResolvedPolicy};
use super::source::guardrail;
use crate::config::SnapshotHandle;
use crate::guardrails::binder::{RefusingModels, instance_of, params_of};
use crate::guardrails::plugin::{GuardrailPlugin, GuardrailPluginSpec};
use crate::guardrails::runner::{GuardrailRunner, RequestModels};

/// The request a preview describes. Team and key are named by alias, as an attachment names them.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PreviewRequest {
    pub org: Option<OrgId>,
    pub team_alias: Option<String>,
    pub key_alias: Option<String>,
    pub model: Option<String>,
    pub tags: Vec<String>,
    pub metadata: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Preview {
    pub policies: Vec<ResolvedPolicy>,
    /// The guardrails of all those policies, once each.
    pub guardrails: Vec<String>,
}

/// How a dry run of a pipeline ended.
#[derive(Debug, Clone, PartialEq)]
pub struct DryRun {
    pub terminal: &'static str,
    pub message: Option<String>,
    pub steps: Vec<PipelineStepResult>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the dry run could not be made")]
pub struct DryRunFailed;

/// Runs a pipeline over a text with the guardrails of `org` and nothing else: no call is billed,
/// no request is admitted, no event is written.
pub trait PipelineDryRun: Send + Sync {
    fn run<'a>(
        &'a self,
        org: OrgId,
        pipeline: &'a Pipeline,
        text: &'a str,
    ) -> BoxFuture<'a, Result<DryRun, DryRunFailed>>;
}

pub struct PolicyPreview<R, P> {
    snapshot: SnapshotHandle,
    resolver: PolicyResolver<R>,
    dry_run: P,
}

fn actor_orgs(actor: &Actor) -> Vec<OrgId> {
    let orgs: BTreeSet<OrgId> = actor
        .subject
        .grants
        .iter()
        .filter_map(|grant| match grant.scope {
            RoleScope::Org(org) => Some(org),
            RoleScope::Platform | RoleScope::Team(_) | RoleScope::Project(_) => None,
        })
        .collect();
    orgs.into_iter().collect()
}

/// The organization a preview is for and whether the caller may test policies in it: the named
/// one, else the caller's only one. An organization the caller does not reach does not exist.
fn org_of(actor: &Actor, asked: Option<OrgId>) -> Result<OrgId, PolicyError> {
    let org = match asked {
        Some(org) => org,
        None => match actor_orgs(actor).as_slice() {
            [only] => *only,
            _ => return Err(PolicyError::Invalid("`org_id` is required")),
        },
    };
    let target = Target {
        org: Some(org),
        ..Target::default()
    };
    match authorize(
        &actor.subject,
        &Action::Test(AdminResource::Policies),
        &target,
    ) {
        Decision::Allow => Ok(org),
        Decision::Deny(_) => Err(PolicyError::NotFound),
    }
}

impl<R: PolicyRepo, P: PipelineDryRun> PolicyPreview<R, P> {
    pub fn new(
        snapshot: SnapshotHandle,
        resolver: PolicyResolver<R>,
        dry_run: P,
    ) -> PolicyPreview<R, P> {
        PolicyPreview {
            snapshot,
            resolver,
            dry_run,
        }
    }

    /// The policies a request like `request` gets, in application order, and their guardrails.
    /// A policy that cannot be resolved (a guardrail gone, a condition nobody can decide) is an
    /// error here too, never a quiet omission.
    pub async fn resolve(
        &self,
        actor: &Actor,
        request: PreviewRequest,
    ) -> Result<Preview, PolicyError> {
        let org = org_of(actor, request.org)?;
        let snapshot = self.snapshot.load();
        let config = snapshot.orgs.get(&org).ok_or(PolicyError::NotFound)?;
        let team = match &request.team_alias {
            None => None,
            Some(alias) => Some(
                config
                    .teams
                    .iter()
                    .find(|team| &team.name == alias)
                    .map(|team| team.id)
                    .ok_or(PolicyError::Invalid(
                        "no team of the organization has this alias",
                    ))?,
            ),
        };
        let ctx = ResolveCtx {
            org: Some(org),
            team,
            tags: request.tags,
            policy: PolicyFacts {
                key_alias: request.key_alias,
                model: request.model,
                metadata: request.metadata,
                ..PolicyFacts::default()
            },
            ..ResolveCtx::default()
        };
        let resolved = self
            .resolver
            .collect(&snapshot, &ctx)
            .await
            .map_err(|_: PolicyFailure| PolicyError::Unavailable)?;
        if let Some(missing) = resolved.policies.iter().find(|policy| {
            policy
                .guardrails
                .iter()
                .any(|name| guardrail(&snapshot, org, name).is_none())
        }) {
            tracing::error!(
                event = "policy_unresolvable",
                policy = missing.name.as_str(),
                "a policy names a guardrail that is not in the configuration"
            );
            return Err(PolicyError::Unavailable);
        }
        let guardrails: BTreeSet<String> = resolved
            .policies
            .iter()
            .flat_map(|policy| policy.guardrails.iter().cloned())
            .collect();
        Ok(Preview {
            policies: resolved.policies,
            guardrails: guardrails.into_iter().collect(),
        })
    }

    /// Runs the pipeline over `text` without billing a call. The pipeline is validated first and
    /// every guardrail it names must exist for the organization.
    pub async fn test_pipeline(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        pipeline: &Value,
        text: &str,
    ) -> Result<DryRun, PolicyError> {
        let org = org_of(actor, org)?;
        let parsed = parse_pipeline(pipeline)
            .map_err(|_| PolicyError::Invalid("the pipeline is malformed"))?;
        validate_pipeline(&parsed).map_err(PolicyError::Pipeline)?;
        let snapshot = self.snapshot.load();
        let own = snapshot
            .orgs
            .get(&org)
            .into_iter()
            .flat_map(|config| config.guardrails.instances.iter());
        let known: BTreeSet<&str> = own
            .chain(snapshot.global.guardrails.instances.iter())
            .map(|row| row.name.as_str())
            .collect();
        if let Some(step) = parsed
            .steps
            .iter()
            .find(|step| !known.contains(step.guardrail.as_str()))
        {
            return Err(PolicyError::UnknownGuardrail {
                name: step.guardrail.clone(),
            });
        }
        self.dry_run
            .run(org, &parsed, text)
            .await
            .map_err(|_| PolicyError::Unavailable)
    }
}

/// What the HTTP edge of the previews calls.
pub trait PolicyPreviewFlows: Send + Sync + 'static {
    fn resolve(
        &self,
        actor: &Actor,
        request: PreviewRequest,
    ) -> impl std::future::Future<Output = Result<Preview, PolicyError>> + Send;

    fn test_pipeline(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        pipeline: &Value,
        text: &str,
    ) -> impl std::future::Future<Output = Result<DryRun, PolicyError>> + Send;
}

impl<R, P> PolicyPreviewFlows for PolicyPreview<R, P>
where
    R: PolicyRepo + 'static,
    P: PipelineDryRun + 'static,
{
    async fn resolve(
        &self,
        actor: &Actor,
        request: PreviewRequest,
    ) -> Result<Preview, PolicyError> {
        PolicyPreview::resolve(self, actor, request).await
    }

    async fn test_pipeline(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        pipeline: &Value,
        text: &str,
    ) -> Result<DryRun, PolicyError> {
        PolicyPreview::test_pipeline(self, actor, org, pipeline, text).await
    }
}

/// The dry run over the guardrails of the configuration snapshot, run by the same
/// [`GuardrailRunner`] the request path uses. A guardrail that calls a model or costs money is
/// refused (the dry run bills nothing and has no operation to settle into), and a guardrail that
/// is not active is not mounted, so its step is an error as it is on a request.
pub struct SnapshotPipelineDryRun {
    snapshot: SnapshotHandle,
    runner: Arc<GuardrailRunner>,
    default_timeout: Duration,
}

impl SnapshotPipelineDryRun {
    pub fn new(
        snapshot: SnapshotHandle,
        runner: Arc<GuardrailRunner>,
        default_timeout: Duration,
    ) -> SnapshotPipelineDryRun {
        SnapshotPipelineDryRun {
            snapshot,
            runner,
            default_timeout,
        }
    }

    /// The plugin of one step's guardrail, or none when the guardrail cannot be mounted.
    fn plugin(
        &self,
        org: OrgId,
        row: &GuardrailConfigRow,
    ) -> Result<Option<Arc<GuardrailPlugin>>, DryRunFailed> {
        if row.status != InstanceStatus::Active {
            return Ok(None);
        }
        let facts = RequestFacts {
            org: Some(org),
            ..RequestFacts::default()
        };
        let instance = instance_of(
            row,
            params_of(row, None),
            (
                RequestModels(Arc::new(RefusingModels)),
                facts,
                PiiVault::default(),
            ),
            self.default_timeout,
        )
        .map_err(|error| {
            tracing::error!(event = "pipeline_dry_run_instance_invalid", %error, guardrail = %row.id);
            DryRunFailed
        })?;
        if self.runner.metering(&instance).is_some() || self.runner.restores(&instance) {
            tracing::error!(
                event = "pipeline_dry_run_driver_unsupported",
                guardrail = %row.id,
                driver = %row.driver,
                "a metered or restoring guardrail cannot be a pipeline step"
            );
            return Err(DryRunFailed);
        }
        let plugin = GuardrailPlugin::new(
            Arc::clone(&self.runner),
            GuardrailPluginSpec {
                name: row.name.clone(),
                member: FrozenMember {
                    guardrail: row.id,
                    sources: vec![MountSource::Policy],
                    priority: row.priority,
                    run_in_parallel: false,
                    scan_raw_request: false,
                },
                instance,
                modes: row.modes.iter().copied().collect(),
                protocol: Protocol::Chat,
                model: ModelGroupId::new(Ulid::nil()),
                streaming: false,
                pre_attached: false,
                metered: false,
            },
        )
        .map_err(|error| {
            tracing::error!(event = "pipeline_dry_run_view_missing", %error, guardrail = %row.id);
            DryRunFailed
        })?;
        Ok(Some(Arc::new(plugin)))
    }
}

impl PipelineDryRun for SnapshotPipelineDryRun {
    fn run<'a>(
        &'a self,
        org: OrgId,
        pipeline: &'a Pipeline,
        text: &'a str,
    ) -> BoxFuture<'a, Result<DryRun, DryRunFailed>> {
        Box::pin(async move {
            let snapshot = self.snapshot.load();
            let mut steps = BTreeMap::new();
            for step in &pipeline.steps {
                if steps.contains_key(&step.guardrail) {
                    continue;
                }
                let Some(row) = guardrail(&snapshot, org, &step.guardrail) else {
                    continue;
                };
                if let Some(plugin) = self.plugin(org, row)? {
                    steps.insert(step.guardrail.clone(), plugin);
                }
            }
            let plugin = PipelinePlugin::new(
                "dry_run".to_owned(),
                pipeline.clone(),
                steps,
                PipelineExecutor::new(self.runner.metrics()),
            );
            Ok(plugin.dry_run(text).await)
        })
    }
}
