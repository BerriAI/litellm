//! The production [`PolicySource`]: the policies a request resolves to, as the guardrails they
//! mount, read from the configuration snapshot. The guardrail resolver admits the mounts with the
//! same rules as any other, so a preview and the real request resolve to the same set.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::mounts::{MountCandidate, MountSource};
use litellm_domain::ids::OrgId;
use litellm_ports::config::GuardrailConfigRow;
use litellm_ports::guardrail::{
    PipelinePlan, PolicyAttachment, PolicyFailure, PolicySource, ResolveCtx,
};
use litellm_ports::platform::PolicyRepo;
use litellm_ports::telemetry::{PolicyResolutionOutcome, ServiceMetrics};

use super::resolver::{PolicyResolver, ResolvedPolicy};
use crate::config::{Snapshot, SnapshotHandle};
use crate::guardrails::resolver::candidate;

pub struct SnapshotPolicySource<R> {
    snapshot: SnapshotHandle,
    resolver: PolicyResolver<R>,
    metrics: Option<Arc<dyn ServiceMetrics>>,
}

impl<R: PolicyRepo> SnapshotPolicySource<R> {
    pub fn new(snapshot: SnapshotHandle, resolver: PolicyResolver<R>) -> SnapshotPolicySource<R> {
        SnapshotPolicySource {
            snapshot,
            resolver,
            metrics: None,
        }
    }

    /// Counts every resolution of a request that has an organization in
    /// `litellm_policy_resolution_total`.
    pub fn with_metrics(mut self, metrics: Arc<dyn ServiceMetrics>) -> SnapshotPolicySource<R> {
        self.metrics = Some(metrics);
        self
    }

    fn record(&self, result: &Result<Vec<PolicyAttachment>, PolicyFailure>) {
        let Some(metrics) = &self.metrics else {
            return;
        };
        metrics.policy_resolution(match result {
            Ok(attachments) if attachments.is_empty() => PolicyResolutionOutcome::NoPolicy,
            Ok(_) => PolicyResolutionOutcome::Applied,
            Err(PolicyFailure::Unresolvable) => PolicyResolutionOutcome::Unresolvable,
            Err(PolicyFailure::UnknownPolicy) => PolicyResolutionOutcome::UnknownPolicy,
            Err(PolicyFailure::TestForbidden) => PolicyResolutionOutcome::TestForbidden,
            Err(PolicyFailure::LicenseRequired { .. }) => PolicyResolutionOutcome::LicenseRequired,
        });
    }
}

/// The guardrail `name` the organization can see: its own, else a gateway-wide one.
pub(crate) fn guardrail<'a>(
    snapshot: &'a Snapshot,
    org: OrgId,
    name: &str,
) -> Option<&'a GuardrailConfigRow> {
    let own = snapshot
        .orgs
        .get(&org)
        .into_iter()
        .flat_map(|config| config.guardrails.instances.iter());
    let global = snapshot.global.guardrails.instances.iter();
    own.chain(global).find(|row| row.name == name)
}

/// What a response header may carry: printable ASCII.
fn header_safe(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_ascii_graphic() || c == ' ' {
                c
            } else {
                '?'
            }
        })
        .collect()
}

/// A policy that names a guardrail the snapshot does not have fails closed (design 8.23: a guardrail
/// deleted from the snapshot makes the policy answer 503 `policy_unresolvable`, never a silent skip),
/// whether the policy mounts the guardrail or only runs it as a pipeline step.
fn unresolvable(policy: &str, guardrail: &str) -> PolicyFailure {
    tracing::error!(
        event = "policy_unresolvable",
        policy,
        guardrail,
        "a policy names a guardrail that is not in the configuration"
    );
    PolicyFailure::Unresolvable
}

fn attachment(
    snapshot: &Snapshot,
    org: OrgId,
    policy: ResolvedPolicy,
) -> Result<PolicyAttachment, PolicyFailure> {
    let mounts = policy
        .guardrails
        .iter()
        .map(|name| {
            guardrail(snapshot, org, name)
                .map(|row| candidate(row, MountSource::Policy))
                .ok_or_else(|| unresolvable(&policy.name, name))
        })
        .collect::<Result<Vec<MountCandidate>, _>>()?;
    let pipeline = policy
        .pipeline
        .map(|pipeline| -> Result<PipelinePlan, PolicyFailure> {
            let guardrails = pipeline
                .steps
                .iter()
                .map(|step| {
                    guardrail(snapshot, org, &step.guardrail)
                        .map(|row| (step.guardrail.clone(), row.id))
                        .ok_or_else(|| unresolvable(&policy.name, &step.guardrail))
                })
                .collect::<Result<_, _>>()?;
            Ok(PipelinePlan {
                policy: policy.name.clone(),
                guardrails,
                pipeline,
            })
        })
        .transpose()?;
    Ok(PolicyAttachment {
        policy: policy.name,
        via: header_safe(&policy.via),
        mounts,
        pipeline,
    })
}

impl<R: PolicyRepo> PolicySource for SnapshotPolicySource<R> {
    fn attachments<'a>(
        &'a self,
        ctx: &'a ResolveCtx,
    ) -> BoxFuture<'a, Result<Vec<PolicyAttachment>, PolicyFailure>> {
        Box::pin(async move {
            let Some(org) = ctx.org else {
                return Ok(Vec::new());
            };
            let snapshot = self.snapshot.load();
            let result = match self.resolver.collect(&snapshot, ctx).await {
                Ok(resolved) => resolved
                    .policies
                    .into_iter()
                    .map(|policy| attachment(&snapshot, org, policy))
                    .collect(),
                Err(failure) => Err(failure),
            };
            self.record(&result);
            result
        })
    }
}
