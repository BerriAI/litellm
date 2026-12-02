//! The production [`PolicySource`]: the policies a request resolves to, as the guardrails they
//! mount, read from the configuration snapshot. The guardrail resolver admits the mounts with the
//! same rules as any other, so a preview and the real request resolve to the same set.

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::mounts::{MountCandidate, MountSource};
use litellm_domain::ids::OrgId;
use litellm_ports::config::GuardrailConfigRow;
use litellm_ports::guardrail::{
    PipelinePlan, PolicyAttachment, PolicyFailure, PolicySource, ResolveCtx,
};
use litellm_ports::platform::PolicyRepo;

use super::resolver::{PolicyResolver, ResolvedPolicy};
use crate::config::{Snapshot, SnapshotHandle};
use crate::guardrails::resolver::candidate;

pub struct SnapshotPolicySource<R> {
    snapshot: SnapshotHandle,
    resolver: PolicyResolver<R>,
}

impl<R: PolicyRepo> SnapshotPolicySource<R> {
    pub fn new(snapshot: SnapshotHandle, resolver: PolicyResolver<R>) -> SnapshotPolicySource<R> {
        SnapshotPolicySource { snapshot, resolver }
    }
}

/// The guardrail `name` the organization can see: its own, else a gateway-wide one.
pub(super) fn guardrail<'a>(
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
            self.resolver
                .collect(&snapshot, ctx)
                .await?
                .policies
                .into_iter()
                .map(|policy| attachment(&snapshot, org, policy))
                .collect()
        })
    }
}
