//! Runner instances for platform administrators (design §8.11.5): a read-only list from the
//! database view and a forced recycle that goes through the runner API, never around it.

use std::future::Future;
use std::time::Duration;

use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::ids::{EventId, InstanceId, OrgId};
use litellm_ports::audit::{AuditEntry, AuditSink};
use litellm_ports::clock::IdGen;
pub use litellm_ports::sandbox::InstanceViewRow;
use litellm_ports::sandbox::{RunnerError, SandboxInstanceView, SandboxRunner};
use litellm_ports::tenancy::Actor;
use serde_json::json;

use crate::admin::tenancy::audit_entry;
use crate::platform::allowed;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SandboxInstanceError {
    #[error("not permitted")]
    Forbidden,
    #[error("not found")]
    NotFound,
    #[error("the sandbox runner is unavailable")]
    RunnerUnavailable,
    #[error("the sandbox runner is at its quota")]
    RunnerBusy { retry_after: Duration },
    #[error("the sandbox runner refused the request")]
    Rejected,
    #[error("the service is unavailable")]
    Unavailable,
}

pub trait SandboxInstanceFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<InstanceViewRow>, SandboxInstanceError>> + Send;

    fn recycle(
        &self,
        actor: &Actor,
        id: InstanceId,
    ) -> impl Future<Output = Result<(), SandboxInstanceError>> + Send;
}

pub struct SandboxInstanceService<V, R, A, G> {
    view: V,
    runner: R,
    audit: A,
    ids: G,
}

impl<V, R, A, G> SandboxInstanceService<V, R, A, G> {
    pub fn new(view: V, runner: R, audit: A, ids: G) -> SandboxInstanceService<V, R, A, G> {
        SandboxInstanceService {
            view,
            runner,
            audit,
            ids,
        }
    }
}

fn permit(actor: &Actor, action: Action) -> Result<(), SandboxInstanceError> {
    if allowed(actor, action, None) {
        Ok(())
    } else {
        Err(SandboxInstanceError::Forbidden)
    }
}

fn runner_failure(error: RunnerError) -> SandboxInstanceError {
    match error {
        RunnerError::Unavailable => SandboxInstanceError::RunnerUnavailable,
        RunnerError::QuotaExceeded { retry_after } => {
            SandboxInstanceError::RunnerBusy { retry_after }
        }
        RunnerError::Rejected(_) => SandboxInstanceError::Rejected,
    }
}

impl<V, R, A, G> SandboxInstanceFlows for SandboxInstanceService<V, R, A, G>
where
    V: SandboxInstanceView + 'static,
    R: SandboxRunner + 'static,
    A: AuditSink + 'static,
    G: IdGen + 'static,
{
    async fn list(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
    ) -> Result<Vec<InstanceViewRow>, SandboxInstanceError> {
        permit(actor, Action::Read(AdminResource::SandboxInstances))?;
        self.view.list(org).await.map_err(|error| {
            tracing::error!(event = "sandbox_instances_view_failed", %error);
            SandboxInstanceError::Unavailable
        })
    }

    async fn recycle(&self, actor: &Actor, id: InstanceId) -> Result<(), SandboxInstanceError> {
        permit(actor, Action::Write(AdminResource::SandboxInstances))?;
        let rows = self.view.list(None).await.map_err(|error| {
            tracing::error!(event = "sandbox_instances_view_failed", %error);
            SandboxInstanceError::Unavailable
        })?;
        let row = rows
            .into_iter()
            .find(|row| row.instance_id == id)
            .ok_or(SandboxInstanceError::NotFound)?;
        let org = row.org.ok_or(SandboxInstanceError::Rejected)?;
        let live = self
            .runner
            .list_instances(Some(org))
            .await
            .map_err(runner_failure)?;
        if !live.iter().any(|info| info.instance_id == id) {
            return Err(SandboxInstanceError::NotFound);
        }
        self.runner
            .delete_instance(&id)
            .await
            .map_err(runner_failure)?;
        let base = audit_entry(actor, EventId::new(self.ids.ulid()));
        let entry = AuditEntry {
            id: base.id,
            actor_kind: base.actor_kind,
            actor_id: base.actor_id,
            action: "sandbox_instance.recycle",
            target_kind: "sandbox_instance",
            target_id: id.to_string(),
            org: Some(org),
            details: json!({"server": row.server.to_string()}),
        };
        if self.audit.record(entry).await.is_err() {
            tracing::error!(event = "sandbox_instance_recycle_audit_failed", instance = %id);
        }
        Ok(())
    }
}
