//! Stdio spec management (design §8.10.15): only a platform administrator writes or reads specs.
//! A version is immutable, the repository assigns the next one, and a deprecated version stays
//! readable because servers keep running on the version they reference.

use std::future::Future;

use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::ids::{EventId, McpStdioSpecId};
use litellm_domain::mcp::stdio::{Resources, SpecContext, SpecInvalid, validate_spec};
use litellm_domain::sandbox::wire::{WireInvalid, WireSpec};
use litellm_ports::clock::IdGen;
pub use litellm_ports::mcp::StoredStdioSpec;
use litellm_ports::mcp::{NewStdioSpec, StdioSpecRepo, StdioSpecRepoError};
use litellm_ports::tenancy::Actor;

use crate::admin::tenancy::audit_entry;
use crate::platform::{acting_user, allowed};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StdioSpecError {
    #[error("not permitted")]
    Forbidden,
    #[error("not found")]
    NotFound,
    #[error("the spec is malformed: {0}")]
    Malformed(WireInvalid),
    #[error(transparent)]
    Invalid(SpecInvalid),
    #[error("another version of this spec was created at the same time")]
    Conflict,
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<StdioSpecRepoError> for StdioSpecError {
    fn from(error: StdioSpecRepoError) -> StdioSpecError {
        match error {
            StdioSpecRepoError::NotFound => StdioSpecError::NotFound,
            StdioSpecRepoError::Conflict => StdioSpecError::Conflict,
            StdioSpecRepoError::Db(detail) => {
                tracing::error!(event = "mcp_stdio_spec_store_failed", %detail);
                StdioSpecError::Unavailable
            }
        }
    }
}

/// What the platform allows a spec to ask for, from configuration. The runner checks the same
/// limits again against its own.
#[derive(Debug, Clone)]
pub struct StdioSpecLimits {
    pub allowed_commands: Vec<String>,
    pub max_resources: Resources,
}

pub trait StdioSpecFlows: Send + Sync + 'static {
    fn create(
        &self,
        actor: &Actor,
        spec: WireSpec,
    ) -> impl Future<Output = Result<StoredStdioSpec, StdioSpecError>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: McpStdioSpecId,
    ) -> impl Future<Output = Result<StoredStdioSpec, StdioSpecError>> + Send;

    fn list(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<StoredStdioSpec>, StdioSpecError>> + Send;

    fn deprecate(
        &self,
        actor: &Actor,
        id: McpStdioSpecId,
    ) -> impl Future<Output = Result<StoredStdioSpec, StdioSpecError>> + Send;
}

pub struct StdioSpecService<R, G> {
    repo: R,
    ids: G,
    limits: StdioSpecLimits,
}

impl<R: StdioSpecRepo, G: IdGen> StdioSpecService<R, G> {
    pub fn new(repo: R, ids: G, limits: StdioSpecLimits) -> StdioSpecService<R, G> {
        StdioSpecService { repo, ids, limits }
    }
}

fn permit(actor: &Actor, action: Action) -> Result<(), StdioSpecError> {
    if allowed(actor, action, None) {
        Ok(())
    } else {
        Err(StdioSpecError::Forbidden)
    }
}

impl<R: StdioSpecRepo + 'static, G: IdGen + 'static> StdioSpecFlows for StdioSpecService<R, G> {
    async fn create(
        &self,
        actor: &Actor,
        spec: WireSpec,
    ) -> Result<StoredStdioSpec, StdioSpecError> {
        permit(actor, Action::Write(AdminResource::McpStdioSpecs))?;
        let created_by = acting_user(actor).ok_or(StdioSpecError::Forbidden)?;
        let (parsed, declared_variables) = spec.into_spec().map_err(StdioSpecError::Malformed)?;
        let ctx = SpecContext {
            allowed_commands: self.limits.allowed_commands.clone(),
            declared_variables,
            max_resources: self.limits.max_resources,
        };
        validate_spec(&parsed, &ctx).map_err(StdioSpecError::Invalid)?;
        let new = NewStdioSpec {
            id: McpStdioSpecId::new(self.ids.ulid()),
            spec,
            created_by,
        };
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.create(&audit, &new).await?)
    }

    async fn get(
        &self,
        actor: &Actor,
        id: McpStdioSpecId,
    ) -> Result<StoredStdioSpec, StdioSpecError> {
        permit(actor, Action::Read(AdminResource::McpStdioSpecs))?;
        self.repo.get(id).await?.ok_or(StdioSpecError::NotFound)
    }

    async fn list(&self, actor: &Actor) -> Result<Vec<StoredStdioSpec>, StdioSpecError> {
        permit(actor, Action::Read(AdminResource::McpStdioSpecs))?;
        Ok(self.repo.list().await?)
    }

    async fn deprecate(
        &self,
        actor: &Actor,
        id: McpStdioSpecId,
    ) -> Result<StoredStdioSpec, StdioSpecError> {
        permit(actor, Action::Write(AdminResource::McpStdioSpecs))?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.deprecate(&audit, id).await?)
    }
}
