//! Managed resources and their provider bindings (§6.6, §8.18.7.2).

use jiff::{SignedDuration, Timestamp};
use serde::{Deserialize, Serialize};

use super::InvalidTransition;

/// Retry budget for deleting a binding: 24 attempts or 7 days, whichever comes first.
const MAX_BINDING_ATTEMPTS: u32 = 24;
const MAX_BINDING_RETRY_HOURS: i64 = 7 * 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceState {
    Creating,
    Active,
    Deleting,
    Deleted,
    Orphaned,
}

impl ResourceState {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Creating => "creating",
            Self::Active => "active",
            Self::Deleting => "deleting",
            Self::Deleted => "deleted",
            Self::Orphaned => "orphaned",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceEvent {
    BindingsSatisfied,
    BindingsInsufficient,
    /// Reconcile job: still `creating` after one hour (uploader crashed).
    CreatingTimedOut,
    Delete,
    Expired,
    TeamDeleted,
    AllBindingsGone,
    RetriesExhausted,
    ReconcileDeleted,
    AdminAbandon,
}

impl ResourceEvent {
    pub fn name(&self) -> &'static str {
        match self {
            Self::BindingsSatisfied => "bindings_satisfied",
            Self::BindingsInsufficient => "bindings_insufficient",
            Self::CreatingTimedOut => "creating_timed_out",
            Self::Delete => "delete",
            Self::Expired => "expired",
            Self::TeamDeleted => "team_deleted",
            Self::AllBindingsGone => "all_bindings_gone",
            Self::RetriesExhausted => "retries_exhausted",
            Self::ReconcileDeleted => "reconcile_deleted",
            Self::AdminAbandon => "admin_abandon",
        }
    }
}

pub fn transition(
    from: ResourceState,
    event: ResourceEvent,
) -> Result<ResourceState, InvalidTransition> {
    use ResourceEvent as E;
    use ResourceState as S;
    match (from, event) {
        (S::Creating, E::BindingsSatisfied) => Ok(S::Active),
        (S::Creating, E::BindingsInsufficient | E::CreatingTimedOut) => Ok(S::Deleting),
        (S::Active, E::Delete | E::Expired | E::TeamDeleted) => Ok(S::Deleting),
        (S::Deleting, E::AllBindingsGone) => Ok(S::Deleted),
        (S::Deleting, E::RetriesExhausted) => Ok(S::Orphaned),
        (S::Orphaned, E::ReconcileDeleted | E::AdminAbandon) => Ok(S::Deleted),
        _ => Err(InvalidTransition {
            from: from.name(),
            event: event.name(),
        }),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BindingState {
    Creating,
    Active,
    Deleting,
    Deleted,
    Failed,
}

impl BindingState {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Creating => "creating",
            Self::Active => "active",
            Self::Deleting => "deleting",
            Self::Deleted => "deleted",
            Self::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindingEvent {
    Created,
    CreateFailed,
    Delete,
    /// Includes a provider 404 (the provider copy is already gone).
    DeleteSucceeded,
    DeleteFailed,
}

impl BindingEvent {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Created => "created",
            Self::CreateFailed => "create_failed",
            Self::Delete => "delete",
            Self::DeleteSucceeded => "delete_succeeded",
            Self::DeleteFailed => "delete_failed",
        }
    }
}

pub fn binding_transition(
    from: BindingState,
    event: BindingEvent,
) -> Result<BindingState, InvalidTransition> {
    use BindingEvent as E;
    use BindingState as S;
    match (from, event) {
        (S::Creating, E::Created) => Ok(S::Active),
        (S::Creating, E::CreateFailed) => Ok(S::Failed),
        (S::Active, E::Delete) => Ok(S::Deleting),
        (S::Deleting, E::DeleteSucceeded) => Ok(S::Deleted),
        (S::Deleting, E::DeleteFailed) => Ok(S::Deleting),
        _ => Err(InvalidTransition {
            from: from.name(),
            event: event.name(),
        }),
    }
}

/// How many placement targets must hold an active binding for the resource to go active.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MinBindings {
    All,
    Any,
}

/// `All` needs a non-empty placement with every target active (an empty placement never
/// activates a resource); `Any` needs at least one active binding.
pub fn bindings_satisfied(active: usize, placement: usize, min: MinBindings) -> bool {
    match min {
        MinBindings::All => placement > 0 && active >= placement,
        MinBindings::Any => active >= 1,
    }
}

pub fn binding_retries_exhausted(
    attempts: u32,
    first_attempt_at: Timestamp,
    now: Timestamp,
) -> bool {
    attempts >= MAX_BINDING_ATTEMPTS
        || now.duration_since(first_attempt_at)
            >= SignedDuration::from_hours(MAX_BINDING_RETRY_HOURS)
}
