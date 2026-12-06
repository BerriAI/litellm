//! Authorization targets for the management API (design §8.11; plan P10 Task 8, D3, D7): a
//! [`Target`] is built from database rows only. Ids that arrive in a path pick the row; ids that
//! arrive in a body are claims, compared with the row after authorization, never trusted.

use litellm_domain::authz::Target;
use litellm_ports::tenancy::{LimitTarget, TenancyError, TenancyRepo};

use super::failure::AdminFailure;

/// Reads the ancestry of a tenancy entity from its rows.
pub struct TargetLoader<R> {
    repo: R,
}

impl<R: TenancyRepo> TargetLoader<R> {
    pub fn new(repo: R) -> TargetLoader<R> {
        TargetLoader { repo }
    }

    /// The target of the live entity `t`; a missing or deleted one is `NotFound`, which the caller
    /// shows as 404 on reads and 403 on writes (D3), after authorizing.
    pub async fn target_of(&self, t: LimitTarget) -> Result<Target, AdminFailure> {
        self.repo.load_target(t).await.map_err(failure)
    }
}

/// A claim of a request body about where an entity lives must equal what its row says; a claim
/// that is absent passes. The check runs after authorization, so a mismatch is `Forbidden` and
/// reveals nothing about the row.
pub fn claim_matches<T: PartialEq>(
    claimed: Option<T>,
    actual: Option<T>,
) -> Result<(), AdminFailure> {
    match claimed {
        None => Ok(()),
        Some(claimed) if actual.as_ref() == Some(&claimed) => Ok(()),
        Some(_) => Err(AdminFailure::Forbidden),
    }
}

/// How a repository error reaches the API: the cause of a persistence failure is logged here and
/// never leaves the process.
pub fn failure(error: TenancyError) -> AdminFailure {
    match error {
        TenancyError::NotFound => AdminFailure::NotFound,
        TenancyError::Forbidden | TenancyError::RoleAboveActor => AdminFailure::Forbidden,
        TenancyError::Validation(reason) => AdminFailure::InvalidRequest { reason },
        TenancyError::LicenseRequired { feature } => AdminFailure::LicenseRequired {
            feature: feature.id().to_owned(),
        },
        TenancyError::CascadeConflict { kind, count } => AdminFailure::CascadeConflict {
            kind: format!("{kind:?}"),
            count,
        },
        TenancyError::ResourceBindings { count, kinds } => {
            AdminFailure::ResourceBindings { count, kinds }
        }
        // A stale `If-Match` and a name already taken are both 409; the repositories word a stale
        // version as "... version ...".
        TenancyError::Conflict(reason) if reason.contains("version") => {
            AdminFailure::VersionConflict
        }
        TenancyError::Conflict(_) => AdminFailure::Conflict,
        TenancyError::LicenseLimit(rejected) => AdminFailure::LicenseLimit {
            counter: rejected.counter.to_string(),
            value: rejected.value.to_string(),
            limit: rejected.limit.to_string(),
        },
        other @ TenancyError::Persistence(_) => {
            tracing::error!(error = %other, "a tenancy read or write failed");
            AdminFailure::Persistence
        }
    }
}

/// Allows `action` at `target` for the actor or says `Forbidden`: the answer of a use case whose
/// target needs no row (a platform resource) or has been built from rows already.
pub fn permit(
    actor: &litellm_ports::tenancy::Actor,
    action: &litellm_domain::authz::Action,
    target: &Target,
) -> Result<(), AdminFailure> {
    match litellm_domain::authz::authorize(&actor.subject, action, target) {
        litellm_domain::authz::Decision::Allow => Ok(()),
        litellm_domain::authz::Decision::Deny(_) => Err(AdminFailure::Forbidden),
    }
}
