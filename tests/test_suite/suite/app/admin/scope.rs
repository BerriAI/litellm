//! Claims in a request body against the row (plan P10 Task 8, D7).

use litellm_app::admin::failure::AdminFailure;
use litellm_app::admin::scope::{claim_matches, failure};
use litellm_domain::ids::TeamId;
use litellm_ports::tenancy::{ConflictKind, TenancyError};
use ulid::Ulid;

#[test]
fn a_claim_must_equal_the_row_and_an_absent_claim_passes() {
    let team = TeamId::new(Ulid::from_parts(1, 1));
    let other = TeamId::new(Ulid::from_parts(1, 2));
    assert_eq!(claim_matches(None, Some(team)), Ok(()));
    assert_eq!(claim_matches(Some(team), Some(team)), Ok(()));
    assert_eq!(
        claim_matches(Some(team), Some(other)),
        Err(AdminFailure::Forbidden)
    );
    assert_eq!(
        claim_matches(Some(team), None),
        Err(AdminFailure::Forbidden)
    );
}

#[test]
fn repository_failures_map_without_leaking_their_cause() {
    assert_eq!(failure(TenancyError::NotFound), AdminFailure::NotFound);
    assert_eq!(
        failure(TenancyError::RoleAboveActor),
        AdminFailure::Forbidden
    );
    assert_eq!(
        failure(TenancyError::Persistence(
            "constraint teams_pkey".to_owned()
        )),
        AdminFailure::Persistence
    );
    assert_eq!(
        failure(TenancyError::CascadeConflict {
            kind: ConflictKind::Teams,
            count: 3
        }),
        AdminFailure::CascadeConflict {
            kind: "Teams".to_owned(),
            count: 3
        }
    );
}
