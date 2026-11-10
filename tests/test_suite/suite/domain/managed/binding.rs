use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use litellm_domain::managed::binding::{backoff, compensation_backoff};
use litellm_domain::state::managed_resource::{
    BindingEvent, BindingState, ResourceEvent, ResourceState, binding_transition, transition,
};

fn at(second: i64) -> Timestamp {
    Timestamp::from_second(second).unwrap()
}

#[test]
fn compensation_gives_up_after_24_attempts_or_7_days() {
    let first = at(1_800_000_000);
    let soon = first.checked_add(SignedDuration::from_hours(1)).unwrap();
    assert!(compensation_backoff(0, first, soon).is_some());
    assert!(compensation_backoff(23, first, soon).is_some());
    assert_eq!(compensation_backoff(24, first, soon), None);
    let week = first
        .checked_add(SignedDuration::from_hours(7 * 24))
        .unwrap();
    assert_eq!(compensation_backoff(1, first, week), None);
    let before = first
        .checked_add(SignedDuration::from_hours(7 * 24 - 1))
        .unwrap();
    assert!(compensation_backoff(1, first, before).is_some());
}

#[test]
fn backoff_doubles_from_30_seconds_and_stops_at_8_hours() {
    assert_eq!(backoff(0), Duration::from_secs(30));
    assert_eq!(backoff(1), Duration::from_secs(60));
    assert_eq!(backoff(3), Duration::from_secs(240));
    assert_eq!(backoff(40), Duration::from_secs(8 * 3600));
    assert_eq!(backoff(u32::MAX), Duration::from_secs(8 * 3600));
}

#[test]
fn resource_machine_follows_the_design_diagram() {
    use ResourceEvent as E;
    use ResourceState as S;
    let allowed = [
        (S::Creating, E::BindingsSatisfied, S::Active),
        (S::Creating, E::BindingsInsufficient, S::Deleting),
        (S::Creating, E::CreatingTimedOut, S::Deleting),
        (S::Active, E::Delete, S::Deleting),
        (S::Active, E::Expired, S::Deleting),
        (S::Active, E::TeamDeleted, S::Deleting),
        (S::Deleting, E::AllBindingsGone, S::Deleted),
        (S::Deleting, E::RetriesExhausted, S::Orphaned),
        (S::Orphaned, E::ReconcileDeleted, S::Deleted),
        (S::Orphaned, E::AdminAbandon, S::Deleted),
    ];
    for (from, event, to) in allowed {
        assert_eq!(transition(from, event), Ok(to), "{from:?} {event:?}");
    }
    for (from, event) in [
        (S::Active, E::AdminAbandon),
        (S::Deleting, E::AdminAbandon),
        (S::Deleted, E::Delete),
        (S::Creating, E::Delete),
        (S::Orphaned, E::Delete),
    ] {
        assert!(transition(from, event).is_err(), "{from:?} {event:?}");
    }
}

#[test]
fn binding_machine_never_resurrects_a_deleted_copy() {
    use BindingEvent as E;
    use BindingState as S;
    assert_eq!(binding_transition(S::Creating, E::Created), Ok(S::Active));
    assert_eq!(
        binding_transition(S::Creating, E::CreateFailed),
        Ok(S::Failed)
    );
    assert_eq!(binding_transition(S::Active, E::Delete), Ok(S::Deleting));
    assert_eq!(
        binding_transition(S::Deleting, E::DeleteFailed),
        Ok(S::Deleting)
    );
    assert_eq!(
        binding_transition(S::Deleting, E::DeleteSucceeded),
        Ok(S::Deleted)
    );
    for event in [
        E::Created,
        E::CreateFailed,
        E::Delete,
        E::DeleteSucceeded,
        E::DeleteFailed,
    ] {
        assert!(binding_transition(S::Deleted, event).is_err(), "{event:?}");
        assert!(binding_transition(S::Failed, event).is_err(), "{event:?}");
    }
}
