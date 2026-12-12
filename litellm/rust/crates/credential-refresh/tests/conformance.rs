//! The shared holder against the conformance suite its adopters run.

use std::time::{Duration, SystemTime};

use litellm_credential_refresh::{Clock, Policy};
use litellm_credential_refresh_testing::{Case, HolderSubject, Script, check};
use rstest::rstest;

type Dated = (u32, Option<SystemTime>);

fn subject(policy: Policy) -> impl FnOnce(Script, Clock) -> HolderSubject<Dated> {
    move |script, clock| {
        HolderSubject::new(
            policy,
            script,
            clock,
            |serial, expires_at| (serial, expires_at),
            |held| held.0,
        )
    }
}

#[rstest]
#[tokio::test]
async fn every_case_holds_for_a_policy_with_a_refresh_window(
    #[values(
        Case::Fresh,
        Case::StaleFresherFetch,
        Case::StaleSameFetch,
        Case::StaleFailedFetch,
        Case::StaleExpiredFetch,
        Case::StaleBurst,
        Case::ExpiredFreshFetch,
        Case::ExpiredExpiredFetch,
        Case::ExpiredFailedFetch,
        Case::Undated,
        Case::ConcurrentCold
    )]
    case: Case,
    #[values(
        Policy::before_expiry(Duration::from_secs(60)),
        Policy::before_expiry(Duration::from_secs(60)).refresh_undated_after(Duration::from_secs(600)),
        Policy::fraction_of_lifetime(3, 4)
    )]
    policy: Policy,
) {
    check(case, policy, subject(policy)).await;
}

#[rstest]
#[tokio::test]
async fn the_cases_that_never_go_stale_hold_for_a_policy_with_no_window(
    #[values(
        Case::Fresh,
        Case::ExpiredFreshFetch,
        Case::ExpiredExpiredFetch,
        Case::ExpiredFailedFetch,
        Case::Undated,
        Case::ConcurrentCold
    )]
    case: Case,
) {
    check(case, Policy::at_expiry(), subject(Policy::at_expiry())).await;
}

#[rstest]
#[should_panic(expected = "never calls a credential stale")]
#[tokio::test]
async fn a_stale_case_refuses_to_pass_for_a_policy_with_no_window() {
    check(
        Case::StaleFailedFetch,
        Policy::at_expiry(),
        subject(Policy::at_expiry()),
    )
    .await;
}
