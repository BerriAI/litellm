use litellm_app::request_log::PolicyCache;
use litellm_domain::admin::settings::BodyMode;
use litellm_domain::ids::{OrgId, TeamId};
use litellm_domain::request_log::RetentionPolicy;
use litellm_ports::request_log::{PolicyRows, RequestLogPolicySource};
use ulid::Ulid;

fn policy(mode: BodyMode, days: u32) -> RetentionPolicy {
    RetentionPolicy {
        body_mode: mode,
        body_retention_days: days,
        ..RetentionPolicy::default()
    }
}

#[test]
fn the_effective_policy_is_the_platform_tightened_by_org_and_team() {
    let (org, other_org) = (OrgId::new(Ulid::new()), OrgId::new(Ulid::new()));
    let (team, other_team) = (TeamId::new(Ulid::new()), TeamId::new(Ulid::new()));
    let cache = PolicyCache::new();
    cache.apply(PolicyRows {
        platform: Some(policy(BodyMode::All, 20)),
        orgs: vec![(org, policy(BodyMode::ErrorsOnly, 10))],
        teams: vec![(team, policy(BodyMode::All, 5))],
    });
    let effective = cache.resolve(org, team);
    assert_eq!(
        effective.body_mode,
        BodyMode::ErrorsOnly,
        "a team cannot widen its org"
    );
    assert_eq!(effective.body_retention_days, 5);
    assert_eq!(cache.resolve(org, other_team).body_retention_days, 10);
    assert_eq!(
        cache.resolve(other_org, other_team).body_mode,
        BodyMode::All
    );
    assert_eq!(cache.platform().body_retention_days, 20);
}

#[test]
fn without_stored_rows_the_privacy_first_default_applies() {
    let cache = PolicyCache::new();
    let p = cache.resolve(OrgId::new(Ulid::new()), TeamId::new(Ulid::new()));
    assert_eq!(p, RetentionPolicy::default());
    assert_eq!(p.body_mode, BodyMode::None);
}
