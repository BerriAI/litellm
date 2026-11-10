use jiff::SignedDuration;
use litellm_domain::responses::{
    StoreMode, StorePolicy, StorePolicyError, effective_store, retention,
};
use serde_json::json;

const DEFAULT: SignedDuration = SignedDuration::from_hours(24 * 30);

#[test]
fn store_policy_force_false_overrides_client_store_true() {
    let force = StorePolicy::new(StoreMode::ForceFalse, None).unwrap();
    for requested in [Some(true), Some(false), None] {
        assert!(!effective_store(requested, &force), "{requested:?}");
    }
}

#[test]
fn honor_follows_the_client_and_defaults_to_store() {
    let honor = StorePolicy::default();
    assert!(effective_store(Some(true), &honor));
    assert!(!effective_store(Some(false), &honor));
    assert!(effective_store(None, &honor));
}

#[test]
fn retention_cap_shortens_default() {
    let capped = StorePolicy::new(StoreMode::Honor, Some(7)).unwrap();
    assert_eq!(
        retention(&capped, DEFAULT),
        SignedDuration::from_hours(24 * 7)
    );
}

#[test]
fn retention_cap_never_extends_default() {
    let generous = StorePolicy::new(StoreMode::Honor, Some(365)).unwrap();
    assert_eq!(retention(&generous, DEFAULT), DEFAULT);
    assert_eq!(retention(&StorePolicy::default(), DEFAULT), DEFAULT);
}

#[test]
fn store_policy_json_roundtrips_and_rejects_bad_shapes() {
    let policy: StorePolicy =
        serde_json::from_value(json!({"mode": "force_false", "max_retention_days": 3})).unwrap();
    assert_eq!(policy.mode(), StoreMode::ForceFalse);
    assert_eq!(policy.max_retention_days(), Some(3));
    assert_eq!(
        serde_json::from_value::<StorePolicy>(serde_json::to_value(policy).unwrap()).unwrap(),
        policy
    );

    let honor: StorePolicy = serde_json::from_value(json!({"mode": "honor"})).unwrap();
    assert_eq!(honor, StorePolicy::default());

    for bad in [
        json!({"mode": "honor", "max_retention_days": 0}),
        json!({"mode": "honor", "extra": 1}),
        json!({"mode": "sometimes"}),
        json!({"max_retention_days": 3}),
    ] {
        assert!(
            serde_json::from_value::<StorePolicy>(bad.clone()).is_err(),
            "{bad}"
        );
    }
    assert_eq!(
        StorePolicy::new(StoreMode::Honor, Some(0)),
        Err(StorePolicyError::ZeroRetentionCap)
    );
}
