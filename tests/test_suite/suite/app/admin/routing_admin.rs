//! Fallback chains, routing and cache policies and the routing defaults (plan P10 Task 18; design
//! §8.23.18) over real PostgreSQL.

use litellm_app::admin::failure::AdminFailure;
use litellm_app::admin::routing::{FallbackDraft, GroupRef};
use litellm_domain::authz::Caller;
use litellm_domain::ids::{ModelGroupId, OrgId};
use litellm_domain::router::policy::RoutingPolicy;
use litellm_infra_postgres::ids::to_uuid;
use serde_json::json;
use ulid::Ulid;

use super::model_rig::Rig;

fn chain(targets: &[ModelGroupId]) -> FallbackDraft {
    FallbackDraft {
        generic: targets.iter().copied().map(GroupRef::Id).collect(),
        ..FallbackDraft::default()
    }
}

fn named(names: &[&str]) -> FallbackDraft {
    FallbackDraft {
        generic: names
            .iter()
            .map(|n| GroupRef::Name((*n).to_owned()))
            .collect(),
        ..FallbackDraft::default()
    }
}

fn validation_paths(failure: &AdminFailure) -> Vec<String> {
    match failure {
        AdminFailure::Validation { fields } => fields.iter().map(|f| f.path.clone()).collect(),
        other => panic!("not a validation failure: {other:?}"),
    }
}

/// Grants the global `group` to `org`.
async fn grant(rig: &Rig, group: ModelGroupId, org: OrgId) {
    let Caller::Session { user } = rig.root.subject.caller else {
        panic!("the root actor is a session");
    };
    sqlx::query!(
        "INSERT INTO grants (id, model_group_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
        to_uuid(Ulid::new()),
        to_uuid(group.ulid()),
        to_uuid(org.ulid()),
        to_uuid(user.ulid())
    )
    .execute(&rig.pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn put_fallbacks_takes_effect_in_the_snapshot_after_revision() {
    let rig = Rig::new("routing_snapshot", false).await;
    let primary = rig.group(&rig.root, None, "primary").await;
    let backup = rig.group(&rig.root, None, "backup").await;
    let before = rig.revision(None).await;
    let (chains, version) = rig
        .routing
        .put_fallbacks(&rig.root, primary.id, 1, chain(&[backup.id]))
        .await
        .unwrap();
    assert_eq!((chains.generic, version), (vec![backup.id], 2));
    assert_eq!(rig.revision(None).await, before + 1);
    let snapshot = rig.snapshot().await;
    let stored = snapshot
        .global
        .model_groups
        .iter()
        .find(|g| g.id == primary.id)
        .and_then(|g| g.settings.as_ref())
        .unwrap();
    assert_eq!(stored.routing.fallbacks.generic, vec![backup.id]);
    assert!(
        rig.audit_actions()
            .await
            .iter()
            .any(|a| a == "model_group.fallbacks")
    );
    // A stale version is a conflict.
    assert_eq!(
        rig.routing
            .put_fallbacks(&rig.root, primary.id, 1, chain(&[]))
            .await
            .unwrap_err(),
        AdminFailure::VersionConflict
    );
}

#[tokio::test]
async fn names_resolve_by_the_callers_org_rules() {
    let rig = Rig::new("routing_names", false).await;
    let owner = rig.group(&rig.admin_a, Some(rig.org_a), "owner").await;
    let private_backup = rig.group(&rig.admin_a, Some(rig.org_a), "backup").await;
    let global_backup = rig.group(&rig.root, None, "backup").await;
    let global_only = rig.group(&rig.root, None, "only-global").await;
    // The organization's own group of that name wins over the global one.
    let (chains, _) = rig
        .routing
        .put_fallbacks(&rig.admin_a, owner.id, 1, named(&["backup"]))
        .await
        .unwrap();
    assert_eq!(chains.generic, vec![private_backup.id]);
    // A global group the organization was not granted is not available by name or by id.
    for draft in [named(&["only-global"]), chain(&[global_only.id])] {
        assert_eq!(
            validation_paths(
                &rig.routing
                    .put_fallbacks(&rig.admin_a, owner.id, 2, draft)
                    .await
                    .unwrap_err()
            ),
            ["fallbacks"]
        );
    }
    grant(&rig, global_only.id, rig.org_a).await;
    let (chains, version) = rig
        .routing
        .put_fallbacks(&rig.admin_a, owner.id, 2, named(&["only-global", "backup"]))
        .await
        .unwrap();
    assert_eq!(chains.generic, vec![global_only.id, private_backup.id]);
    assert_eq!(version, 3);
    // The same name resolves on its own for a global group: only global groups answer.
    let platform = rig.group(&rig.root, None, "platform").await;
    let (chains, _) = rig
        .routing
        .put_fallbacks(&rig.root, platform.id, 1, named(&["backup"]))
        .await
        .unwrap();
    assert_eq!(chains.generic, vec![global_backup.id]);
}

#[tokio::test]
async fn unknown_or_unauthorized_target_is_validation_error() {
    let rig = Rig::new("routing_targets", false).await;
    let global = rig.group(&rig.root, None, "global").await;
    let private_a = rig.group(&rig.admin_a, Some(rig.org_a), "private-a").await;
    let private_b = rig.group(&rig.admin_b, Some(rig.org_b), "private-b").await;
    let unknown = ModelGroupId::new(Ulid::new());
    for (by, group, draft) in [
        (&rig.root, global.id, chain(&[unknown])),
        (&rig.root, global.id, named(&["no-such-group"])),
        (&rig.root, global.id, chain(&[private_a.id])),
        (&rig.admin_a, private_a.id, chain(&[private_b.id])),
        (&rig.admin_a, private_a.id, chain(&[private_a.id])),
    ] {
        assert_eq!(
            validation_paths(
                &rig.routing
                    .put_fallbacks(by, group, 1, draft)
                    .await
                    .unwrap_err()
            ),
            ["fallbacks"]
        );
    }
    // A chain holds at most five groups.
    let long = FallbackDraft {
        generic: (0..6).map(|_| GroupRef::Id(global.id)).collect(),
        ..FallbackDraft::default()
    };
    assert_eq!(
        validation_paths(
            &rig.routing
                .put_fallbacks(&rig.root, global.id, 1, long)
                .await
                .unwrap_err()
        ),
        ["general"]
    );
}

#[tokio::test]
async fn global_group_needs_platform_admin_and_private_group_needs_org_admin() {
    let rig = Rig::new("routing_authz", false).await;
    let global = rig.group(&rig.root, None, "global").await;
    let other = rig.group(&rig.root, None, "other").await;
    let private = rig.group(&rig.admin_a, Some(rig.org_a), "private").await;
    for (by, group) in [
        (&rig.admin_a, global.id),
        (&rig.admin_b, private.id),
        (&rig.member, private.id),
        (&rig.viewer, private.id),
    ] {
        assert_eq!(
            rig.routing
                .put_fallbacks(by, group, 1, chain(&[other.id]))
                .await
                .unwrap_err(),
            AdminFailure::Forbidden
        );
        assert_eq!(
            rig.routing
                .put_routing_policy(by, group, 1, &json!({}))
                .await
                .unwrap_err(),
            AdminFailure::Forbidden
        );
        assert_eq!(
            rig.routing
                .put_cache_policy(by, group, 1, &json!({}))
                .await
                .unwrap_err(),
            AdminFailure::Forbidden
        );
    }
    // Reads of what the caller may not see look like missing rows.
    for (by, group) in [
        (&rig.admin_a, global.id),
        (&rig.admin_b, private.id),
        (&rig.member, private.id),
    ] {
        assert_eq!(
            rig.routing.fallbacks(by, group).await.unwrap_err(),
            AdminFailure::NotFound
        );
        assert_eq!(
            rig.routing.routing_policy(by, group).await.unwrap_err(),
            AdminFailure::NotFound
        );
    }
    assert_eq!(
        rig.routing
            .fallbacks(&rig.admin_a, private.id)
            .await
            .unwrap()
            .1,
        1
    );
    // The owner writes its own group, with only global groups it was granted.
    grant(&rig, other.id, rig.org_a).await;
    rig.routing
        .put_fallbacks(&rig.admin_a, private.id, 1, chain(&[other.id]))
        .await
        .unwrap();
}

#[tokio::test]
async fn invalid_routing_policy_json_is_422_with_field_path() {
    let rig = Rig::new("routing_policy", false).await;
    let group = rig.group(&rig.root, None, "global").await;
    // An unknown field is named.
    let unknown = rig
        .routing
        .put_routing_policy(&rig.root, group.id, 1, &json!({"nope": 1}))
        .await
        .unwrap_err();
    assert_eq!(validation_paths(&unknown), ["routing_policy"]);
    assert!(
        matches!(&unknown, AdminFailure::Validation { fields } if fields[0].reason.contains("nope"))
    );
    // A rule the types cannot express: the retry backoff may not exceed its ceiling.
    let mut backoff = serde_json::to_value(RoutingPolicy::default()).unwrap();
    backoff["retry"]["base_ms"] = json!(9000);
    backoff["retry"]["max_ms"] = json!(10);
    assert_eq!(
        validation_paths(
            &rig.routing
                .put_routing_policy(&rig.root, group.id, 1, &backoff)
                .await
                .unwrap_err()
        ),
        ["routing_policy"]
    );
    // Chains are written through their own resource.
    let mut chains = serde_json::to_value(RoutingPolicy::default()).unwrap();
    chains["fallbacks"]["generic"] = json!([ModelGroupId::new(Ulid::new())]);
    assert_eq!(
        validation_paths(
            &rig.routing
                .put_routing_policy(&rig.root, group.id, 1, &chains)
                .await
                .unwrap_err()
        ),
        ["routing_policy.fallbacks"]
    );
    // A cache TTL of zero is not a policy.
    assert_eq!(
        validation_paths(
            &rig.routing
                .put_cache_policy(&rig.root, group.id, 1, &json!({"ttl_s": 0}))
                .await
                .unwrap_err()
        ),
        ["cache_policy"]
    );
    // Nothing was written by the refusals; valid documents are stored and read back.
    assert_eq!(
        rig.routing
            .routing_policy(&rig.root, group.id)
            .await
            .unwrap()
            .1,
        1
    );
    let (cache, version) = rig
        .routing
        .put_cache_policy(
            &rig.root,
            group.id,
            1,
            &json!({"enabled": true, "ttl_s": 120}),
        )
        .await
        .unwrap();
    assert_eq!((cache.enabled, cache.ttl_s.get(), version), (true, 120, 2));
    let mut valid = serde_json::to_value(RoutingPolicy::default()).unwrap();
    valid["retry"]["max_ms"] = json!(60_000);
    let (policy, version) = rig
        .routing
        .put_routing_policy(&rig.root, group.id, 2, &valid)
        .await
        .unwrap();
    assert_eq!((policy.retry.max_ms, version), (60_000, 3));
}

#[tokio::test]
async fn routing_defaults_write_bumps_global_revision() {
    let rig = Rig::new("routing_defaults", false).await;
    let global = rig.group(&rig.root, None, "global").await;
    let private = rig.group(&rig.admin_a, Some(rig.org_a), "private").await;
    let before = rig.revision(None).await;
    let created = rig
        .routing
        .put_defaults(&rig.root, &json!({}), None)
        .await
        .unwrap();
    assert_eq!(created.version, 1);
    assert_eq!(rig.revision(None).await, before + 1);
    // Only the platform writes them, with a Target that has no organization.
    assert_eq!(
        rig.routing
            .put_defaults(&rig.admin_a, &json!({}), Some(1))
            .await
            .unwrap_err(),
        AdminFailure::Forbidden
    );
    assert!(rig.routing.defaults(&rig.admin_a).await.is_err());
    // The global fallbacks name live global groups only.
    let with = |group: ModelGroupId| json!({"fallbacks": {"generic": [group]}});
    assert_eq!(
        validation_paths(
            &rig.routing
                .put_defaults(&rig.root, &with(private.id), Some(1))
                .await
                .unwrap_err()
        ),
        ["fallbacks"]
    );
    let updated = rig
        .routing
        .put_defaults(&rig.root, &with(global.id), Some(1))
        .await
        .unwrap();
    assert_eq!(updated.version, 2);
    assert_eq!(rig.revision(None).await, before + 2);
}

#[tokio::test]
async fn one_bad_group_never_breaks_the_whole_snapshot() {
    let rig = Rig::new("routing_isolation", false).await;
    let a = rig.group(&rig.root, None, "a").await;
    let b = rig.group(&rig.root, None, "b").await;
    rig.routing
        .put_fallbacks(&rig.root, a.id, 1, chain(&[b.id]))
        .await
        .unwrap();
    // The write that would close a cycle is refused before it is stored.
    assert!(matches!(
        rig.routing
            .put_fallbacks(&rig.root, b.id, 1, chain(&[a.id]))
            .await
            .unwrap_err(),
        AdminFailure::Validation { .. }
    ));
    // So is a policy the snapshot could not load.
    rig.routing
        .put_routing_policy(&rig.root, b.id, 1, &json!({"nope": true}))
        .await
        .unwrap_err();
    let snapshot = rig.snapshot().await;
    assert_eq!(snapshot.global.model_groups.len(), 2);
    assert!(
        snapshot
            .global
            .model_groups
            .iter()
            .all(|g| g.settings.is_some()),
        "every group of the snapshot decodes"
    );
}

#[tokio::test]
async fn lar1_thresholds_are_422_with_the_routing_policy_path() {
    let rig = Rig::new("routing_lar1", false).await;
    let group = rig.group(&rig.root, None, "global").await;
    let policy = |args: serde_json::Value| {
        let mut policy = serde_json::to_value(RoutingPolicy::default()).unwrap();
        policy["strategy"] = json!("lar1");
        policy["strategy_args"] = args;
        policy
    };
    for bad in [
        json!({"confidence_threshold_low": 0.6, "confidence_threshold_medium": 0.5}),
        json!({"confidence_threshold_low": 0.0}),
        json!({"confidence_threshold_high": 1.0}),
    ] {
        let failure = rig
            .routing
            .put_routing_policy(&rig.root, group.id, 1, &policy(bad.clone()))
            .await
            .unwrap_err();
        assert_eq!(validation_paths(&failure), ["routing_policy"], "{bad}");
        assert!(
            matches!(&failure, AdminFailure::Validation { fields } if fields[0].reason.contains("lar1 thresholds"))
        );
    }
    // The defaults and a consistent custom set pass; the arguments are only checked for lar1.
    rig.routing
        .put_routing_policy(
            &rig.root,
            group.id,
            1,
            &policy(json!({"confidence_threshold_high": 0.9})),
        )
        .await
        .unwrap();
}
