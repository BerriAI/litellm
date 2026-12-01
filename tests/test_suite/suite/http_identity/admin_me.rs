//! `GET /admin/v1/me` (design §8.25.1; plan P10 Task 14): the permission names and licensed
//! features the console reads, over the real authentication chain.

use std::collections::BTreeSet;

use http::StatusCode;
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject, Target};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::permissions::permissions_of;
use serde_json::Value;

use super::admin_identity::AdminRig;
use super::body_json;

fn names(me: &Value) -> BTreeSet<String> {
    me["permissions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
async fn permissions_equal_permissions_of_for_every_role() {
    let rig = AdminRig::new("me_permissions").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let reply = admin.get("/admin/v1/me").send(&rig.app).await;
    assert_eq!(reply.status(), StatusCode::OK);
    let me = body_json(reply).await;
    let user = me["user_id"].as_str().unwrap().parse().unwrap();
    let subject = Subject {
        caller: Caller::Session { user },
        grants: vec![RoleGrant {
            role: Role::PlatformAdmin,
            scope: RoleScope::Platform,
        }],
    };
    let expected: BTreeSet<String> = permissions_of(
        &subject,
        &Target {
            owner_user: Some(user),
            ..Target::default()
        },
    )
    .into_iter()
    .map(str::to_owned)
    .collect();
    assert_eq!(names(&me), expected);
    assert!(expected.contains("system:write"));

    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    let me = body_json(org_admin.get("/admin/v1/me").send(&rig.app).await).await;
    let granted = names(&me);
    assert!(granted.contains("invitations:write"));
    assert!(!granted.contains("system:write"));
    assert!(!granted.contains("cache:write"));
    assert_eq!(me["orgs"][0], rig.base.org.to_string());

    let plain = rig.browser_with("plain@example.test", None, false).await;
    let me = body_json(plain.get("/admin/v1/me").send(&rig.app).await).await;
    assert_eq!(
        names(&me),
        BTreeSet::from([
            "provider_connections:read".to_owned(),
            "provider_connections:write".to_owned()
        ]),
        "a user without a role holds only the personal rights"
    );
}

#[tokio::test]
async fn features_reflect_the_license_evaluation() {
    let rig = AdminRig::new("me_features").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let me = body_json(admin.get("/admin/v1/me").send(&rig.app).await).await;
    let features = me["features"].as_object().unwrap();
    assert_eq!(features.len(), FeatureId::ALL.len());
    assert!(features.values().all(Value::is_boolean));
    let entitlements = body_json(
        admin
            .get("/admin/v1/license/entitlements")
            .send(&rig.app)
            .await,
    )
    .await;
    assert_eq!(&me["features"], &entitlements);
}

#[tokio::test]
async fn me_never_includes_other_users_or_secrets() {
    let rig = AdminRig::new("me_private").await;
    rig.bootstrap().await;
    let _other = rig.browser_with("other@example.test", None, true).await;
    let plain = rig.browser_with("plain2@example.test", None, false).await;
    let text = plain.get("/admin/v1/me").send(&rig.app).await;
    let text = String::from_utf8(super::body_bytes(text).await).unwrap();
    for forbidden in ["other@example.test", "password", "secret", "token"] {
        assert!(!text.contains(forbidden), "`/me` leaked `{forbidden}`");
    }
    let anonymous = super::Req::get("/admin/v1/me").send(&rig.app).await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
}
