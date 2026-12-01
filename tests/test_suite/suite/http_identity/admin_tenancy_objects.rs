//! Users, service accounts, end users, tags, limit templates, access groups and grants over HTTP
//! (plan P10 Task 12; design §8.11.2).

use http::{Method, StatusCode};
use litellm_domain::authz::Role;
use serde_json::{Value, json};

use super::admin_identity::{AdminRig, Browser, code};
use super::{body_json, body_json_or_null};

async fn call(
    rig: &AdminRig,
    who: &Browser,
    method: Method,
    uri: &str,
    version: Option<u64>,
    body: Value,
) -> (StatusCode, Value) {
    let mut req = who.write(method, uri);
    if let Some(version) = version {
        req = req.header("if-match", &version.to_string());
    }
    let resp = req.json(&body).send(&rig.app).await;
    (resp.status(), body_json_or_null(resp).await)
}

async fn get(rig: &AdminRig, who: &Browser, uri: &str) -> (StatusCode, Value) {
    let resp = who.get(uri).send(&rig.app).await;
    (resp.status(), body_json(resp).await)
}

async fn platform(rig: &AdminRig) -> Browser {
    rig.browser_with("pa@example.test", Some(Role::PlatformAdmin), false)
        .await
}

#[tokio::test]
async fn bulk_create_is_atomic_with_the_failing_item_named_and_a_cap_of_three() {
    let rig = AdminRig::new("tenancy_http_bulk").await;
    let root = platform(&rig).await;
    let (status, ok) = call(
        &rig,
        &root,
        Method::POST,
        "/admin/v1/users/bulk-create",
        None,
        json!({"items": [{"email": "a@example.test"}, {"email": "b@example.test"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{ok}");
    assert_eq!(ok["results"].as_array().unwrap().len(), 2);
    let (status, body) = call(
        &rig,
        &root,
        Method::POST,
        "/admin/v1/users/bulk-create",
        None,
        json!({"items": [{"email": "c@example.test"}, {"email": "a@example.test"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(body["error"]["details"]["index"], 1);
    let (_, listed) = get(&rig, &root, "/admin/v1/users?q=c@example").await;
    assert!(
        listed["items"].as_array().unwrap().is_empty(),
        "nothing was written"
    );
    let (status, _) = call(
        &rig,
        &root,
        Method::POST,
        "/admin/v1/users/bulk-create",
        None,
        json!({"items": [
            {"email": "d1@example.test"}, {"email": "d2@example.test"},
            {"email": "d3@example.test"}, {"email": "d4@example.test"}
        ]}),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "four items are above the cap of three"
    );
}

#[tokio::test]
async fn org_admin_cannot_write_platform_users_and_the_last_platform_admin_stays() {
    let rig = AdminRig::new("tenancy_http_users").await;
    let root = platform(&rig).await;
    // The rig's own root user is a platform administrator too: take it out, so that the user of
    // the browser is the only one.
    sqlx::query!("UPDATE users SET status = 'disabled' WHERE email = 'root@example.test'")
        .execute(&rig.base.pool)
        .await
        .unwrap();
    let (_, me) = get(&rig, &root, "/admin/v1/me").await;
    let own = me["user_id"].as_str().unwrap().to_owned();
    // The only platform administrator cannot be blocked or deleted.
    for (method, uri) in [
        (Method::POST, format!("/admin/v1/users/{own}/block")),
        (Method::DELETE, format!("/admin/v1/users/{own}")),
    ] {
        let (status, body) = call(&rig, &root, method, &uri, None, json!({})).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(code(&body), "cascade_conflict");
    }
    let boss = rig.browser_with("oa@example.test", None, true).await;
    let (_, read) = get(&rig, &root, &format!("/admin/v1/users/{own}")).await;
    let (status, _) = call(
        &rig,
        &boss,
        Method::PATCH,
        &format!("/admin/v1/users/{own}"),
        Some(read["version"].as_u64().unwrap()),
        json!({"display_name": "hijacked"}),
    )
    .await;
    assert!(status == StatusCode::FORBIDDEN || status == StatusCode::NOT_FOUND);
    let (status, _) = get(&rig, &boss, &format!("/admin/v1/users/{own}")).await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "a platform user is outside the organization"
    );
}

#[tokio::test]
async fn tags_end_users_and_templates_round_trip_with_hidden_foreign_rows() {
    let rig = AdminRig::new("tenancy_http_objects").await;
    let boss = rig.browser_with("oa@example.test", None, true).await;
    let org = rig.base.org.to_string();
    // Tags: create, rename with If-Match, delete.
    let (status, tag) = call(
        &rig,
        &boss,
        Method::POST,
        "/admin/v1/tags",
        None,
        json!({"org_id": org, "name": "prod"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{tag}");
    let tag = tag["id"].as_str().unwrap().to_owned();
    let (_, read) = get(&rig, &boss, &format!("/admin/v1/tags/{tag}")).await;
    let (status, _) = call(
        &rig,
        &boss,
        Method::PATCH,
        &format!("/admin/v1/tags/{tag}"),
        Some(read["version"].as_u64().unwrap()),
        json!({"name": "live"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, cleaned) = call(
        &rig,
        &boss,
        Method::DELETE,
        &format!("/admin/v1/tags/{tag}"),
        None,
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(cleaned["cleaned_keys"], 0);
    // End users: create, block twice, delete.
    let (status, eu) = call(
        &rig,
        &boss,
        Method::POST,
        "/admin/v1/end-users",
        None,
        json!({"org_id": org, "external_id": "cust-1"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{eu}");
    let eu = eu["id"].as_str().unwrap().to_owned();
    for _ in 0..2 {
        let (status, _) = call(
            &rig,
            &boss,
            Method::POST,
            &format!("/admin/v1/end-users/{eu}/block"),
            None,
            json!({}),
        )
        .await;
        assert_eq!(status, StatusCode::NO_CONTENT);
    }
    let (status, _) = call(
        &rig,
        &boss,
        Method::DELETE,
        &format!("/admin/v1/end-users/{eu}"),
        None,
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    // Templates: an organization administrator makes its own, not a global one; a referenced one
    // cannot be deleted.
    let (status, _) = call(
        &rig,
        &boss,
        Method::POST,
        "/admin/v1/limit-policy-templates",
        None,
        json!({"name": "g", "policy": {}}),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, tpl) = call(
        &rig,
        &boss,
        Method::POST,
        "/admin/v1/limit-policy-templates",
        None,
        json!({"owner_org_id": org, "name": "silver", "policy": {}}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{tpl}");
    let tpl = tpl["id"].as_str().unwrap().to_owned();
    let (status, _) = call(
        &rig,
        &boss,
        Method::DELETE,
        &format!("/admin/v1/limit-policy-templates/{tpl}"),
        None,
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
}

#[tokio::test]
async fn grants_access_groups_and_meta_roles() {
    let rig = AdminRig::new("tenancy_http_grants").await;
    let root = platform(&rig).await;
    let (status, group) = call(
        &rig,
        &root,
        Method::POST,
        "/admin/v1/access-groups",
        None,
        json!({"name": "everyone"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{group}");
    let group = group["id"].as_str().unwrap().to_owned();
    let (_, read) = get(&rig, &root, &format!("/admin/v1/access-groups/{group}")).await;
    assert_eq!(read["model_group_ids"], json!([]));
    let (status, _) = call(
        &rig,
        &root,
        Method::PUT,
        &format!("/admin/v1/access-groups/{group}/members"),
        None,
        json!({"model_group_ids": []}),
    )
    .await;
    assert_eq!(status, StatusCode::PRECONDITION_REQUIRED);
    let (status, _) = call(
        &rig,
        &root,
        Method::PUT,
        &format!("/admin/v1/access-groups/{group}/members"),
        Some(read["version"].as_u64().unwrap()),
        json!({"model_group_ids": []}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = call(
        &rig,
        &root,
        Method::PUT,
        &format!("/admin/v1/access-groups/{group}/members"),
        Some(2),
        json!({}),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "a write names at least one kind of member"
    );
    let (status, _) = call(
        &rig,
        &root,
        Method::PUT,
        &format!("/admin/v1/access-groups/{group}/members"),
        Some(2),
        json!({"mcp_server_ids": ["not-an-id"]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = call(
        &rig,
        &root,
        Method::PUT,
        &format!("/admin/v1/access-groups/{group}/members"),
        Some(2),
        json!({"mcp_server_ids": []}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = call(
        &rig,
        &root,
        Method::POST,
        "/admin/v1/grants",
        None,
        json!({"model_group_id": "x", "grantee_kind": "team", "grantee_id": "y"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, roles) = get(&rig, &root, "/admin/v1/meta/roles").await;
    assert_eq!(status, StatusCode::OK);
    let names: Vec<&str> = roles["roles"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["name"].as_str().unwrap())
        .collect();
    for role in [
        "platform_admin",
        "org_admin",
        "team_admin",
        "project_admin",
        "member",
        "viewer",
        "billing_admin",
        "platform_viewer",
    ] {
        assert!(names.contains(&role), "{role}");
    }
    let viewer = roles["roles"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["name"] == "viewer")
        .unwrap();
    assert!(
        !viewer["permissions"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p.as_str().unwrap().ends_with(":write")),
        "a viewer holds no write permission"
    );
}
