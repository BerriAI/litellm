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

fn referrer_ids(listed: &Value, kind: &str) -> Vec<String> {
    listed[kind]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
async fn template_referrers_list_only_the_entities_of_the_callers_visible_scope() {
    let rig = AdminRig::new("tenancy_http_template_referrers").await;
    let base = &rig.base;
    let root = platform(&rig).await;
    let boss = rig.browser_with("oa@example.test", None, true).await;
    // A global template referred to by a team of each of two organizations.
    let (status, global) = call(
        &rig,
        &root,
        Method::POST,
        "/admin/v1/limit-policy-templates",
        None,
        json!({"name": "shared", "policy": {}}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{global}");
    let global = global["id"].as_str().unwrap().to_owned();
    let other = base
        .tenancy
        .create_org(
            &base.root,
            litellm_ports::tenancy::NewOrg {
                name: "other-org".into(),
            },
        )
        .await
        .unwrap();
    let foreign = base
        .tenancy
        .create_team(
            &base.root,
            litellm_ports::tenancy::NewTeam {
                org: other,
                name: "foreign-team".into(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap();
    let template = global.parse::<ulid::Ulid>().unwrap();
    for team in [base.team, foreign] {
        sqlx::query!(
            "UPDATE teams SET limit_template_id = $1 WHERE id = $2",
            litellm_infra_postgres::ids::to_uuid(template),
            litellm_infra_postgres::ids::to_uuid(team.ulid())
        )
        .execute(&base.pool)
        .await
        .unwrap();
    }
    // No management route assigns a template, so the rows are set through the table: an end user
    // of each organization (made over HTTP) refers to the template too.
    let mut end_users = Vec::new();
    for (org, external) in [(base.org, "cust-own"), (other, "cust-foreign")] {
        let (status, made) = call(
            &rig,
            &root,
            Method::POST,
            "/admin/v1/end-users",
            None,
            json!({"org_id": org.to_string(), "external_id": external}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{made}");
        let id = made["id"].as_str().unwrap().to_owned();
        sqlx::query!(
            "UPDATE end_users SET limit_template_id = $1 WHERE id = $2",
            litellm_infra_postgres::ids::to_uuid(template),
            litellm_infra_postgres::ids::to_uuid(id.parse::<ulid::Ulid>().unwrap())
        )
        .execute(&base.pool)
        .await
        .unwrap();
        end_users.push(id);
    }
    let uri = format!("/admin/v1/limit-policy-templates/{global}/referrers");
    // The platform administrator sees both teams and nothing else.
    let (status, all) = get(&rig, &root, &uri).await;
    assert_eq!(status, StatusCode::OK, "{all}");
    let mut seen = referrer_ids(&all, "teams");
    seen.sort();
    let mut want = vec![base.team.to_string(), foreign.to_string()];
    want.sort();
    assert_eq!(seen, want);
    assert!(referrer_ids(&all, "keys").is_empty());
    let mut eu = referrer_ids(&all, "end_users");
    eu.sort();
    let mut want_eu = end_users.clone();
    want_eu.sort();
    assert_eq!(eu, want_eu);
    assert_eq!(all["truncated"], false);
    // The organization administrator reads the same global template and sees only its own team:
    // the other organization's referrer is not listed.
    let (status, own) = get(&rig, &boss, &uri).await;
    assert_eq!(status, StatusCode::OK, "{own}");
    assert_eq!(referrer_ids(&own, "teams"), [base.team.to_string()]);
    assert_eq!(referrer_ids(&own, "end_users"), [end_users[0].clone()]);
    assert!(!own.to_string().contains(&foreign.to_string()));
    assert!(!own.to_string().contains(&end_users[1]));
    // A template that does not exist, and another organization's own template, look missing.
    let missing = ulid::Ulid::new();
    let (status, _) = get(
        &rig,
        &boss,
        &format!("/admin/v1/limit-policy-templates/{missing}/referrers"),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, private) = call(
        &rig,
        &root,
        Method::POST,
        "/admin/v1/limit-policy-templates",
        None,
        json!({"owner_org_id": other.to_string(), "name": "theirs", "policy": {}}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{private}");
    let private = private["id"].as_str().unwrap().to_owned();
    let (status, _) = get(
        &rig,
        &boss,
        &format!("/admin/v1/limit-policy-templates/{private}/referrers"),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // A template nothing refers to lists nothing.
    let (status, lonely) = get(
        &rig,
        &root,
        &format!("/admin/v1/limit-policy-templates/{private}/referrers"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(referrer_ids(&lonely, "teams").is_empty());
}
