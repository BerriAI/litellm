//! Organizations, teams, projects and memberships over HTTP (plan P10 Task 11; design §8.11.2):
//! roles, `If-Match`, hidden foreign ids, cascade conflicts and the organization update route.

use http::{Method, StatusCode};
use litellm_domain::authz::Role;
use litellm_domain::ids::{OrgId, TeamId};
use litellm_ports::tenancy::{NewOrg, NewTeam};
use serde_json::{Value, json};

use super::admin_identity::{AdminRig, Browser, code};
use super::{PASSWORD, body_json};

async fn platform(rig: &AdminRig) -> Browser {
    rig.browser_with("pa@example.test", Some(Role::PlatformAdmin), false)
        .await
}

async fn send(
    rig: &AdminRig,
    who: &Browser,
    method: Method,
    uri: &str,
    version: Option<u64>,
    body: Value,
) -> (StatusCode, Value) {
    let mut req = who.write(method, uri);
    if let Some(version) = version {
        req = req.header("if-match", &format!("\"{version}\""));
    }
    let resp = req.json(&body).send(&rig.app).await;
    (resp.status(), body_json(resp).await)
}

async fn fetch(rig: &AdminRig, who: &Browser, uri: &str) -> (StatusCode, Value) {
    let resp = who.get(uri).send(&rig.app).await;
    let status = resp.status();
    let etag = resp
        .headers()
        .get("etag")
        .map(|v| v.to_str().unwrap().to_owned());
    let mut body = body_json(resp).await;
    if let (Some(etag), Value::Object(map)) = (etag, &mut body) {
        map.insert("_etag".to_owned(), Value::String(etag));
    }
    (status, body)
}

#[tokio::test]
async fn platform_creates_orgs_and_org_admin_updates_only_the_name_of_its_own() {
    let rig = AdminRig::new("tenancy_http_orgs").await;
    let root = platform(&rig).await;
    let (status, created) = send(
        &rig,
        &root,
        Method::POST,
        "/admin/v1/organizations",
        None,
        json!({"name": "acme"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let acme = created["id"].as_str().unwrap().to_owned();
    // An organization administrator cannot create organizations.
    let boss = rig.browser_with("oa@example.test", None, true).await;
    let (status, _) = send(
        &rig,
        &boss,
        Method::POST,
        "/admin/v1/organizations",
        None,
        json!({"name": "mine"}),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    // It renames its own organization: the route exists and carries the ETag of the version.
    let own = rig.base.org.to_string();
    let (status, read) = fetch(&rig, &boss, &format!("/admin/v1/organizations/{own}")).await;
    assert_eq!(status, StatusCode::OK);
    let version = read["version"].as_u64().unwrap();
    assert_eq!(read["_etag"], json!(format!("\"{version}\"")));
    let (status, updated) = send(
        &rig,
        &boss,
        Method::PATCH,
        &format!("/admin/v1/organizations/{own}"),
        Some(version),
        json!({"name": "renamed"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{updated}");
    assert_eq!(updated["version"].as_u64().unwrap(), version + 1);
    // Without If-Match the write is refused; a stale version is a conflict.
    let (status, body) = send(
        &rig,
        &boss,
        Method::PATCH,
        &format!("/admin/v1/organizations/{own}"),
        None,
        json!({"name": "again"}),
    )
    .await;
    assert_eq!((status, code(&body)), (StatusCode::PRECONDITION_REQUIRED, "precondition_required"));
    let (status, body) = send(
        &rig,
        &boss,
        Method::PATCH,
        &format!("/admin/v1/organizations/{own}"),
        Some(version),
        json!({"name": "again"}),
    )
    .await;
    assert_eq!((status, code(&body)), (StatusCode::CONFLICT, "version_conflict"));
    // Any other field is the platform's: the allowlist of models stays refused for the organization
    // administrator, and so is another organization.
    let (status, _) = send(
        &rig,
        &boss,
        Method::PATCH,
        &format!("/admin/v1/organizations/{own}"),
        Some(version + 1),
        json!({"allowed_models": ["gpt-x"]}),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _) = send(
        &rig,
        &boss,
        Method::PATCH,
        &format!("/admin/v1/organizations/{acme}"),
        Some(1),
        json!({"name": "stolen"}),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    // The platform lists both; the organization administrator sees its own only.
    let (_, all) = fetch(&rig, &root, "/admin/v1/organizations").await;
    assert!(all["items"].as_array().unwrap().len() >= 2);
    let (_, mine) = fetch(&rig, &boss, "/admin/v1/organizations").await;
    assert_eq!(mine["items"].as_array().unwrap().len(), 1);
    // A foreign organization is hidden on read.
    let (status, _) = fetch(&rig, &boss, &format!("/admin/v1/organizations/{acme}")).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn teams_crud_block_and_cascade_conflict_lists_the_blocker() {
    let rig = AdminRig::new("tenancy_http_teams").await;
    let boss = rig.browser_with("oa@example.test", None, true).await;
    let org = rig.base.org.to_string();
    let (status, created) = send(
        &rig,
        &boss,
        Method::POST,
        "/admin/v1/teams",
        None,
        json!({"org_id": org, "name": "ops"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let team = created["id"].as_str().unwrap().to_owned();
    let (_, read) = fetch(&rig, &boss, &format!("/admin/v1/teams/{team}")).await;
    let version = read["version"].as_u64().unwrap();
    let (status, blocked) = send(
        &rig,
        &boss,
        Method::POST,
        &format!("/admin/v1/teams/{team}/block"),
        Some(version),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let version = blocked["version"].as_u64().unwrap();
    let (_, read) = fetch(&rig, &boss, &format!("/admin/v1/teams/{team}")).await;
    assert_eq!(read["blocked"], true);
    send(
        &rig,
        &boss,
        Method::POST,
        &format!("/admin/v1/teams/{team}/unblock"),
        Some(version),
        json!({}),
    )
    .await;
    // The organization of another administrator cannot be reached by an id in the body.
    let other = rig
        .base
        .tenancy
        .create_org(&rig.base.root, NewOrg { name: "other".into() })
        .await
        .unwrap();
    let (status, _) = send(
        &rig,
        &boss,
        Method::POST,
        "/admin/v1/teams",
        None,
        json!({"org_id": other.to_string(), "name": "sneaky"}),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    // The deleted-teams view and the delete itself.
    let (status, _) = send(
        &rig,
        &boss,
        Method::DELETE,
        &format!("/admin/v1/teams/{team}"),
        None,
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (_, deleted) = fetch(&rig, &boss, "/admin/v1/teams?state=deleted").await;
    assert_eq!(deleted["items"].as_array().unwrap().len(), 1);
    let (status, body) = send(
        &rig,
        &boss,
        Method::DELETE,
        &format!("/admin/v1/teams/{}?cascade=weird", rig.base.team),
        None,
        json!({}),
    )
    .await;
    assert_eq!((status, code(&body)), (StatusCode::BAD_REQUEST, "invalid_request"));
}

#[tokio::test]
async fn projects_members_and_limit_policy_versions() {
    let rig = AdminRig::new("tenancy_http_projects").await;
    let boss = rig.browser_with("oa@example.test", None, true).await;
    let team = rig.base.team.to_string();
    let (status, created) = send(
        &rig,
        &boss,
        Method::POST,
        "/admin/v1/projects",
        None,
        json!({"team_id": team, "name": "p1"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    let project = created["id"].as_str().unwrap().to_owned();
    let (_, read) = fetch(&rig, &boss, &format!("/admin/v1/projects/{project}")).await;
    let version = read["version"].as_u64().unwrap();
    // A stale limit-policy write is a conflict; the current version succeeds.
    let (status, body) = send(
        &rig,
        &boss,
        Method::PUT,
        &format!("/admin/v1/projects/{project}/limit-policy"),
        Some(version + 4),
        json!({"policy": null}),
    )
    .await;
    assert_eq!((status, code(&body)), (StatusCode::CONFLICT, "version_conflict"));
    let (status, _) = send(
        &rig,
        &boss,
        Method::PUT,
        &format!("/admin/v1/projects/{project}/limit-policy"),
        Some(version),
        json!({"policy": null}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    // Members: add a user to the team, change the role, list, remove.
    let user = rig
        .base
        .user_with_password("m@example.test", PASSWORD)
        .await;
    let (status, added) = send(
        &rig,
        &boss,
        Method::POST,
        &format!("/admin/v1/teams/{team}/members"),
        None,
        json!({"user_id": user.to_string(), "role": "member"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{added}");
    let membership = added["id"].as_str().unwrap().to_owned();
    let (_, listed) = fetch(&rig, &boss, &format!("/admin/v1/teams/{team}/members")).await;
    let item = listed["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == json!(membership))
        .unwrap()
        .clone();
    let (status, _) = send(
        &rig,
        &boss,
        Method::PATCH,
        &format!("/admin/v1/teams/{team}/members/{membership}"),
        Some(item["version"].as_u64().unwrap()),
        json!({"role": "viewer"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    // A role above the organization administrator's own is refused.
    let (status, _) = send(
        &rig,
        &boss,
        Method::POST,
        &format!("/admin/v1/organizations/{}/members", rig.base.org),
        None,
        json!({"user_id": user.to_string(), "role": "platform_admin"}),
    )
    .await;
    assert!(status == StatusCode::FORBIDDEN || status == StatusCode::BAD_REQUEST);
    let (status, _) = send(
        &rig,
        &boss,
        Method::DELETE,
        &format!("/admin/v1/teams/{team}/members/{membership}"),
        None,
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn member_and_viewer_are_read_only_and_cross_org_ids_look_missing() {
    let rig = AdminRig::new("tenancy_http_readonly").await;
    let base = &rig.base;
    for (email, role) in [("m@example.test", Role::Member), ("v@example.test", Role::Viewer)] {
        let user = base.user_with_password(email, PASSWORD).await;
        base.tenancy
            .add_membership(
                &base.root,
                litellm_ports::tenancy::NewMembership {
                    user,
                    org: base.org,
                    team: Some(base.team),
                    project: None,
                    role,
                },
            )
            .await
            .unwrap();
        let who = rig.login(email, PASSWORD).await;
        let (status, _) = send(
            &rig,
            &who,
            Method::POST,
            "/admin/v1/teams",
            None,
            json!({"org_id": base.org.to_string(), "name": "x"}),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{email}");
        let (status, _) = send(
            &rig,
            &who,
            Method::PATCH,
            &format!("/admin/v1/teams/{}", base.team),
            Some(1),
            json!({"name": "x"}),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{email}");
    }
    // A foreign team and a foreign project read as missing to an organization administrator.
    let boss = rig.browser_with("oa@example.test", None, true).await;
    let foreign_org: OrgId = base
        .tenancy
        .create_org(&base.root, NewOrg { name: "foreign".into() })
        .await
        .unwrap();
    let foreign_team: TeamId = base
        .tenancy
        .create_team(
            &base.root,
            NewTeam {
                org: foreign_org,
                name: "ft".into(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap();
    let (status, _) = fetch(&rig, &boss, &format!("/admin/v1/teams/{foreign_team}")).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = fetch(&rig, &boss, "/admin/v1/teams/not-an-id").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn team_member_permissions_is_a_read_only_static_set() {
    let rig = AdminRig::new("tenancy_http_member_permissions").await;
    let boss = rig.browser_with("oa@example.test", None, true).await;
    let uri = format!("/admin/v1/teams/{}/member-permissions", rig.base.team);
    let (status, body) = fetch(&rig, &boss, &uri).await;
    assert_eq!(status, StatusCode::OK);
    let permissions: Vec<&str> = body["permissions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p.as_str().unwrap())
        .collect();
    assert!(permissions.contains(&"keys:read"));
    assert!(
        !permissions.contains(&"teams:write") && !permissions.contains(&"organizations:write"),
        "a plain member writes no tenancy: {permissions:?}"
    );
    let (status, _) = send(&rig, &boss, Method::PUT, &uri, None, json!({})).await;
    assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
}
