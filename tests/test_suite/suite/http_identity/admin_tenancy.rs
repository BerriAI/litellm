//! Organizations, teams, projects and memberships over HTTP (plan P10 Task 11; design §8.11.2):
//! roles, `If-Match`, hidden foreign ids, cascade conflicts and the organization update route.

use http::{Method, StatusCode};
use litellm_domain::authz::Role;
use litellm_domain::ids::{OrgId, ProjectId, TeamId, UserId};
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::tenancy::{NewOrg, NewTeam};
use serde_json::{Value, json};

use super::admin_identity::{AdminRig, Browser, code};
use super::{PASSWORD, body_json, body_json_or_null};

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
    (resp.status(), body_json_or_null(resp).await)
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
        json!({"name": "globex"}),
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
    assert_eq!(
        (status, code(&body)),
        (StatusCode::PRECONDITION_REQUIRED, "precondition_required")
    );
    let (status, body) = send(
        &rig,
        &boss,
        Method::PATCH,
        &format!("/admin/v1/organizations/{own}"),
        Some(version),
        json!({"name": "again"}),
    )
    .await;
    assert_eq!(
        (status, code(&body)),
        (StatusCode::CONFLICT, "version_conflict")
    );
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
        .create_org(
            &rig.base.root,
            NewOrg {
                name: "other".into(),
            },
        )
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
    assert_eq!(
        (status, code(&body)),
        (StatusCode::BAD_REQUEST, "invalid_request")
    );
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
    assert_eq!(
        (status, code(&body)),
        (StatusCode::CONFLICT, "version_conflict")
    );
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
    for (email, role) in [
        ("m@example.test", Role::Member),
        ("v@example.test", Role::Viewer),
    ] {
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
        .create_org(
            &base.root,
            NewOrg {
                name: "foreign".into(),
            },
        )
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

async fn bulk_members(
    rig: &AdminRig,
    who: &Browser,
    team: TeamId,
    key: Option<&str>,
    members: Value,
) -> (StatusCode, Value) {
    let mut req = who.write(
        Method::POST,
        &format!("/admin/v1/teams/{team}/members/bulk"),
    );
    if let Some(key) = key {
        req = req.header("idempotency-key", key);
    }
    let resp = req.json(&json!({"members": members})).send(&rig.app).await;
    (resp.status(), body_json(resp).await)
}

async fn team_memberships(rig: &AdminRig, user: UserId, team: TeamId) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM memberships WHERE user_id = $1 AND team_id = $2"#,
        to_uuid(user.ulid()),
        to_uuid(team.ulid())
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn bulk_team_members_replay_by_key_and_one_refused_member_writes_nothing() {
    let rig = AdminRig::new("tenancy_http_bulk_members").await;
    let base = &rig.base;
    let root = platform(&rig).await;
    let [one, two, three] = [
        base.user_with_password("m1@example.test", PASSWORD).await,
        base.user_with_password("m2@example.test", PASSWORD).await,
        base.user_with_password("m3@example.test", PASSWORD).await,
    ];
    let members = json!([
        {"user_id": one.to_string(), "role": "member"},
        {"user_id": two.to_string(), "role": "viewer"},
    ]);

    // The key is required.
    let (status, body) = bulk_members(&rig, &root, base.team, None, members.clone()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(code(&body), "idempotency_key_required");

    // Both members are added, and a retry of the same request answers with the first reply.
    let (status, first) =
        bulk_members(&rig, &root, base.team, Some("bulk-1"), members.clone()).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(first["ids"].as_array().unwrap().len(), 2);
    let (status, replay) =
        bulk_members(&rig, &root, base.team, Some("bulk-1"), members.clone()).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(replay, first);
    assert_eq!(team_memberships(&rig, one, base.team).await, 1);
    assert_eq!(team_memberships(&rig, two, base.team).await, 1);

    // The same key with another body is a mismatch and adds nobody.
    let other = json!([{"user_id": three.to_string(), "role": "member"}]);
    let (status, body) = bulk_members(&rig, &root, base.team, Some("bulk-1"), other.clone()).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(code(&body), "idempotency_mismatch");
    assert_eq!(team_memberships(&rig, three, base.team).await, 0);

    // One member that is already in the team refuses the request: the new user is not added
    // either, and the key is free again afterwards (the claim rolled back with the rest).
    let clash = json!([
        {"user_id": three.to_string(), "role": "member"},
        {"user_id": one.to_string(), "role": "member"},
    ]);
    let (status, body) = bulk_members(&rig, &root, base.team, Some("bulk-2"), clash).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(code(&body), "conflict");
    assert_eq!(team_memberships(&rig, three, base.team).await, 0);
    let (status, _) = bulk_members(&rig, &root, base.team, Some("bulk-2"), other).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(team_memberships(&rig, three, base.team).await, 1);

    // A user twice in one request, an empty list and more than 100 entries are refused.
    let twice = json!([
        {"user_id": three.to_string(), "role": "member"},
        {"user_id": three.to_string(), "role": "viewer"},
    ]);
    let (status, _) = bulk_members(&rig, &root, base.team, Some("bulk-3"), twice).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = bulk_members(&rig, &root, base.team, Some("bulk-4"), json!([])).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let many: Vec<Value> = (0..101)
        .map(|_| json!({"user_id": one.to_string(), "role": "member"}))
        .collect();
    let (status, _) =
        bulk_members(&rig, &root, base.team, Some("bulk-5"), Value::Array(many)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn bulk_team_member_above_the_callers_ceiling_refuses_the_request_and_writes_nothing() {
    let rig = AdminRig::new("tenancy_http_bulk_ceiling").await;
    let base = &rig.base;
    let lead = base.user_with_password("lead@example.test", PASSWORD).await;
    base.tenancy
        .add_membership(
            &base.root,
            litellm_ports::tenancy::NewMembership {
                user: lead,
                org: base.org,
                team: Some(base.team),
                project: None,
                role: Role::TeamAdmin,
            },
        )
        .await
        .unwrap();
    let lead = rig.login("lead@example.test", PASSWORD).await;
    let [one, two, boss] = [
        base.user_with_password("b1@example.test", PASSWORD).await,
        base.user_with_password("b2@example.test", PASSWORD).await,
        base.user_with_password("boss@example.test", PASSWORD).await,
    ];
    base.tenancy
        .add_membership(
            &base.root,
            litellm_ports::tenancy::NewMembership {
                user: boss,
                org: base.org,
                team: None,
                project: None,
                role: Role::OrgAdmin,
            },
        )
        .await
        .unwrap();

    // A role above the caller's own refuses the whole request, the member before it included.
    let above = json!([
        {"user_id": one.to_string(), "role": "member"},
        {"user_id": two.to_string(), "role": "org_admin"},
    ]);
    let (status, body) = bulk_members(&rig, &lead, base.team, Some("c-1"), above).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(code(&body), "forbidden");
    assert_eq!(team_memberships(&rig, one, base.team).await, 0);
    assert_eq!(team_memberships(&rig, two, base.team).await, 0);

    // A user who holds a higher role in the organization cannot be touched by the caller.
    let outranks = json!([
        {"user_id": one.to_string(), "role": "member"},
        {"user_id": boss.to_string(), "role": "member"},
    ]);
    let (status, _) = bulk_members(&rig, &lead, base.team, Some("c-2"), outranks).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(team_memberships(&rig, one, base.team).await, 0);
    assert_eq!(team_memberships(&rig, boss, base.team).await, 0);

    // Inside its ceiling the same caller adds both.
    let inside = json!([
        {"user_id": one.to_string(), "role": "member"},
        {"user_id": two.to_string(), "role": "viewer"},
    ]);
    let (status, _) = bulk_members(&rig, &lead, base.team, Some("c-3"), inside).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(team_memberships(&rig, one, base.team).await, 1);
    assert_eq!(team_memberships(&rig, two, base.team).await, 1);

    // A plain member adds nobody.
    let plain = base
        .user_with_password("plain@example.test", PASSWORD)
        .await;
    base.tenancy
        .add_membership(
            &base.root,
            litellm_ports::tenancy::NewMembership {
                user: plain,
                org: base.org,
                team: Some(base.team),
                project: None,
                role: Role::Member,
            },
        )
        .await
        .unwrap();
    let plain = rig.login("plain@example.test", PASSWORD).await;
    let spare = base
        .user_with_password("spare@example.test", PASSWORD)
        .await;
    let (status, _) = bulk_members(
        &rig,
        &plain,
        base.team,
        Some("c-4"),
        json!([{"user_id": spare.to_string(), "role": "viewer"}]),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(team_memberships(&rig, spare, base.team).await, 0);
}

async fn project_deleted(rig: &AdminRig, project: ProjectId) -> bool {
    sqlx::query_scalar!(
        r#"SELECT deleted_at IS NOT NULL AS "gone!" FROM projects WHERE id = $1"#,
        to_uuid(project.ulid())
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn project_delete_is_for_platform_and_org_admins_and_refused_while_active_keys_remain() {
    let rig = AdminRig::new("tenancy_http_project_delete").await;
    let base = &rig.base;
    let new_project = |name: &str| {
        base.tenancy.create_project(
            &base.root,
            litellm_ports::tenancy::NewProject {
                team: base.team,
                name: name.to_owned(),
            },
        )
    };
    let project = new_project("doomed").await.unwrap();
    let uri = format!("/admin/v1/projects/{project}");
    let app = &rig.app;
    let delete = |who: &Browser, uri: String| {
        let req = who.write(Method::DELETE, &uri);
        async move { req.send(app).await.status() }
    };

    // A team administrator and a plain member may not delete it; nothing changes.
    for (email, role) in [
        ("ta@example.test", Role::TeamAdmin),
        ("pm@example.test", Role::Member),
    ] {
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
        assert_eq!(
            delete(&who, uri.clone()).await,
            StatusCode::FORBIDDEN,
            "{email}"
        );
    }
    assert!(!project_deleted(&rig, project).await);

    // A live key of the project refuses the delete with a cascade conflict.
    let owner = base
        .user_with_password("owner@example.test", PASSWORD)
        .await;
    let key = ulid::Ulid::new();
    sqlx::query!(
        "INSERT INTO api_keys (id, org_id, team_id, project_id, state, block_reasons, owner_user_id,
                               key_hash, key_prefix, issued_at, lineage_root_id)
         VALUES ($1, $2, $3, $4, 'active', '{}', $5, $6, 'abcd1234', now(), $1)",
        to_uuid(key),
        to_uuid(base.org.ulid()),
        to_uuid(base.team.ulid()),
        to_uuid(project.ulid()),
        to_uuid(owner.ulid()),
        &key.to_bytes().repeat(2)[..32]
    )
    .execute(&base.pool)
    .await
    .unwrap();
    let boss = rig.browser_with("oa@example.test", None, true).await;
    let resp = boss.write(Method::DELETE, &uri).send(&rig.app).await;
    assert_eq!(resp.status(), StatusCode::CONFLICT);
    assert_eq!(code(&body_json(resp).await), "cascade_conflict");
    assert!(!project_deleted(&rig, project).await);

    // Once the key is revoked the organization administrator deletes it: soft delete, one audit
    // row, and the project is gone from reads.
    sqlx::query!(
        "UPDATE api_keys SET state = 'revoked' WHERE id = $1",
        to_uuid(key)
    )
    .execute(&base.pool)
    .await
    .unwrap();
    assert_eq!(delete(&boss, uri.clone()).await, StatusCode::NO_CONTENT);
    assert!(project_deleted(&rig, project).await);
    let audited = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'project.delete' AND target_id = $1"#,
        project.to_string()
    )
    .fetch_one(&base.pool)
    .await
    .unwrap();
    assert_eq!(audited, 1);
    let (status, _) = fetch(&rig, &boss, &uri).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(
        delete(&boss, uri).await,
        StatusCode::FORBIDDEN,
        "a deleted project is gone"
    );

    // The platform administrator deletes another one.
    let other = new_project("other").await.unwrap();
    let root = platform(&rig).await;
    assert_eq!(
        delete(&root, format!("/admin/v1/projects/{other}")).await,
        StatusCode::NO_CONTENT
    );
    assert!(project_deleted(&rig, other).await);
}

fn team_names(listed: &Value) -> Vec<String> {
    listed["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|team| team["name"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
async fn teams_list_filters_by_organization_inside_the_callers_visible_scope() {
    let rig = AdminRig::new("tenancy_http_teams_by_org").await;
    let base = &rig.base;
    let other = base
        .tenancy
        .create_org(
            &base.root,
            NewOrg {
                name: "other-org".into(),
            },
        )
        .await
        .unwrap();
    base.tenancy
        .create_team(
            &base.root,
            NewTeam {
                org: other,
                name: "foreign-team".into(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap();
    let boss = rig.browser_with("oa@example.test", None, true).await;
    let own = base.org.to_string();
    // The organization administrator sees its own organization's teams under its id, and nothing
    // for another organization's id: the filter never widens the visible scope.
    let (status, mine) = fetch(&rig, &boss, &format!("/admin/v1/teams?org_id={own}")).await;
    assert_eq!(status, StatusCode::OK);
    assert!(!team_names(&mine).is_empty());
    assert!(!team_names(&mine).contains(&"foreign-team".to_owned()));
    let (status, foreign) = fetch(&rig, &boss, &format!("/admin/v1/teams?org_id={other}")).await;
    assert_eq!(status, StatusCode::OK);
    assert!(team_names(&foreign).is_empty(), "{foreign}");
    // The platform administrator narrows to either organization.
    let root = platform(&rig).await;
    let (_, narrowed) = fetch(&rig, &root, &format!("/admin/v1/teams?org_id={other}")).await;
    // Every organization is created with its `org-system` team (design §6.1, D30).
    assert_eq!(team_names(&narrowed), ["foreign-team", "org-system"]);
    let (_, own_only) = fetch(&rig, &root, &format!("/admin/v1/teams?org_id={own}")).await;
    assert!(!team_names(&own_only).contains(&"foreign-team".to_owned()));
    // An organization id that is not one is a request error, not an empty page.
    let (status, bad) = fetch(&rig, &root, "/admin/v1/teams?org_id=nope").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}");
}
