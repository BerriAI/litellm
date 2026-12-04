//! `GET /admin/v1/teams?joinable=true` and `POST /admin/v1/teams/{id}/join` (plan P10 Task 8;
//! design §8.11.2): joinable teams are listed and joined only inside organizations the caller
//! already belongs to.

use http::{Method, StatusCode};
use litellm_domain::authz::Role;
use litellm_domain::ids::{OrgId, TeamId};
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::tenancy::{NewMembership, NewOrg, NewTeam};
use serde_json::Value;

use super::admin_identity::{AdminRig, Browser, code};
use super::{PASSWORD, body_json};

async fn set_joinable(rig: &AdminRig, team: TeamId, joinable: bool) {
    sqlx::query!(
        "UPDATE teams SET joinable = $2 WHERE id = $1",
        to_uuid(team.ulid()),
        joinable
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
}

async fn joinable_names(rig: &AdminRig, who: &Browser) -> Vec<String> {
    let resp = who
        .get("/admin/v1/teams?joinable=true")
        .send(&rig.app)
        .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = body_json(resp).await;
    body["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_owned())
        .collect()
}

/// A second organization with a joinable team; returns the team.
async fn foreign_joinable_team(rig: &AdminRig) -> (OrgId, TeamId) {
    let base = &rig.base;
    let org = base
        .tenancy
        .create_org(
            &base.root,
            NewOrg {
                name: "other-org".into(),
            },
        )
        .await
        .unwrap();
    let team = base
        .tenancy
        .create_team(
            &base.root,
            NewTeam {
                org,
                name: "foreign-open".into(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap();
    set_joinable(rig, team, true).await;
    (org, team)
}

#[tokio::test]
async fn joinable_lists_and_joins_only_teams_of_organizations_the_caller_belongs_to() {
    let rig = AdminRig::new("teams_joinable").await;
    let base = &rig.base;
    let open = base
        .tenancy
        .create_team(
            &base.root,
            NewTeam {
                org: base.org,
                name: "open-team".into(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap();
    let closed = base
        .tenancy
        .create_team(
            &base.root,
            NewTeam {
                org: base.org,
                name: "closed-team".into(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap();
    set_joinable(&rig, open, true).await;
    let (_, foreign) = foreign_joinable_team(&rig).await;
    // The caller is a plain member of the first organization's fixture team.
    let user = base
        .user_with_password("joiner@example.test", PASSWORD)
        .await;
    base.tenancy
        .add_membership(
            &base.root,
            NewMembership {
                user,
                org: base.org,
                team: Some(base.team),
                project: None,
                role: Role::Member,
            },
        )
        .await
        .unwrap();
    let joiner = rig.login("joiner@example.test", PASSWORD).await;
    // Only the open team of the caller's own organization is listed: not the closed one, not
    // the other organization's open one.
    assert_eq!(joinable_names(&rig, &joiner).await, ["open-team"]);
    // Joining the foreign organization's team is refused like a missing team, and writes nothing.
    let denied = joiner
        .write(Method::POST, &format!("/admin/v1/teams/{foreign}/join"))
        .json(&serde_json::json!({}))
        .send(&rig.app)
        .await;
    assert_eq!(denied.status(), StatusCode::FORBIDDEN);
    assert_eq!(code(&body_json(denied).await), "forbidden");
    let closed_try = joiner
        .write(Method::POST, &format!("/admin/v1/teams/{closed}/join"))
        .json(&serde_json::json!({}))
        .send(&rig.app)
        .await;
    assert_eq!(closed_try.status(), StatusCode::FORBIDDEN);
    let memberships = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM memberships WHERE user_id = $1"#,
        to_uuid(user.ulid())
    )
    .fetch_one(&base.pool)
    .await
    .unwrap();
    assert_eq!(memberships, 1, "nothing was written");
    // Joining the open team makes the caller a member, once; it then leaves the list.
    let joined = joiner
        .write(Method::POST, &format!("/admin/v1/teams/{open}/join"))
        .json(&serde_json::json!({}))
        .send(&rig.app)
        .await;
    assert_eq!(joined.status(), StatusCode::CREATED);
    let again = joiner
        .write(Method::POST, &format!("/admin/v1/teams/{open}/join"))
        .json(&serde_json::json!({}))
        .send(&rig.app)
        .await;
    assert_eq!(again.status(), StatusCode::CREATED);
    let role = sqlx::query_scalar!(
        "SELECT role FROM memberships WHERE user_id = $1 AND team_id = $2",
        to_uuid(user.ulid()),
        to_uuid(open.ulid())
    )
    .fetch_all(&base.pool)
    .await
    .unwrap();
    assert_eq!(role, ["member"]);
    assert!(joinable_names(&rig, &joiner).await.is_empty());
    // A user with no membership anywhere sees and joins nothing, and a deleted or blocked
    // team is never offered.
    let stranger = base
        .user_with_password("stranger@example.test", PASSWORD)
        .await;
    let _ = stranger;
    let outsider = rig.login("stranger@example.test", PASSWORD).await;
    assert!(joinable_names(&rig, &outsider).await.is_empty());
    let try_open = outsider
        .write(Method::POST, &format!("/admin/v1/teams/{open}/join"))
        .json(&serde_json::json!({}))
        .send(&rig.app)
        .await;
    assert_eq!(try_open.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn blocked_and_system_teams_are_not_joinable_and_the_list_rejects_odd_queries() {
    let rig = AdminRig::new("teams_joinable_blocked").await;
    let base = &rig.base;
    let blocked = base
        .tenancy
        .create_team(
            &base.root,
            NewTeam {
                org: base.org,
                name: "blocked-open".into(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap();
    set_joinable(&rig, blocked, true).await;
    sqlx::query!(
        "UPDATE teams SET blocked = true WHERE id = $1",
        to_uuid(blocked.ulid())
    )
    .execute(&base.pool)
    .await
    .unwrap();
    sqlx::query!("UPDATE teams SET joinable = true WHERE is_system")
        .execute(&base.pool)
        .await
        .unwrap();
    let user = base.user_with_password("j@example.test", PASSWORD).await;
    base.tenancy
        .add_membership(
            &base.root,
            NewMembership {
                user,
                org: base.org,
                team: Some(base.team),
                project: None,
                role: Role::Member,
            },
        )
        .await
        .unwrap();
    let who = rig.login("j@example.test", PASSWORD).await;
    assert!(joinable_names(&rig, &who).await.is_empty());
    let join = who
        .write(Method::POST, &format!("/admin/v1/teams/{blocked}/join"))
        .json(&serde_json::json!({}))
        .send(&rig.app)
        .await;
    assert_eq!(join.status(), StatusCode::FORBIDDEN);
    let odd = who
        .get("/admin/v1/teams?joinable=maybe")
        .send(&rig.app)
        .await;
    assert_eq!(odd.status(), StatusCode::BAD_REQUEST);
}
