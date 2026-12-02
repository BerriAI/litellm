//! `/admin/v1/workflows/runs*` and `/admin/v1/compliance/{regulation}` (design §8.11.6, §8.11.7,
//! §8.23.14, §8.23.22) over the real authentication chain and the rig's PostgreSQL: who reads which
//! run, what a compliance check is rebuilt from, and that a request the caller may not read is as
//! absent as one that does not exist.

use http::StatusCode;
use litellm_domain::authz::Role;
use serde_json::Value;
use sqlx::PgPool;
use sqlx::types::Uuid;
use ulid::Ulid;

use super::admin_identity::{AdminRig, Browser};
use super::admin_spend::{foreign_team, member};
use super::body_json;

async fn read(rig: &AdminRig, who: &Browser, uri: &str) -> (StatusCode, Value) {
    let resp = who.get(uri).send(&rig.app).await;
    let status = resp.status();
    (status, body_json(resp).await)
}

async fn run(pool: &PgPool, org: Uuid, team: Uuid, owner: &str, kind: &str, status: &str) -> Uuid {
    let id = Uuid::from(Ulid::new());
    sqlx::query!(
        "INSERT INTO workflow_runs
           (id, org_id, team_id, owner_principal, session_id, workflow_type, status)
         VALUES ($1, $2, $3, $4, $5, $6, $7)",
        id,
        org,
        team,
        owner,
        format!("wfs_{id}"),
        kind,
        status
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn workflow_event(pool: &PgPool, run: Uuid, sequence: i64, kind: &str) {
    sqlx::query!(
        "INSERT INTO workflow_events (id, run_id, event_type, step_name, sequence_number)
         VALUES ($1, $2, $3, 'step-1', $4)",
        Uuid::from(Ulid::new()),
        run,
        kind,
        sequence
    )
    .execute(pool)
    .await
    .unwrap();
}

async fn workflow_message(pool: &PgPool, run: Uuid, sequence: i64, content: &str) {
    sqlx::query!(
        "INSERT INTO workflow_messages (id, run_id, role, content, sequence_number)
         VALUES ($1, $2, 'user', $3, $4)",
        Uuid::from(Ulid::new()),
        run,
        content,
        sequence
    )
    .execute(pool)
    .await
    .unwrap();
}

fn run_ids(body: &Value) -> Vec<String> {
    body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|run| run["run_id"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
async fn an_org_admin_reads_its_organizations_runs_events_and_messages_and_no_other() {
    let rig = AdminRig::new("workflows_admin_org").await;
    rig.bootstrap().await;
    let admin = rig
        .browser_with("oa-workflows@example.test", None, true)
        .await;
    let (org, team) = (
        Uuid::from(rig.base.org.ulid()),
        Uuid::from(rig.base.team.ulid()),
    );
    let (other_org, other_team) = foreign_team(&rig).await;
    let pool = &rig.base.pool;
    let triage = run(pool, org, team, "service_account:sa-1", "triage", "pending").await;
    let review = run(pool, org, team, "user:someone", "review", "failed").await;
    let foreign = run(
        pool,
        Uuid::from(other_org.ulid()),
        Uuid::from(other_team.ulid()),
        "service_account:sa-2",
        "triage",
        "pending",
    )
    .await;
    workflow_event(pool, triage, 1, "step.started").await;
    workflow_event(pool, triage, 2, "step.progress").await;
    workflow_message(pool, triage, 1, "first").await;
    workflow_message(pool, triage, 2, "second").await;

    let (status, listed) = read(&rig, &admin, "/admin/v1/workflows/runs").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        run_ids(&listed),
        [
            Ulid::from(review).to_string(),
            Ulid::from(triage).to_string()
        ],
        "the organization's two runs, newest first, and not the other organization's"
    );
    assert_eq!(listed["data"][0]["workflow_type"], "review", "newest first");
    assert_eq!(listed["data"][1]["created_by"], "service_account:sa-1");

    let (_, by_type) = read(
        &rig,
        &admin,
        "/admin/v1/workflows/runs?workflow_type=triage",
    )
    .await;
    assert_eq!(run_ids(&by_type).len(), 1);
    let (_, by_status) = read(
        &rig,
        &admin,
        "/admin/v1/workflows/runs?status=failed,nonsense",
    )
    .await;
    assert_eq!(by_status["data"][0]["workflow_type"], "review");
    assert_eq!(run_ids(&by_status).len(), 1);

    let detail_uri = format!("/admin/v1/workflows/runs/{}", Ulid::from(triage));
    let (status, detail) = read(&rig, &admin, &detail_uri).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(detail["workflow_type"], "triage");
    assert_eq!(detail["events"].as_array().unwrap().len(), 1);
    assert_eq!(
        detail["events"][0]["sequence_number"], 2,
        "the latest event"
    );
    let (_, events) = read(&rig, &admin, &format!("{detail_uri}/events")).await;
    let sequences: Vec<i64> = events["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|event| event["sequence_number"].as_i64().unwrap())
        .collect();
    assert_eq!(sequences, [1, 2]);
    let (_, messages) = read(&rig, &admin, &format!("{detail_uri}/messages")).await;
    assert_eq!(messages["data"][1]["content"], "second");

    let foreign_uri = format!("/admin/v1/workflows/runs/{}", Ulid::from(foreign));
    for suffix in ["", "/events", "/messages"] {
        assert_eq!(
            read(&rig, &admin, &format!("{foreign_uri}{suffix}"))
                .await
                .0,
            StatusCode::NOT_FOUND,
            "{suffix}"
        );
    }
    assert_eq!(
        read(&rig, &admin, "/admin/v1/workflows/runs/not-an-id")
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    for query in ["limit=0", "limit=251", "limit=abc"] {
        assert_eq!(
            read(&rig, &admin, &format!("/admin/v1/workflows/runs?{query}"))
                .await
                .0,
            StatusCode::BAD_REQUEST,
            "{query}"
        );
    }
    assert_eq!(
        read(&rig, &admin, &format!("{detail_uri}/events?limit=501"))
            .await
            .0,
        StatusCode::BAD_REQUEST
    );
}

#[tokio::test]
async fn a_member_reads_only_its_own_runs_and_a_viewer_or_a_roleless_user_none() {
    let rig = AdminRig::new("workflows_admin_member").await;
    rig.bootstrap().await;
    let (org, team) = (
        Uuid::from(rig.base.org.ulid()),
        Uuid::from(rig.base.team.ulid()),
    );
    let (member_browser, user, _) = member(
        &rig,
        "member-workflows@example.test",
        Role::Member,
        Some(rig.base.team),
    )
    .await;
    let (viewer, _, _) = member(
        &rig,
        "viewer-workflows@example.test",
        Role::Viewer,
        Some(rig.base.team),
    )
    .await;
    let plain = rig
        .browser_with("plain-workflows@example.test", None, false)
        .await;
    let pool = &rig.base.pool;
    let mine = run(pool, org, team, &format!("user:{user}"), "mine", "pending").await;
    let theirs = run(pool, org, team, "user:someone-else", "theirs", "pending").await;

    let (status, listed) = read(&rig, &member_browser, "/admin/v1/workflows/runs").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(listed["data"].as_array().unwrap().len(), 1, "{listed}");
    assert_eq!(listed["data"][0]["workflow_type"], "mine");
    let mine_uri = format!("/admin/v1/workflows/runs/{}", Ulid::from(mine));
    let theirs_uri = format!("/admin/v1/workflows/runs/{}", Ulid::from(theirs));
    assert_eq!(
        read(&rig, &member_browser, &mine_uri).await.0,
        StatusCode::OK
    );
    for suffix in ["", "/events", "/messages"] {
        assert_eq!(
            read(&rig, &member_browser, &format!("{theirs_uri}{suffix}"))
                .await
                .0,
            StatusCode::NOT_FOUND,
            "{suffix}"
        );
    }
    for browser in [&viewer, &plain] {
        for uri in ["/admin/v1/workflows/runs", mine_uri.as_str()] {
            assert_eq!(
                read(&rig, browser, uri).await.0,
                StatusCode::FORBIDDEN,
                "{uri}"
            );
        }
    }
}

/// A settled spend event of `org`/`team` for `request`, with the user and the requested group.
async fn spend_event(
    pool: &PgPool,
    request: Ulid,
    org: Uuid,
    team: Uuid,
    user: Option<Uuid>,
    group: Option<Uuid>,
) {
    sqlx::query!(
        "INSERT INTO spend_events
           (event_at, event_id, operation_id, request_id, attempt_index, part_index, slot, role,
            origin, org_id, team_id, user_id, requested_group_id, resource_kind, resource_id,
            charge_policy, status, catalog_version_id, overrides_revision, cost, price_missing,
            detail, cost_breakdown)
         VALUES (now(), $1, $2, $3, 0, 0, 0, 'primary', 'user', $4, $5, $6, $7, 'model_group', $8,
                 'billable', 'settled', $9, 0, 1.5, false, '{}', '{}')",
        Uuid::from(Ulid::new()),
        Uuid::from(Ulid::new()),
        Uuid::from(request),
        org,
        team,
        user,
        group,
        Uuid::from_u128(1),
        Uuid::from(Ulid::new())
    )
    .execute(pool)
    .await
    .unwrap();
}

async fn guardrail_run(pool: &PgPool, request: Ulid, org: Uuid, mode: &str, status: &str) {
    sqlx::query!(
        "INSERT INTO guardrail_results (request_id, guardrail_id, mode, status, duration_ms, org_id)
         VALUES ($1, $2, $3, $4, 5, $5)",
        Uuid::from(request),
        Uuid::from(Ulid::new()),
        mode,
        status,
        org
    )
    .execute(pool)
    .await
    .unwrap();
}

async fn model_group(pool: &PgPool, name: &str) -> Uuid {
    let id = Uuid::from(Ulid::new());
    sqlx::query!(
        "INSERT INTO model_groups (id, name) VALUES ($1, $2)",
        id,
        name
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

fn details(report: &Value) -> Vec<String> {
    report["checks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|check| check["detail"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
async fn a_check_is_rebuilt_from_the_spend_events_and_the_stored_guardrail_runs() {
    let rig = AdminRig::new("compliance_admin_rebuild").await;
    rig.bootstrap().await;
    let admin = rig
        .browser_with("oa-compliance@example.test", None, true)
        .await;
    let (org, team) = (
        Uuid::from(rig.base.org.ulid()),
        Uuid::from(rig.base.team.ulid()),
    );
    let pool = &rig.base.pool;
    let group = model_group(pool, "gpt-check").await;
    let user = Uuid::from(Ulid::new());

    let full = Ulid::new();
    spend_event(pool, full, org, team, Some(user), Some(group)).await;
    guardrail_run(pool, full, org, "pre_call", "success").await;
    guardrail_run(pool, full, org, "post_call", "intervened").await;
    guardrail_run(pool, full, org, "pre_call", "not_run").await;

    let (status, gdpr) = read(
        &rig,
        &admin,
        &format!("/admin/v1/compliance/gdpr?request_id=req_{full}"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{gdpr}");
    assert_eq!(gdpr["regulation"], "GDPR");
    assert_eq!(gdpr["compliant"], true);
    assert_eq!(
        details(&gdpr),
        [
            "1 pre-call guardrail(s) protect data",
            "No sensitive data detected",
            "All required audit fields present"
        ]
    );
    let (_, eu) = read(
        &rig,
        &admin,
        &format!("/admin/v1/compliance/eu-ai-act?request_id=req_{full}"),
    )
    .await;
    assert_eq!(eu["regulation"], "EU AI Act");
    assert_eq!(eu["compliant"], true);
    assert_eq!(
        details(&eu),
        [
            "2 guardrail(s) applied",
            "1 pre-call guardrail(s) screened content",
            "All required audit fields present"
        ]
    );

    let bare = Ulid::new();
    spend_event(pool, bare, org, team, Some(user), None).await;
    let (_, report) = read(
        &rig,
        &admin,
        &format!("/admin/v1/compliance/eu-ai-act?request_id=req_{bare}"),
    )
    .await;
    assert_eq!(report["compliant"], false);
    assert_eq!(
        details(&report),
        [
            "No guardrails applied",
            "No pre-call screening applied",
            "Missing: model, guardrail_results"
        ]
    );

    let intervened = Ulid::new();
    spend_event(pool, intervened, org, team, Some(user), Some(group)).await;
    guardrail_run(pool, intervened, org, "pre_call", "intervened").await;
    let failed = Ulid::new();
    spend_event(pool, failed, org, team, Some(user), Some(group)).await;
    guardrail_run(pool, failed, org, "pre_call", "failed_closed").await;
    let (_, blocked) = read(
        &rig,
        &admin,
        &format!("/admin/v1/compliance/gdpr?request_id=req_{intervened}"),
    )
    .await;
    assert_eq!(blocked["checks"][1]["passed"], true);
    assert_eq!(
        blocked["checks"][1]["detail"],
        "Guardrail intervened to protect sensitive data"
    );
    let (_, unanswered) = read(
        &rig,
        &admin,
        &format!("/admin/v1/compliance/gdpr?request_id=req_{failed}"),
    )
    .await;
    assert_eq!(unanswered["checks"][1]["passed"], false);
    assert_eq!(
        unanswered["checks"][1]["detail"], "No pre-call guardrails to protect sensitive data",
        "a guardrail that failed to respond is neither an intervention nor a pass"
    );
}

#[tokio::test]
async fn a_check_follows_the_visibility_of_spend_events() {
    let rig = AdminRig::new("compliance_admin_scope").await;
    rig.bootstrap().await;
    let admin = rig
        .browser_with("oa-compliance-scope@example.test", None, true)
        .await;
    let plain = rig
        .browser_with("plain-compliance@example.test", None, false)
        .await;
    let (org, team) = (
        Uuid::from(rig.base.org.ulid()),
        Uuid::from(rig.base.team.ulid()),
    );
    let (other_org, other_team) = foreign_team(&rig).await;
    let (other_org, other_team) = (Uuid::from(other_org.ulid()), Uuid::from(other_team.ulid()));
    let pool = &rig.base.pool;

    let mine = Ulid::new();
    spend_event(pool, mine, org, team, None, None).await;
    // A guardrail row of another organization under the same request id is not this request's.
    guardrail_run(pool, mine, other_org, "pre_call", "success").await;
    let theirs = Ulid::new();
    spend_event(pool, theirs, other_org, other_team, None, None).await;
    guardrail_run(pool, theirs, other_org, "pre_call", "success").await;

    let (status, own) = read(
        &rig,
        &admin,
        &format!("/admin/v1/compliance/gdpr?request_id=req_{mine}"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        own["checks"][0]["detail"],
        "No pre-call data protection applied"
    );
    assert_eq!(
        read(
            &rig,
            &admin,
            &format!("/admin/v1/compliance/gdpr?request_id=req_{theirs}")
        )
        .await
        .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        read(
            &rig,
            &admin,
            &format!("/admin/v1/compliance/gdpr?request_id=req_{}", Ulid::new())
        )
        .await
        .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        read(
            &rig,
            &plain,
            &format!("/admin/v1/compliance/gdpr?request_id=req_{mine}")
        )
        .await
        .0,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        read(
            &rig,
            &admin,
            &format!("/admin/v1/compliance/hipaa?request_id=req_{mine}")
        )
        .await
        .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        read(&rig, &admin, "/admin/v1/compliance/gdpr").await.0,
        StatusCode::BAD_REQUEST
    );
}
