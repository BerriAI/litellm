//! External log replay, `POST /admin/v1/external-logs` (design §8.19.5, ruling 53; legacy
//! `/v1/rust_control_plane/logs`): platform_admin only, allowlisted fields only, one audit row per
//! request, never a ledger row.

use http::{Method, StatusCode};
use litellm_domain::authz::Role;
use litellm_domain::ids::{OrgId, TeamId};
use litellm_domain::oauth::scope::OAuthScope;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::tenancy::{NewMembership, NewUser};
use serde_json::{Value, json};
use ulid::Ulid;

use super::admin_gateway_tokens::cli_token;
use super::admin_identity::{AdminRig, code};
use super::body_json;

const URI: &str = "/admin/v1/external-logs";

fn payload(org: Option<String>, team: Option<String>) -> Value {
    json!({
        "id": "chatcmpl-1",
        "trace_id": "trace-1",
        "call_type": "acompletion",
        "stream": false,
        "status": "success",
        "custom_llm_provider": "openai",
        "model": "gpt-4o",
        "model_group": "gpt-4o",
        "startTime": 1764900000.0,
        "endTime": 1764900001.5,
        "prompt_tokens": 12,
        "completion_tokens": 3,
        "total_tokens": 15,
        "response_cost": 0.00042,
        "request_tags": ["replayed"],
        "messages": [{"role": "user", "content": "a secret prompt"}],
        "response": {"choices": [{"message": {"content": "a secret answer"}}]},
        "api_base": "https://internal.example.test/v1",
        "requester_ip_address": "203.0.113.9",
        "hidden_params": {"api_key": "sk-hidden"},
        "metadata": {
            "user_api_key_hash": "hash-1",
            "user_api_key_alias": "alias-1",
            "user_api_key_org_id": org,
            "user_api_key_team_id": team,
            "spend_logs_metadata": {"note": "never copied"},
        },
    })
}

async fn audit_details(rig: &AdminRig) -> Vec<Value> {
    sqlx::query_scalar!(
        "SELECT details FROM audit_log WHERE action = 'external_logs.ingest' ORDER BY at"
    )
    .fetch_all(&rig.base.pool)
    .await
    .unwrap()
}

async fn ledger_rows(rig: &AdminRig) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT (SELECT count(*) FROM spend_events) + (SELECT count(*) FROM request_logs) AS "n!""#
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn accepted_records_become_allowlisted_events_and_each_refused_record_is_named() {
    let rig = AdminRig::new("external_logs_ingest").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let org = rig.base.org.to_string();
    let team = rig.base.team.to_string();
    let unknown_org = OrgId::new(Ulid::new()).to_string();
    let unknown_team = TeamId::new(Ulid::new()).to_string();
    let body = json!({"records": [
        {"status": "failure", "standard_logging_payload": payload(Some(org.clone()), Some(team.clone())), "error": "x".repeat(2000)},
        {"status": "success", "standard_logging_payload": payload(None, None)},
        {"status": "success", "standard_logging_payload": payload(Some(unknown_org), None)},
        {"status": "success", "standard_logging_payload": payload(Some(org.clone()), Some(unknown_team))},
        {"status": "success", "standard_logging_payload": payload(Some("not-an-id".to_owned()), None)},
    ]});
    let resp = admin
        .write(Method::POST, URI)
        .json(&body)
        .send(&rig.app)
        .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        body_json(resp).await,
        json!({"processed": 1, "failed": 4, "failures": [
            {"index": 1, "error": "org_required"},
            {"index": 2, "error": "org_unknown"},
            {"index": 3, "error": "team_unknown"},
            {"index": 4, "error": "org_required"},
        ]})
    );
    let events = sqlx::query!(
        "SELECT metadata, org_id, team_id FROM event_outbox WHERE kind = 'external_log'"
    )
    .fetch_all(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(events.len(), 1);
    let event = &events[0];
    assert_eq!(event.org_id, Some(to_uuid(rig.base.org.ulid())));
    assert_eq!(event.team_id, Some(to_uuid(rig.base.team.ulid())));
    assert_eq!(event.metadata["source"], "external");
    assert_eq!(event.metadata["status"], "failure");
    assert_eq!(
        event.metadata["error"].as_str().map(|e| e.chars().count()),
        Some(1024),
        "the error is cut to 1024 characters"
    );
    let record = &event.metadata["record"];
    assert_eq!(record["reported_cost"], json!(0.00042));
    assert_eq!(record["total_tokens"], 15);
    assert_eq!(
        record["metadata"],
        json!({"user_api_key_hash": "hash-1", "user_api_key_alias": "alias-1"})
    );
    let text = event.metadata.to_string();
    for secret in [
        "a secret prompt",
        "a secret answer",
        "internal.example.test",
        "203.0.113.9",
        "sk-hidden",
        "never copied",
        "response_cost",
    ] {
        assert!(!text.contains(secret), "`{secret}` leaked into the event");
    }
    assert_eq!(
        audit_details(&rig).await,
        vec![json!({"processed": 1, "failed": 4})]
    );
    assert_eq!(
        ledger_rows(&rig).await,
        0,
        "a replayed record is never billed"
    );
}

#[tokio::test]
async fn only_a_platform_admin_may_replay_external_logs() {
    let rig = AdminRig::new("external_logs_forbidden").await;
    rig.bootstrap().await;
    let body = json!({"records": [{"status": "success", "standard_logging_payload": payload(Some(rig.base.org.to_string()), None)}]});
    let viewer = rig
        .browser_with("viewer@example.test", Some(Role::PlatformViewer), false)
        .await;
    let org_admin = rig.browser_with("org-admin@example.test", None, true).await;
    for who in [&viewer, &org_admin] {
        let resp = who
            .write(Method::POST, URI)
            .json(&body)
            .send(&rig.app)
            .await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        assert_eq!(code(&body_json(resp).await), "forbidden");
    }
    let unauthenticated = super::Req::post(URI).json(&body).send(&rig.app).await;
    assert_eq!(unauthenticated.status(), StatusCode::UNAUTHORIZED);
    assert!(audit_details(&rig).await.is_empty());
}

#[tokio::test]
async fn a_malformed_or_oversized_batch_is_refused_whole_and_writes_nothing() {
    let rig = AdminRig::new("external_logs_malformed").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let good = json!({"status": "success", "standard_logging_payload": payload(Some(rig.base.org.to_string()), None)});
    let minimal = json!({"status": "success", "standard_logging_payload": {}});
    let too_many: Vec<Value> = std::iter::repeat_n(minimal, 1001).collect();
    for (body, status) in [
        (json!({"records": []}), StatusCode::UNPROCESSABLE_ENTITY),
        (
            json!({"records": too_many}),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            json!({"records": [good.clone(), {"status": "maybe", "standard_logging_payload": {}}]}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"records": [good.clone(), "not an object"]}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"records": [{"status": "success", "standard_logging_payload": "text"}]}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"records": [{"status": "success", "standard_logging_payload": {}, "error": 7}]}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"records": [good.clone()], "extra": true}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"records": [{"status": "success", "standard_logging_payload": {}, "surprise": 1}]}),
            StatusCode::BAD_REQUEST,
        ),
    ] {
        let resp = admin
            .write(Method::POST, URI)
            .json(&body)
            .send(&rig.app)
            .await;
        assert_eq!(
            resp.status(),
            status,
            "{}",
            body.to_string().chars().take(200).collect::<String>()
        );
    }
    let events = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM event_outbox WHERE kind = 'external_log'"#
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(events, 0);
    assert!(audit_details(&rig).await.is_empty());
}

#[tokio::test]
async fn a_record_past_the_size_limit_is_refused_alone() {
    let rig = AdminRig::new("external_logs_too_large").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let mut large = payload(Some(rig.base.org.to_string()), None);
    large["request_tags"] = json!(vec!["t".repeat(1000); 70]);
    let body = json!({"records": [
        {"status": "success", "standard_logging_payload": large},
        {"status": "success", "standard_logging_payload": payload(Some(rig.base.org.to_string()), None)},
    ]});
    let resp = admin
        .write(Method::POST, URI)
        .json(&body)
        .send(&rig.app)
        .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        body_json(resp).await,
        json!({"processed": 1, "failed": 1, "failures": [{"index": 0, "error": "payload_too_large"}]})
    );
}

/// Ruling 53: replaying external logs is a write. A platform administrator's gateway token that
/// carries `admin:read` alone is refused before anything is written; the same administrator with
/// `admin:write` is accepted, so the refusal comes from the scope and not from the role.
#[tokio::test]
async fn a_platform_admin_token_with_admin_read_only_is_refused_and_writes_nothing() {
    let rig = AdminRig::new("external_logs_read_scope").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let user = base
        .tenancy
        .create_user(
            &base.root,
            NewUser {
                email: "pa-token@example.test".to_owned(),
                platform_role: Some(Role::PlatformAdmin),
            },
        )
        .await
        .unwrap();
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
    let body = json!({"records": [{"status": "success", "standard_logging_payload": payload(Some(base.org.to_string()), None)}]});
    let send = |secret: String| {
        super::Req::post(URI)
            .header("authorization", &format!("Bearer {secret}"))
            .json(&body)
    };
    let read_only = cli_token(&rig, user, &[OAuthScope::AdminRead]).await;
    let refused = send(read_only.secret.expose().to_owned())
        .send(&rig.app)
        .await;
    assert_eq!(refused.status(), StatusCode::FORBIDDEN);
    assert_eq!(code(&body_json(refused).await), "forbidden");
    let events = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM event_outbox WHERE kind = 'external_log'"#
    )
    .fetch_one(&base.pool)
    .await
    .unwrap();
    assert_eq!(events, 0);
    assert!(audit_details(&rig).await.is_empty());

    let both = cli_token(&rig, user, &[OAuthScope::AdminRead, OAuthScope::AdminWrite]).await;
    let accepted = send(both.secret.expose().to_owned()).send(&rig.app).await;
    assert_eq!(accepted.status(), StatusCode::OK);
    assert_eq!(audit_details(&rig).await.len(), 1);
}
