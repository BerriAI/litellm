//! `/admin/v1/billing-operations` and `/admin/v1/spend/capture-rate` (plan P10 Task 26; design
//! §8.7.1, §8.11.8): who may review and resolve, the idempotency rule and the list window. The
//! ledger effect of a resolution is tested in `app::admin::billing_ops` over the real ledger.

use http::{Method, StatusCode};
use litellm_domain::authz::Role;
use serde_json::{Value, json};
use ulid::Ulid;

use super::admin_identity::{AdminRig, Browser, code};
use super::admin_spend::member;
use super::body_json;

const WINDOW: &str = "from=2026-03-01&to=2026-03-15";

async fn get(rig: &AdminRig, who: &Browser, uri: &str) -> (StatusCode, Value) {
    let resp = who.get(uri).send(&rig.app).await;
    let status = resp.status();
    (status, body_json(resp).await)
}

async fn resolve(
    rig: &AdminRig,
    who: &Browser,
    id: &str,
    idem: Option<&str>,
    body: &Value,
) -> (StatusCode, Value) {
    let mut req = who
        .write(
            Method::POST,
            &format!("/admin/v1/billing-operations/{id}/resolve"),
        )
        .json(body);
    if let Some(idem) = idem {
        req = req.header("idempotency-key", idem);
    }
    let resp = req.send(&rig.app).await;
    let status = resp.status();
    (status, body_json(resp).await)
}

#[tokio::test]
async fn org_admin_and_member_get_403() {
    let rig = AdminRig::new("billing_ops_403").await;
    rig.bootstrap().await;
    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    let (plain, _, _) = member(&rig, "m@example.test", Role::Member, Some(rig.base.team)).await;
    let id = Ulid::new().to_string();
    let body = json!({"verified_amount": "1.00", "evidence": {"ticket": "BILL-1"}});
    for who in [&org_admin, &plain] {
        let (status, list) =
            get(&rig, who, &format!("/admin/v1/billing-operations?{WINDOW}")).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(code(&list), "forbidden");
        assert_eq!(
            get(&rig, who, &format!("/admin/v1/billing-operations/{id}"))
                .await
                .0,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            resolve(&rig, who, &id, Some("k"), &body).await.0,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            get(&rig, who, &format!("/admin/v1/spend/capture-rate?{WINDOW}"))
                .await
                .0,
            StatusCode::FORBIDDEN
        );
    }
}

#[tokio::test]
async fn resolve_requires_idempotency_key() {
    let rig = AdminRig::new("billing_ops_idem").await;
    rig.bootstrap().await;
    let billing = rig
        .browser_with("b@example.test", Some(Role::BillingAdmin), false)
        .await;
    let body = json!({"verified_amount": "1.00", "evidence": {}});
    let (status, refused) = resolve(&rig, &billing, &Ulid::new().to_string(), None, &body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(code(&refused), "idempotency_key_required");
}

#[tokio::test]
async fn list_requires_a_window_within_31_days() {
    let rig = AdminRig::new("billing_ops_window").await;
    rig.bootstrap().await;
    let billing = rig
        .browser_with("b@example.test", Some(Role::BillingAdmin), false)
        .await;
    for uri in [
        "/admin/v1/billing-operations".to_owned(),
        "/admin/v1/billing-operations?from=2026-03-01".to_owned(),
        "/admin/v1/billing-operations?from=2026-03-01&to=2026-04-02".to_owned(),
        "/admin/v1/billing-operations?from=2026-03-05&to=2026-03-01".to_owned(),
    ] {
        let (status, body) = get(&rig, &billing, &uri).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{uri}");
        assert_eq!(code(&body), "validation_failed");
    }
    let (status, ok) = get(
        &rig,
        &billing,
        "/admin/v1/billing-operations?from=2026-03-01&to=2026-04-01&state=uncertain",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ok["items"], json!([]));
    let (status, _) = get(
        &rig,
        &billing,
        &format!("/admin/v1/billing-operations?{WINDOW}&state=exploded"),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn missing_operation_is_404_for_platform_and_403_for_others() {
    let rig = AdminRig::new("billing_ops_missing").await;
    rig.bootstrap().await;
    let billing = rig
        .browser_with("b@example.test", Some(Role::BillingAdmin), false)
        .await;
    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    let ghost = Ulid::new().to_string();
    let body = json!({"verified_amount": "1.00", "evidence": {}});
    assert_eq!(
        get(
            &rig,
            &billing,
            &format!("/admin/v1/billing-operations/{ghost}")
        )
        .await
        .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        resolve(&rig, &billing, &ghost, Some("g1"), &body).await.0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        get(
            &rig,
            &org_admin,
            &format!("/admin/v1/billing-operations/{ghost}")
        )
        .await
        .0,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        resolve(&rig, &org_admin, &ghost, Some("g2"), &body).await.0,
        StatusCode::FORBIDDEN
    );
}

#[tokio::test]
async fn legacy_capture_rate_route_parity() {
    let rig = AdminRig::new("billing_ops_capture").await;
    rig.bootstrap().await;
    let billing = rig
        .browser_with("b@example.test", Some(Role::BillingAdmin), false)
        .await;
    sqlx::query!(
        "INSERT INTO spend_capture_checks (day, provider, captured, billed, ratio)
         VALUES (DATE '2026-03-10', 'openai', 9.50, 10.00, 0.95),
                (DATE '2026-03-11', 'openai', 5.00, 0, NULL),
                (DATE '2026-05-01', 'openai', 1.00, 1.00, 1.00)"
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
    let (status, body) = get(
        &rig,
        &billing,
        &format!("/admin/v1/spend/capture-rate?{WINDOW}"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let items = body["items"].as_array().unwrap();
    assert_eq!(items.len(), 2, "only the days of the window");
    assert_eq!(items[0]["day"], "2026-03-11");
    assert_eq!(items[0]["ratio"], Value::Null);
    assert_eq!(items[1]["captured"], "9.50");
    assert_eq!(items[1]["billed"], "10.00");
    assert_eq!(items[1]["ratio"], "0.95");
    let (status, _) = get(&rig, &billing, "/admin/v1/spend/capture-rate").await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn a_billing_operations_limit_of_zero_or_above_the_cap_is_a_bad_request_not_clamped() {
    let rig = AdminRig::new("billing_ops_limit_cap").await;
    rig.bootstrap().await;
    let billing = rig
        .browser_with("b@example.test", Some(Role::BillingAdmin), false)
        .await;
    for limit in ["0", "201", "100000"] {
        let (status, body) = get(
            &rig,
            &billing,
            &format!("/admin/v1/billing-operations?{WINDOW}&limit={limit}"),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "limit={limit}: {body}");
        assert_eq!(code(&body), "invalid_request", "limit={limit}");
    }
    let (status, _) = get(
        &rig,
        &billing,
        &format!("/admin/v1/billing-operations?{WINDOW}&limit=200"),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "the cap itself is a valid page size"
    );
}
