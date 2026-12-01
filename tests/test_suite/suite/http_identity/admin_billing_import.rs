//! `/admin/v1/billing-imports` (plan P10 Task 46b; design §8.7, §13.1) over the real
//! authentication chain and ledger: the idempotency key, the audit of each record, maintenance
//! mode and the platform-administrator-only permission.

use http::{Method, StatusCode};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::CatalogVersionId;
use litellm_infra_postgres::ids::from_uuid;
use serde_json::{Value, json};

use super::admin_identity::{AdminRig, Browser, code};
use super::body_json;
use crate::app::admin::billing_import::{contract_record, ensure_current_partition};
use crate::infra_postgres::billing::activate_embedded_catalog;

/// A settled price-contract operation of the fixture team under the real embedded catalog.
async fn record(rig: &AdminRig) -> Value {
    let catalog = activate_embedded_catalog(&rig.base._db).await;
    ensure_current_partition(&rig.base.pool).await;
    let price = PriceVersion {
        catalog: CatalogVersionId::new(from_uuid(catalog)),
        overrides: OverridesRevision(0),
    };
    serde_json::to_value(contract_record(rig.base.org, rig.base.team, price)).unwrap()
}

async fn post(
    rig: &AdminRig,
    who: &Browser,
    idem: Option<&str>,
    body: &Value,
) -> (StatusCode, Value) {
    let mut req = who
        .write(Method::POST, "/admin/v1/billing-imports")
        .json(body);
    if let Some(idem) = idem {
        req = req.header("idempotency-key", idem);
    }
    let resp = req.send(&rig.app).await;
    let status = resp.status();
    (status, body_json(resp).await)
}

async fn operations(rig: &AdminRig) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM billing_operations"#)
        .fetch_one(&rig.base.pool)
        .await
        .unwrap()
}

async fn audit_rows(rig: &AdminRig) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'billing.import'"#)
        .fetch_one(&rig.base.pool)
        .await
        .unwrap()
}

fn statuses(reply: &Value) -> Vec<&str> {
    reply["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|result| result["status"].as_str().unwrap())
        .collect()
}

#[tokio::test]
async fn each_item_is_audited_and_requires_idempotency_key_over_http() {
    let rig = AdminRig::in_maintenance("billing_import_http").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let body = json!({"items": [record(&rig).await, record(&rig).await]});

    let (status, missing) = post(&rig, &admin, None, &body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(code(&missing), "idempotency_key_required");
    assert_eq!(operations(&rig).await, 0);

    let (status, first) = post(&rig, &admin, Some("imp-1"), &body).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    assert_eq!(statuses(&first), ["imported", "imported"]);
    assert_eq!(operations(&rig).await, 2);
    assert_eq!(audit_rows(&rig).await, 2, "one audit row per record");

    // The same request again answers what it answered and writes nothing.
    let (status, replay) = post(&rig, &admin, Some("imp-1"), &body).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(replay, first);
    assert_eq!(audit_rows(&rig).await, 2);

    // The key with another request is refused.
    let other = json!({"items": [record(&rig).await]});
    let (status, mismatch) = post(&rig, &admin, Some("imp-1"), &other).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(code(&mismatch), "idempotency_mismatch");

    // A new key over the same records finds them imported already, and still audits each.
    let (status, again) = post(&rig, &admin, Some("imp-2"), &body).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(statuses(&again), ["already_imported", "already_imported"]);
    assert_eq!(operations(&rig).await, 2);
    assert_eq!(audit_rows(&rig).await, 4);

    let (status, empty) = post(&rig, &admin, Some("imp-3"), &json!({"items": []})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(code(&empty), "invalid_request");
}

#[tokio::test]
async fn only_a_platform_admin_imports_over_http() {
    let rig = AdminRig::in_maintenance("billing_import_http_authz").await;
    rig.bootstrap().await;
    let body = json!({"items": [record(&rig).await]});
    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    let plain = rig.browser_with("plain@example.test", None, false).await;
    for (who, key) in [(&org_admin, "oa-1"), (&plain, "pl-1")] {
        let (status, denied) = post(&rig, who, Some(key), &body).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{denied}");
        assert_eq!(code(&denied), "forbidden");
    }
    assert_eq!(operations(&rig).await, 0);
    assert_eq!(audit_rows(&rig).await, 0);
}

#[tokio::test]
async fn import_is_refused_outside_maintenance_mode_over_http() {
    let rig = AdminRig::new("billing_import_http_live").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let body = json!({"items": [record(&rig).await]});
    let (status, refused) = post(&rig, &admin, Some("live-1"), &body).await;
    assert_eq!(status, StatusCode::CONFLICT, "{refused}");
    assert_eq!(code(&refused), "not_in_maintenance");
    assert_eq!(operations(&rig).await, 0);
}
