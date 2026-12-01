//! `/admin/v1/budget-balances` and `/admin/v1/budget-adjustments` (plan P10 Task 13; design
//! §8.11.3, §8.11.8) over the real authentication chain and ledger.

use http::{Method, StatusCode};
use jiff::Timestamp;
use litellm_domain::limits::account::{AccountKey, account_id};
use litellm_domain::limits::{BudgetPeriod, LimitScope, ScopeKind, period_start};
use serde_json::{Value, json};
use sqlx::types::Uuid;

use super::admin_identity::{AdminRig, Browser, code};
use super::body_json;

/// A monthly account of the fixture team with a hard limit of 1.00.
async fn account(rig: &AdminRig) {
    // The id an admission derives for this account: an adjustment finds the row by it.
    let team = rig.base.team.to_string();
    let id = Uuid::from_bytes(account_id(&AccountKey {
        scope: LimitScope::owner(ScopeKind::Team, team.clone()),
        period: BudgetPeriod::Month,
        period_start: period_start(BudgetPeriod::Month, Timestamp::now()),
    }));
    sqlx::query(
        "INSERT INTO budget_accounts (id, scope_kind, scope_id, period_type, period_start, hard_limit, policy_version)
         VALUES ($1, 'team', $2, 'month', date_trunc('month', now() AT TIME ZONE 'UTC')::date, 1.00, 1)",
    )
    .bind(id)
    .bind(team)
    .execute(&rig.base.pool)
    .await
    .unwrap();
}

use ulid::Ulid;

fn body(rig: &AdminRig, amount: &str) -> Value {
    json!({"scope_type": "team", "scope_id": rig.base.team.to_string(), "period": "month",
           "amount": amount, "reason": "contract renewal"})
}

async fn post(
    rig: &AdminRig,
    who: &Browser,
    idem: Option<&str>,
    body: &Value,
) -> (StatusCode, Value) {
    let mut req = who
        .write(Method::POST, "/admin/v1/budget-adjustments")
        .json(body);
    if let Some(idem) = idem {
        req = req.header("idempotency-key", idem);
    }
    let resp = req.send(&rig.app).await;
    let status = resp.status();
    (status, body_json(resp).await)
}

#[tokio::test]
async fn adjustment_requires_idempotency_key_reason_and_positive_amount() {
    let rig = AdminRig::new("budgets_validation").await;
    rig.bootstrap().await;
    account(&rig).await;
    let admin = rig.admin_browser().await;
    let (status, missing) = post(&rig, &admin, None, &body(&rig, "0.50")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(code(&missing), "idempotency_key_required");
    for bad in [body(&rig, "0"), body(&rig, "-1"), body(&rig, "abc")] {
        let (status, _) = post(&rig, &admin, Some("k"), &bad).await;
        assert!(
            status == StatusCode::UNPROCESSABLE_ENTITY || status == StatusCode::BAD_REQUEST,
            "{bad}: {status}"
        );
    }
    let mut no_reason = body(&rig, "0.50");
    no_reason["reason"] = json!("");
    assert_eq!(
        post(&rig, &admin, Some("k2"), &no_reason).await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
    let mut long = body(&rig, "0.50");
    long["reason"] = json!("r".repeat(1001));
    assert_eq!(
        post(&rig, &admin, Some("k3"), &long).await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
}

#[tokio::test]
async fn retry_with_the_same_key_credits_once_and_another_body_is_422() {
    let rig = AdminRig::new("budgets_idempotent").await;
    rig.bootstrap().await;
    account(&rig).await;
    let admin = rig.admin_browser().await;
    let (status, first) = post(&rig, &admin, Some("adj-1"), &body(&rig, "0.50")).await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, again) = post(&rig, &admin, Some("adj-1"), &body(&rig, "0.50")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(again["adjustment_id"], first["adjustment_id"]);
    assert_eq!(again["replayed"], true);
    let credited: i64 = sqlx::query_scalar("SELECT count(*) FROM budget_adjustments")
        .fetch_one(&rig.base.pool)
        .await
        .unwrap();
    assert_eq!(credited, 1);
    let (status, mismatch) = post(&rig, &admin, Some("adj-1"), &body(&rig, "9.00")).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(code(&mismatch), "idempotency_mismatch");
    let balances = admin
        .get(&format!(
            "/admin/v1/budget-balances?scope_type=team&scope_id={}",
            rig.base.team
        ))
        .send(&rig.app)
        .await;
    assert_eq!(balances.status(), StatusCode::OK);
    let rows = body_json(balances).await;
    assert_eq!(rows["items"][0]["adjustments"], "0.50");
    assert_eq!(rows["items"][0]["hard_limit"], "1.00");
}

#[tokio::test]
async fn org_admin_adjusts_only_own_org_and_a_plain_member_cannot() {
    let rig = AdminRig::new("budgets_authz").await;
    rig.bootstrap().await;
    account(&rig).await;
    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    let plain = rig.browser_with("plain@example.test", None, false).await;
    let (status, _) = post(&rig, &org_admin, Some("oa-1"), &body(&rig, "0.50")).await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, denied) = post(&rig, &plain, Some("pl-1"), &body(&rig, "0.50")).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(code(&denied), "forbidden");
    let read = plain
        .get(&format!(
            "/admin/v1/budget-balances?scope_type=team&scope_id={}",
            rig.base.team
        ))
        .send(&rig.app)
        .await;
    assert_eq!(read.status(), StatusCode::FORBIDDEN);
    // A scope that does not exist looks the same as one the caller cannot see.
    let ghost = json!({"scope_type": "team", "scope_id": Ulid::new().to_string(), "period": "month",
                       "amount": "1.00", "reason": "x"});
    assert_eq!(
        post(&rig, &org_admin, Some("oa-2"), &ghost).await.0,
        StatusCode::FORBIDDEN
    );
}

#[tokio::test]
async fn scope_me_lists_only_the_callers_own_accounts_and_resource_kind_filters() {
    let rig = AdminRig::new("budgets_scope_me").await;
    rig.bootstrap().await;
    let alice = rig.browser_with("alice@example.test", None, false).await;
    // A user holding no role that reads spend is refused; a team account is nobody's "own".
    account(&rig).await;
    let refused = alice
        .get("/admin/v1/budget-balances?scope=me")
        .send(&rig.app)
        .await;
    assert_eq!(refused.status(), StatusCode::FORBIDDEN);
    let membership = sqlx::query_scalar::<_, uuid::Uuid>(
        "INSERT INTO memberships (id, user_id, org_id, team_id, role)
         SELECT $1, u.id, $2, $3, 'member' FROM users u WHERE u.email = 'alice@example.test' RETURNING id",
    )
    .bind(uuid::Uuid::from_u128(Ulid::new().0))
    .bind(litellm_infra_postgres::ids::to_uuid(rig.base.org.ulid()))
    .bind(litellm_infra_postgres::ids::to_uuid(rig.base.team.ulid()))
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    let mine = ulid::Ulid::from_bytes(*membership.as_bytes()).to_string();
    sqlx::query(
        "INSERT INTO budget_accounts (id, scope_kind, scope_id, period_type, period_start, hard_limit, policy_version)
         VALUES ($1, 'membership', $2, 'month', date_trunc('month', now() AT TIME ZONE 'UTC')::date, 5.00, 1)",
    )
    .bind(uuid::Uuid::from_u128(Ulid::new().0))
    .bind(&mine)
    .execute(&rig.base.pool)
    .await
    .unwrap();
    let rows = body_json(
        alice
            .get("/admin/v1/budget-balances?scope=me")
            .send(&rig.app)
            .await,
    )
    .await;
    let items = rows["items"].as_array().unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["scope_type"], "membership");
    assert_eq!(items[0]["scope_id"], mine);
    // Another user sees none of it.
    let bob = rig.browser_with("bob@example.test", None, false).await;
    let theirs = bob
        .get("/admin/v1/budget-balances?scope=me")
        .send(&rig.app)
        .await;
    assert_eq!(
        theirs.status(),
        StatusCode::FORBIDDEN,
        "no role, no self-read"
    );
    // resource_kind: "-" keeps the owner's own budget, another kind keeps none of these.
    let own_budget = body_json(
        alice
            .get("/admin/v1/budget-balances?scope=me&resource_kind=-")
            .send(&rig.app)
            .await,
    )
    .await;
    assert_eq!(own_budget["items"].as_array().unwrap().len(), 1);
    let model_only = body_json(
        alice
            .get("/admin/v1/budget-balances?scope=me&resource_kind=model_group")
            .send(&rig.app)
            .await,
    )
    .await;
    assert!(model_only["items"].as_array().unwrap().is_empty());
    let bad = alice
        .get("/admin/v1/budget-balances?scope=everyone")
        .send(&rig.app)
        .await;
    assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
}
