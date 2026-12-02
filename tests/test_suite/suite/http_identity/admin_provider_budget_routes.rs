//! `/admin/v1/provider-budgets` (appendix A.2 g34 `GET /provider/budgets`; design 8.11, 8.24.8).
//!
//! Resolves only after `feature/router-controls` (worktree `router-controls`) is merged: it
//! supplies `litellm_api_http::admin::provider_budgets::router`,
//! `litellm_app::admin::provider_budgets::ProviderBudgetService` and
//! `litellm_infra_postgres::provider_budgets::PgProviderBudgetRepo`, and the `provider_budgets`
//! table. The fixture row `GET /provider/budgets -> GET /admin/v1/provider-budgets` is already in
//! that branch's `g34-budgets-tags.toml`.

use std::sync::Arc;

use axum::Router;
use http::{Method, StatusCode};
use litellm_api_http::admin::extract::AdminAuthority;
use litellm_api_http::session::PublicEdge;
use litellm_app::UlidGen;
use litellm_app::admin::provider_budgets::ProviderBudgetService;
use litellm_infra_postgres::provider_budgets::PgProviderBudgetRepo;
use serde_json::{Value, json};

use super::admin_identity::{AdminRig, Browser, code};
use super::{Base, body_json_or_null};

const BUDGETS: &str = "/admin/v1/provider-budgets";

/// The provider budget routes over the real table.
pub(super) fn routes<Au: AdminAuthority>(base: &Base, auth: Au, edge: PublicEdge) -> Router {
    litellm_api_http::admin::provider_budgets::router(
        auth,
        Arc::new(ProviderBudgetService::new(
            PgProviderBudgetRepo::new(&base.pools),
            UlidGen,
        )),
        edge,
    )
}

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
        req = req.header("if-match", &format!("\"{version}\""));
    }
    let resp = req.json(&body).send(&rig.app).await;
    (resp.status(), body_json_or_null(resp).await)
}

async fn read(rig: &AdminRig, who: &Browser, uri: &str) -> (StatusCode, Value) {
    let resp = who.get(uri).send(&rig.app).await;
    (resp.status(), body_json_or_null(resp).await)
}

fn ids(page: &Value) -> Vec<String> {
    page["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b["id"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
async fn platform_admin_creates_reads_updates_and_deletes_a_global_provider_budget() {
    let rig = AdminRig::new("provider_budget_lifecycle").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let (status, made) = call(
        &rig,
        &admin,
        Method::POST,
        BUDGETS,
        None,
        json!({"provider": "openai", "budget_limit": "100", "time_period": "30d"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{made}");
    assert_eq!(made["provider"], "openai");
    assert_eq!(made["owner_org_id"], Value::Null);
    assert_eq!(made["version"], 1);
    let id = made["id"].as_str().unwrap().to_owned();
    // The scope holds one budget per provider.
    let (status, dup) = call(
        &rig,
        &admin,
        Method::POST,
        BUDGETS,
        None,
        json!({"provider": "openai", "budget_limit": "5", "time_period": "1d"}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(code(&dup), "duplicate");
    let (status, listed) = read(&rig, &admin, BUDGETS).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ids(&listed), vec![id.clone()]);
    let uri = format!("{BUDGETS}/{id}");
    assert_eq!(read(&rig, &admin, &uri).await.0, StatusCode::OK);
    // An update needs the version it read: none is 428, a stale one 409.
    let body = json!({"budget_limit": "250", "time_period": "7d"});
    assert_eq!(
        call(&rig, &admin, Method::PUT, &uri, None, body.clone())
            .await
            .0,
        StatusCode::PRECONDITION_REQUIRED
    );
    let (status, updated) = call(&rig, &admin, Method::PUT, &uri, Some(1), body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{updated}");
    assert_eq!(updated["version"], 2);
    assert_eq!(updated["budget_limit"], "250");
    assert_eq!(updated["time_period"], "7d");
    let (status, stale) = call(&rig, &admin, Method::PUT, &uri, Some(1), body).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(code(&stale), "version_conflict");
    // A null limit is an unlimited budget.
    let (status, unlimited) = call(
        &rig,
        &admin,
        Method::PUT,
        &uri,
        Some(2),
        json!({"budget_limit": null, "time_period": "7d"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{unlimited}");
    assert_eq!(unlimited["budget_limit"], Value::Null);
    assert_eq!(
        call(&rig, &admin, Method::DELETE, &uri, None, json!({}))
            .await
            .0,
        StatusCode::NO_CONTENT
    );
    assert_eq!(read(&rig, &admin, &uri).await.0, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn provider_budget_validation_refuses_bad_provider_limit_period_and_unknown_org() {
    let rig = AdminRig::new("provider_budget_validation").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    for (body, expected) in [
        (
            json!({"provider": "has space", "budget_limit": "1", "time_period": "1d"}),
            "`provider` is not valid",
        ),
        (
            json!({"provider": "openai", "budget_limit": "0", "time_period": "1d"}),
            "`budget_limit` must be greater than zero",
        ),
        (
            json!({"provider": "openai", "budget_limit": "1", "time_period": "1w"}),
            "`time_period` is a positive number followed by s, m, h, d or mo",
        ),
        (
            json!({"owner_org_id": "01ARZ3NDEKTSV4RRFFQ69G5FAV", "provider": "openai",
                   "budget_limit": "1", "time_period": "1d"}),
            "`owner_org_id` is not an organization",
        ),
    ] {
        let (status, refused) = call(&rig, &admin, Method::POST, BUDGETS, None, body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(refused.to_string().contains(expected), "{body}: {refused}");
    }
    let (status, list) = read(&rig, &admin, BUDGETS).await;
    assert_eq!(status, StatusCode::OK);
    assert!(ids(&list).is_empty(), "no refused request stored a budget");
}

#[tokio::test]
async fn org_admin_manages_only_its_own_budgets_and_members_see_none() {
    let rig = AdminRig::new("provider_budget_scope").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let org = rig.base.org.to_string();
    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    let member = rig.browser_with("nobody@example.test", None, false).await;
    let (_, global) = call(
        &rig,
        &admin,
        Method::POST,
        BUDGETS,
        None,
        json!({"provider": "openai", "budget_limit": "10", "time_period": "1d"}),
    )
    .await;
    let global = global["id"].as_str().unwrap().to_owned();
    // The organization administrator writes its own scope, never the platform scope.
    let (status, own) = call(
        &rig,
        &org_admin,
        Method::POST,
        BUDGETS,
        None,
        json!({"owner_org_id": org, "provider": "openai", "budget_limit": "3", "time_period": "1d"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{own}");
    let own = own["id"].as_str().unwrap().to_owned();
    let (status, _) = call(
        &rig,
        &org_admin,
        Method::POST,
        BUDGETS,
        None,
        json!({"provider": "anthropic", "budget_limit": "3", "time_period": "1d"}),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (_, listed) = read(&rig, &org_admin, BUDGETS).await;
    assert_eq!(
        ids(&listed),
        vec![own.clone()],
        "only its own organization's rows"
    );
    assert_eq!(
        read(&rig, &org_admin, &format!("{BUDGETS}/{global}"))
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    // A caller with no role over budgets creates nothing and lists nothing.
    let (status, _) = call(
        &rig,
        &member,
        Method::POST,
        BUDGETS,
        None,
        json!({"owner_org_id": org, "provider": "x", "budget_limit": "1", "time_period": "1d"}),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (_, none) = read(&rig, &member, BUDGETS).await;
    assert!(ids(&none).is_empty());
    let (_, all) = read(&rig, &admin, BUDGETS).await;
    assert_eq!(ids(&all).len(), 2);
}
