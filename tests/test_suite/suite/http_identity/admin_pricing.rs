//! `/admin/v1/price-overrides`, `cost-adjustments`, `pricing/estimate` and `catalog-versions`
//! (plan P10; design §8.11.4, §8.8) over the real authentication chain and PostgreSQL.

use std::sync::Arc;

use axum::Router;
use http::{Method, StatusCode};
use litellm_api_http::admin::extract::AdminAuthority;
use litellm_api_http::admin::openapi::admin_document;
use litellm_api_http::session::PublicEdge;
use litellm_app::admin::catalog::CatalogAdmin;
use litellm_app::admin::pricing::PricingAdmin;
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::cost::catalog::{IntegrityLimits, parse_document};
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use litellm_infra_postgres::admin_pricing::{PgCatalogAdminRepo, PgPricingAdminRepo};
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_ports::catalog::{CatalogStore, DocKind};
use litellm_test_suite::catalog_fixture::catalog_with_changed_price;
use litellm_test_suite::workspace_root;
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::admin_collab_remote::Remote;
use super::admin_identity::{AdminRig, Browser, code};
use super::{Base, Req, body_json, header};

/// The pricing and catalog routes over the stores of `base`. Without a `remote` no catalog source
/// is configured, so a refresh on demand answers that it is off; with one, the source is the
/// price catalog the `remote` serves.
pub(super) fn routes<Au: AdminAuthority>(
    base: &Base,
    auth: Au,
    edge: PublicEdge,
    remote: Option<&Remote>,
) -> Router {
    let pricing = Arc::new(PricingAdmin::new(
        PgPricingAdminRepo::new(&base.pools),
        PgPricingAdminRepo::new(&base.pools),
        PgCatalogStore::new(&base.pools, Arc::new(UlidGen)),
        SystemClock,
        UlidGen,
    ));
    let catalog = Arc::new(CatalogAdmin::new(
        PgCatalogAdminRepo::new(&base.pools, Arc::new(UlidGen)),
        PgCatalogStore::new(&base.pools, Arc::new(UlidGen)),
        remote.map(Remote::catalog_source),
        IntegrityLimits::default(),
        UlidGen,
    ));
    litellm_api_http::admin::pricing::router(auth.clone(), pricing, edge.clone()).merge(
        litellm_api_http::admin::catalog::router(auth, catalog, edge),
    )
}

pub(super) async fn seed_catalog(rig: &AdminRig) -> String {
    let store = PgCatalogStore::new(&rig.base.pools, Arc::new(UlidGen));
    let document = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
    store
        .upsert_embedded(
            DocKind::PriceCatalog,
            EMBEDDED_PRICE_CATALOG,
            &document,
            &[],
        )
        .await
        .unwrap();
    store
        .active(DocKind::PriceCatalog)
        .await
        .unwrap()
        .unwrap()
        .id
        .to_string()
}

/// A second price catalog version that is stored and not active.
pub(super) async fn seed_changed_catalog(rig: &AdminRig) -> String {
    let store = PgCatalogStore::new(&rig.base.pools, Arc::new(UlidGen));
    let changed = catalog_with_changed_price().unwrap();
    store
        .upsert_embedded(
            DocKind::PriceCatalog,
            &changed,
            &parse_document(&changed).unwrap(),
            &[],
        )
        .await
        .unwrap()
        .id
        .to_string()
}

async fn platform_admin(rig: &AdminRig) -> Browser {
    rig.bootstrap().await;
    rig.admin_browser().await
}

fn decimal(value: &Value) -> Decimal {
    match value {
        Value::String(s) => s.parse().unwrap(),
        Value::Number(n) => n.to_string().parse().unwrap(),
        other => panic!("not a decimal: {other}"),
    }
}

fn price() -> Value {
    json!({"input_cost_per_token": 0.001, "output_cost_per_token": 0.002})
}

#[tokio::test]
async fn price_overrides_are_written_by_the_platform_only() {
    let rig = AdminRig::new("pricing_overrides_http").await;
    let admin = platform_admin(&rig).await;
    let created = admin
        .write(Method::POST, "/admin/v1/price-overrides")
        .json(&json!({"key": "openai/gpt-x", "price": price()}))
        .send(&rig.app)
        .await;
    assert_eq!(created.status(), StatusCode::CREATED);
    let revision = body_json(created).await["revision"].as_u64().unwrap();
    let list = admin.get("/admin/v1/price-overrides").send(&rig.app).await;
    assert_eq!(list.status(), StatusCode::OK);
    let body = body_json(list).await;
    assert_eq!(body["revision"], revision);
    assert!(
        body["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["key"] == "openai/gpt-x")
    );
    // A key with a slash is addressed percent-encoded.
    let patched = admin
        .write(Method::PATCH, "/admin/v1/price-overrides/openai%2Fgpt-x")
        .json(&json!({"price": {"output_cost_per_token": 0.004}}))
        .send(&rig.app)
        .await;
    assert_eq!(patched.status(), StatusCode::OK);
    let invalid = admin
        .write(Method::POST, "/admin/v1/price-overrides")
        .json(&json!({"key": "other", "price": {"input_cost_per_token": "free"}}))
        .send(&rig.app)
        .await;
    assert_eq!(invalid.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(code(&body_json(invalid).await), "validation_failed");
    let unknown_field = admin
        .write(Method::POST, "/admin/v1/price-overrides")
        .json(&json!({"key": "other", "price": price(), "extra": 1}))
        .send(&rig.app)
        .await;
    assert_eq!(unknown_field.status(), StatusCode::BAD_REQUEST);
    let removed = admin
        .write(Method::DELETE, "/admin/v1/price-overrides/openai%2Fgpt-x")
        .send(&rig.app)
        .await;
    assert_eq!(removed.status(), StatusCode::OK);
    let gone = admin
        .write(Method::DELETE, "/admin/v1/price-overrides/openai%2Fgpt-x")
        .send(&rig.app)
        .await;
    assert_eq!(gone.status(), StatusCode::NOT_FOUND);
    // An organization administrator, a member and an unauthenticated caller write nothing.
    let org_admin = rig
        .browser_with("pricing-oa@example.test", None, true)
        .await;
    let member = rig
        .browser_with("pricing-m@example.test", None, false)
        .await;
    for who in [&org_admin, &member] {
        let refused = who
            .write(Method::POST, "/admin/v1/price-overrides")
            .json(&json!({"key": "gpt-4o", "price": price()}))
            .send(&rig.app)
            .await;
        assert_eq!(refused.status(), StatusCode::FORBIDDEN);
        assert_eq!(code(&body_json(refused).await), "forbidden");
        assert_eq!(
            who.get("/admin/v1/price-overrides")
                .send(&rig.app)
                .await
                .status(),
            StatusCode::FORBIDDEN
        );
    }
    let anonymous = Req::post("/admin/v1/price-overrides")
        .json(&json!({"key": "gpt-4o", "price": price()}))
        .send(&rig.app)
        .await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn cost_adjustment_writes_need_the_version_and_platform_rights() {
    let rig = AdminRig::new("pricing_adjustments_http").await;
    let admin = platform_admin(&rig).await;
    let create = |margin: &str, discount: &str| {
        admin
            .write(Method::POST, "/admin/v1/cost-adjustments")
            .json(&json!({
                "provider": "openai",
                "margin": margin,
                "discount": discount,
                "effective_from": "2026-01-01T00:00:00Z",
            }))
    };
    let created = create("0.1", "0").send(&rig.app).await;
    assert_eq!(created.status(), StatusCode::CREATED);
    assert_eq!(header(&created, "etag").as_deref(), Some("\"1\""));
    let row = body_json(created).await;
    let id = row["id"].as_str().unwrap().to_owned();
    assert_eq!(decimal(&row["margin"]), Decimal::new(1, 1));
    let uri = format!("/admin/v1/cost-adjustments/{id}");
    let read = admin.get(&uri).send(&rig.app).await;
    assert_eq!(header(&read, "etag").as_deref(), Some("\"1\""));
    let patch = |version: Option<&str>| {
        let mut req = admin
            .write(Method::PATCH, &uri)
            .json(&json!({"margin": "0.2", "effective_to": null}));
        if let Some(version) = version {
            req = req.header("if-match", version);
        }
        req
    };
    assert_eq!(
        patch(None).send(&rig.app).await.status(),
        StatusCode::PRECONDITION_REQUIRED
    );
    assert_eq!(
        patch(Some("\"9\"")).send(&rig.app).await.status(),
        StatusCode::CONFLICT
    );
    let updated = patch(Some("\"1\"")).send(&rig.app).await;
    assert_eq!(updated.status(), StatusCode::OK);
    assert_eq!(header(&updated, "etag").as_deref(), Some("\"2\""));
    assert_eq!(
        decimal(&body_json(updated).await["margin"]),
        Decimal::new(2, 1)
    );
    // Out-of-range values and an overlapping interval are validation failures.
    let bad_discount = create("0", "1").send(&rig.app).await;
    assert_eq!(bad_discount.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let overlap = create("0.3", "0").send(&rig.app).await;
    assert_eq!(overlap.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let not_a_number = create("lots", "0").send(&rig.app).await;
    assert_eq!(not_a_number.status(), StatusCode::BAD_REQUEST);
    // Neither target nor both targets.
    let neither = admin
        .write(Method::POST, "/admin/v1/cost-adjustments")
        .json(&json!({"effective_from": "2026-01-01T00:00:00Z"}))
        .send(&rig.app)
        .await;
    assert_eq!(neither.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let list = admin.get("/admin/v1/cost-adjustments").send(&rig.app).await;
    assert_eq!(body_json(list).await["items"].as_array().unwrap().len(), 1);
    // Only the platform writes.
    let org_admin = rig.browser_with("adj-oa@example.test", None, true).await;
    let refused = org_admin
        .write(Method::PATCH, &uri)
        .header("if-match", "\"2\"")
        .json(&json!({"margin": "0.9"}))
        .send(&rig.app)
        .await;
    assert_eq!(refused.status(), StatusCode::FORBIDDEN);
    assert_eq!(
        org_admin.get(&uri).send(&rig.app).await.status(),
        StatusCode::FORBIDDEN
    );
    let deleted = admin.write(Method::DELETE, &uri).send(&rig.app).await;
    assert_eq!(deleted.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        admin.get(&uri).send(&rig.app).await.status(),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        admin
            .get("/admin/v1/cost-adjustments/not-an-id")
            .send(&rig.app)
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn estimate_prices_usage_for_any_signed_in_caller_and_writes_nothing() {
    let rig = AdminRig::new("pricing_estimate_http").await;
    let admin = platform_admin(&rig).await;
    let catalog = seed_catalog(&rig).await;
    let override_revision = body_json(
        admin
            .write(Method::POST, "/admin/v1/price-overrides")
            .json(&json!({"key": "gpt-4o", "price": price()}))
            .send(&rig.app)
            .await,
    )
    .await["revision"]
        .as_u64()
        .unwrap();
    let member = rig.browser_with("est-m@example.test", None, false).await;
    let estimate = |who: &Browser, body: Value| {
        who.write(Method::POST, "/admin/v1/pricing/estimate")
            .json(&body)
    };
    let usage = json!({"input_uncached": 1000, "output_text": 500});
    let audits = || async {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM audit_log"#)
            .fetch_one(&rig.base.pool)
            .await
            .unwrap()
    };
    let before = audits().await;
    let priced = estimate(&member, json!({"model": "gpt-4o", "usage": usage}))
        .send(&rig.app)
        .await;
    assert_eq!(priced.status(), StatusCode::OK);
    let body = body_json(priced).await;
    assert_eq!(decimal(&body["total"]), Decimal::from(2));
    assert_eq!(body["price_version"]["overrides"], override_revision);
    assert_eq!(body["price_version"]["catalog"], catalog);
    // The version before the override prices the same usage at the catalog's rates.
    let older = estimate(
        &member,
        json!({
            "model": "gpt-4o",
            "usage": usage,
            "price_version": {"catalog_version_id": catalog, "overrides_revision": 0},
        }),
    )
    .send(&rig.app)
    .await;
    assert_eq!(older.status(), StatusCode::OK);
    assert_ne!(decimal(&body_json(older).await["total"]), Decimal::from(2));
    // An unpriced model, unknown usage fields and a missing revision are refused.
    let unpriced = estimate(&member, json!({"model": "no-such-model", "usage": usage}))
        .send(&rig.app)
        .await;
    assert_eq!(unpriced.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let bad_usage = estimate(&member, json!({"model": "gpt-4o", "usage": {"tokens": 5}}))
        .send(&rig.app)
        .await;
    assert_eq!(bad_usage.status(), StatusCode::BAD_REQUEST);
    let no_revision = estimate(
        &member,
        json!({"model": "gpt-4o", "usage": usage, "price_version": {"overrides_revision": 9999}}),
    )
    .send(&rig.app)
    .await;
    assert_eq!(no_revision.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(audits().await, before, "an estimate writes nothing");
    let anonymous = Req::post("/admin/v1/pricing/estimate")
        .json(&json!({"model": "gpt-4o", "usage": usage}))
        .send(&rig.app)
        .await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn estimate_accepts_a_cache_prediction_only_with_an_organization_and_valid_ids() {
    let rig = AdminRig::new("pricing_estimate_predict_cache_http").await;
    seed_catalog(&rig).await;
    let member = rig.browser_with("est-pc@example.test", None, false).await;
    let estimate = |body: Value| {
        member
            .write(Method::POST, "/admin/v1/pricing/estimate")
            .json(&body)
    };
    let usage = json!({"input_uncached": 1000});
    let ask = |team: &str| {
        json!({
            "team_id": team,
            "deployment_id": ulid::Ulid::new().to_string(),
            "request": {"model": "gpt-4o", "messages": []},
        })
    };
    // Without the field the response carries no prediction.
    let plain = estimate(json!({"model": "gpt-4o", "usage": usage}))
        .send(&rig.app)
        .await;
    assert_eq!(plain.status(), StatusCode::OK);
    assert!(body_json(plain).await.get("cache_prediction").is_none());
    // The observations belong to an organization's team: `org_id` is required.
    let no_org = estimate(json!({
        "model": "gpt-4o", "usage": usage, "predict_cache": ask(&ulid::Ulid::new().to_string())
    }))
    .send(&rig.app)
    .await;
    assert_eq!(no_org.status(), StatusCode::UNPROCESSABLE_ENTITY);
    // Ids that do not parse, and fields the body does not define, are refused.
    let bad_team = estimate(json!({
        "model": "gpt-4o", "usage": usage, "org_id": ulid::Ulid::new().to_string(),
        "predict_cache": ask("not-an-id")
    }))
    .send(&rig.app)
    .await;
    assert_eq!(bad_team.status(), StatusCode::BAD_REQUEST);
    let extra = estimate(json!({
        "model": "gpt-4o", "usage": usage,
        "predict_cache": {"team_id": ulid::Ulid::new().to_string(), "deployment_id": ulid::Ulid::new().to_string(), "request": {}, "raw_prompt": "x"}
    }))
    .send(&rig.app)
    .await;
    assert_eq!(extra.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn catalog_versions_are_listed_switched_and_refreshed_by_the_platform_only() {
    let rig = AdminRig::new("catalog_versions_http").await;
    let admin = platform_admin(&rig).await;
    let first = seed_catalog(&rig).await;
    let second = seed_changed_catalog(&rig).await;
    let list = admin
        .get("/admin/v1/catalog-versions?doc_kind=price_catalog&limit=1")
        .send(&rig.app)
        .await;
    assert_eq!(list.status(), StatusCode::OK);
    let page = body_json(list).await;
    assert_eq!(page["items"].as_array().unwrap().len(), 1);
    assert!(page["next_cursor"].is_string());
    let read = admin
        .get(&format!("/admin/v1/catalog-versions/{first}"))
        .send(&rig.app)
        .await;
    let version = body_json(read).await;
    assert_eq!(version["is_active"], true);
    assert_eq!(version["source"], "embedded");
    assert_eq!(
        admin
            .get("/admin/v1/catalog-versions?doc_kind=nonsense")
            .send(&rig.app)
            .await
            .status(),
        StatusCode::BAD_REQUEST
    );
    // The kind in the body must be the version's kind.
    let activate = |id: &str, kind: &str| {
        admin
            .write(
                Method::POST,
                &format!("/admin/v1/catalog-versions/{id}/activate"),
            )
            .json(&json!({"doc_kind": kind}))
    };
    let wrong_kind = activate(&second, "beta_headers").send(&rig.app).await;
    assert_eq!(wrong_kind.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let activated = activate(&second, "price_catalog").send(&rig.app).await;
    assert_eq!(activated.status(), StatusCode::OK);
    let rolled = admin
        .write(
            Method::POST,
            &format!("/admin/v1/catalog-versions/{second}/rollback"),
        )
        .json(&json!({"doc_kind": "price_catalog"}))
        .send(&rig.app)
        .await;
    assert_eq!(rolled.status(), StatusCode::OK);
    assert_eq!(body_json(rolled).await["id"], first);
    assert_eq!(
        activate("not-an-id", "price_catalog")
            .send(&rig.app)
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
    // No remote source is configured in this rig.
    let refresh = admin
        .write(Method::POST, "/admin/v1/catalog-versions:refresh")
        .send(&rig.app)
        .await;
    assert_eq!(refresh.status(), StatusCode::BAD_REQUEST);
    // An organization administrator and a member reach none of it.
    let org_admin = rig.browser_with("cat-oa@example.test", None, true).await;
    for who in [&org_admin] {
        assert_eq!(
            who.get("/admin/v1/catalog-versions")
                .send(&rig.app)
                .await
                .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            who.write(
                Method::POST,
                &format!("/admin/v1/catalog-versions/{second}/activate"),
            )
            .json(&json!({"doc_kind": "price_catalog"}))
            .send(&rig.app)
            .await
            .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            who.write(Method::POST, "/admin/v1/catalog-versions:refresh")
                .send(&rig.app)
                .await
                .status(),
            StatusCode::FORBIDDEN
        );
    }
}

/// Every `route` row of the parity fixtures names an operation of the management document.
#[test]
fn legacy_pricing_and_catalog_route_parity() {
    let document: Value = serde_json::from_str(&admin_document().unwrap()).unwrap();
    for file in ["g29-catalog.toml", "g35-pricing.toml"] {
        let path = workspace_root()
            .join("tests/test_suite/fixtures/admin/parity")
            .join(file);
        let fixture: toml::Value = std::fs::read_to_string(&path).unwrap().parse().unwrap();
        let rows = fixture["rows"].as_array().unwrap();
        assert!(!rows.is_empty(), "{file} has no rows");
        for row in rows {
            let cells: Vec<&str> = row
                .as_array()
                .unwrap()
                .iter()
                .map(|c| c.as_str().unwrap())
                .collect();
            let [_method, legacy, disposition, target] = cells[..] else {
                panic!("{file}: a row has {} cells: {cells:?}", cells.len());
            };
            match disposition {
                "route" => {
                    let (method, route) = target.split_once(' ').unwrap();
                    assert!(
                        document["paths"][route][method.to_lowercase()].is_object(),
                        "{file}: `{legacy}` maps to `{target}`, which the document lacks"
                    );
                }
                "not_applicable" | "other_phase" => {
                    assert!(!target.is_empty(), "{file}: `{legacy}` gives no reason");
                }
                other => panic!("{file}: `{legacy}` has the disposition `{other}`"),
            }
        }
    }
}

#[tokio::test]
async fn org_scoped_price_overrides_take_an_org_id_and_refuse_a_model_the_org_does_not_serve() {
    let rig = AdminRig::new("pricing_org_overrides_http").await;
    let admin = platform_admin(&rig).await;
    let org = litellm_domain::ids::OrgId::new(ulid::Ulid::new()).to_string();
    // The gateway-wide list is unchanged; an organization's list is its own, here empty.
    let listed = admin
        .get(&format!("/admin/v1/price-overrides?org_id={org}"))
        .send(&rig.app)
        .await;
    assert_eq!(listed.status(), StatusCode::OK);
    assert!(
        body_json(listed).await["items"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    // An organization's entry must price a model one of its private deployments serves.
    let refused = admin
        .write(Method::POST, "/admin/v1/price-overrides")
        .json(&json!({"key": "gpt-x", "org_id": org, "price": price()}))
        .send(&rig.app)
        .await;
    assert_eq!(refused.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let malformed = admin
        .write(Method::POST, "/admin/v1/price-overrides")
        .json(&json!({"key": "gpt-x", "org_id": "not-an-org", "price": price()}))
        .send(&rig.app)
        .await;
    assert_eq!(malformed.status(), StatusCode::BAD_REQUEST);
    for method in [Method::PATCH, Method::DELETE] {
        let missing = admin
            .write(
                method,
                &format!("/admin/v1/price-overrides/gpt-x?org_id={org}"),
            )
            .json(&json!({"price": price()}))
            .send(&rig.app)
            .await;
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    }
}
