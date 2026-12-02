//! `GET /admin/v1/system/dependencies` and `POST /admin/v1/system/dependencies:test`, the served
//! equivalent of the legacy `/health/readiness/details` (design §8.11.8): the status of the
//! gateway's dependencies for a platform administrator, a connection test only on request.

use http::{Method, StatusCode};
use litellm_infra_postgres::kek::PgKekStore;
use litellm_ports::secrets::{KekId, KekStore};
use serde_json::json;

use super::admin_identity::AdminRig;
use super::body_json;

#[tokio::test]
async fn dependencies_list_status_without_probing_and_the_test_route_probes() {
    let rig = AdminRig::new("system_dependencies_http").await;
    PgKekStore::new(&rig.base.pools)
        .initialize(&KekId("kek-a".to_owned()))
        .await
        .unwrap();
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;

    let listed = admin
        .get("/admin/v1/system/dependencies")
        .send(&rig.app)
        .await;
    assert_eq!(listed.status(), StatusCode::OK);
    let body = body_json(listed).await;
    let item = &body["items"][0];
    assert_eq!(item["name"], json!("postgres"));
    assert_eq!(item["configured"], json!(true));
    assert!(
        item["reachable"].is_null(),
        "a plain read does not probe the dependency: {item}"
    );

    let tested = admin
        .write(Method::POST, "/admin/v1/system/dependencies:test")
        .json(&json!({}))
        .send(&rig.app)
        .await;
    assert_eq!(tested.status(), StatusCode::OK);
    assert_eq!(
        body_json(tested).await["items"][0]["reachable"],
        json!(true)
    );

    let member = rig
        .browser_with("deps-member@example.test", None, false)
        .await;
    for denied in [
        member
            .get("/admin/v1/system/dependencies")
            .send(&rig.app)
            .await,
        member
            .write(Method::POST, "/admin/v1/system/dependencies:test")
            .json(&json!({}))
            .send(&rig.app)
            .await,
    ] {
        assert_eq!(denied.status(), StatusCode::FORBIDDEN);
    }
}
