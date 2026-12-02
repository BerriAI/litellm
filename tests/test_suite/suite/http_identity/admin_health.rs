//! `GET /admin/v1/deployments/{id}/health-checks` and `GET /admin/v1/health/latest` (the served
//! routes of the legacy `/health/history`, `/health/latest` and `/health`; design §8.26.6,
//! §8.14.1) over the real authentication chain, PostgreSQL and Redis. The manual probe and the
//! pod lookup are the vendor boundary and are never reached by these reads.

use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use futures_util::future::BoxFuture;
use http::StatusCode;
use jiff::{SignedDuration, Timestamp};
use litellm_api_http::admin::extract::AdminAuthority;
use litellm_api_http::session::PublicEdge;
use litellm_app::UlidGen;
use litellm_app::admin::health::{HealthAdmin, HealthParts, PodLookup};
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId};
use litellm_domain::router::policy::K8sEndpoint;
use litellm_infra_postgres::billing::{BillingConfig, PgBillingRepo};
use litellm_infra_postgres::health_checks::PgHealthChecks;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_redis::{KeySpace, RedisHealthStore, RedisManualCheckGate};
use litellm_ports::health::HealthStore;
use litellm_ports::health_log::{
    CheckSource, DeploymentProbe, HealthCheckEntry, HealthCheckLog, ManualCheckError,
};
use litellm_util::redaction::{DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH, SecretRedactor};
use serde_json::Value;
use ulid::Ulid;

use super::admin_identity::AdminRig;
use super::{Base, Req, body_json};

const ENDPOINT: &str = r#"{"kind":"url","base_url":"https://api.example.test/v1"}"#;

struct NoProbe;

impl DeploymentProbe for NoProbe {
    fn check(
        &self,
        _deployment: DeploymentId,
        _requested_by: String,
    ) -> BoxFuture<'_, Result<HealthCheckEntry, ManualCheckError>> {
        Box::pin(async { Err(ManualCheckError::NotFound) })
    }
}

struct NoPods;

impl PodLookup for NoPods {
    fn fresh_pods(
        &self,
        _deployment: DeploymentId,
        _endpoint: &K8sEndpoint,
    ) -> BoxFuture<'_, Result<Vec<IpAddr>, String>> {
        Box::pin(async { Ok(Vec::new()) })
    }
}

/// The health routes over the services of `base`.
pub(super) fn routes<Au: AdminAuthority>(base: &Base, auth: Au, edge: PublicEdge) -> Router {
    let keys = || KeySpace::new(base.redis.prefix());
    litellm_api_http::admin::health::router(
        auth,
        Arc::new(HealthAdmin::new(HealthParts {
            reads: PgHealthChecks::new(&base.pools),
            probe: NoProbe,
            store: Arc::new(RedisHealthStore::new(base.client.clone(), keys()))
                as Arc<dyn HealthStore>,
            billing: PgBillingRepo::new(
                &base.pools,
                BillingConfig {
                    lease_ttl: Duration::from_secs(600),
                    accrual_lookback_days: 7,
                },
                Arc::new(UlidGen),
            ),
            idempotency: PgIdempotencyRepo::new(&base.pools),
            pods: NoPods,
            limiter: RedisManualCheckGate::new(base.client.clone(), keys()),
            redactor: SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).unwrap(),
        })),
        edge,
    )
}

/// A deployment of `owner` (`None`: gateway-wide) with its model group.
async fn deployment(base: &Base, owner: Option<OrgId>) -> DeploymentId {
    let group = ModelGroupId::new(Ulid::new());
    let id = DeploymentId::new(Ulid::new());
    let owner = owner.map(|o| to_uuid(o.ulid()));
    sqlx::query!(
        "INSERT INTO model_groups (id, owner_org, name) VALUES ($1, $2, $3)",
        to_uuid(group.ulid()),
        owner,
        format!("group-{id}")
    )
    .execute(&base.pool)
    .await
    .unwrap();
    let endpoint: Value = serde_json::from_str(ENDPOINT).unwrap();
    sqlx::query!(
        "INSERT INTO deployments (id, model_group_id, owner_org, provider, endpoint, upstream_model)
         VALUES ($1, $2, $3, 'openai', $4, 'gpt-test')",
        to_uuid(id.ulid()),
        to_uuid(group.ulid()),
        owner,
        endpoint
    )
    .execute(&base.pool)
    .await
    .unwrap();
    id
}

async fn record(base: &Base, id: DeploymentId, source: CheckSource, status: &str, age_s: i64) {
    PgHealthChecks::new(&base.pools)
        .record(HealthCheckEntry {
            deployment_id: id,
            model_group_id: None,
            checked_at: Timestamp::now() - SignedDuration::from_secs(age_s),
            source,
            status: status.to_owned(),
            latency_ms: Some(7),
            error_class: None,
            error_message: None,
            checked_by: None,
            instance_id: None,
        })
        .await
        .unwrap();
}

#[tokio::test]
async fn history_pages_newest_first_filters_by_source_and_refuses_bad_parameters() {
    let rig = AdminRig::new("health_http_history").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let id = deployment(&rig.base, None).await;
    record(&rig.base, id, CheckSource::Probe, "unhealthy", 30).await;
    record(&rig.base, id, CheckSource::Manual, "healthy", 20).await;
    record(&rig.base, id, CheckSource::Probe, "healthy", 10).await;
    let uri = format!("/admin/v1/deployments/{id}/health-checks");

    let first = body_json(admin.get(&format!("{uri}?limit=2")).send(&rig.app).await).await;
    let items = first["items"].as_array().unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0]["status"], "healthy", "the newest row leads");
    assert_eq!(items[0]["source"], "probe");
    assert_eq!(items[1]["source"], "manual");
    let cursor = first["next_cursor"].as_str().unwrap().to_owned();
    let second = body_json(
        admin
            .get(&format!("{uri}?limit=2&cursor={cursor}"))
            .send(&rig.app)
            .await,
    )
    .await;
    let rest = second["items"].as_array().unwrap();
    assert_eq!(
        rest.len(),
        1,
        "the page after the cursor holds the oldest row"
    );
    assert_eq!(rest[0]["status"], "unhealthy");
    assert!(second["next_cursor"].is_null());

    let probes = body_json(
        admin
            .get(&format!("{uri}?source=probe"))
            .send(&rig.app)
            .await,
    )
    .await;
    assert_eq!(probes["items"].as_array().unwrap().len(), 2);
    for refused in [
        format!("{uri}?source=bogus"),
        format!("{uri}?cursor=not-a-cursor"),
        format!("{uri}?limit=0"),
        format!("{uri}?from=2030-01-01T00:00:00Z&to=2029-01-01T00:00:00Z"),
    ] {
        let reply = admin.get(&refused).send(&rig.app).await;
        assert!(
            matches!(
                reply.status(),
                StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY
            ),
            "{refused}: {}",
            reply.status()
        );
    }
}

#[tokio::test]
async fn latest_lists_one_row_per_deployment_and_an_org_admin_sees_only_own_org() {
    let rig = AdminRig::new("health_http_latest").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let own = deployment(&rig.base, Some(rig.base.org)).await;
    let global = deployment(&rig.base, None).await;
    for id in [own, global] {
        record(&rig.base, id, CheckSource::Probe, "unhealthy", 20).await;
        record(&rig.base, id, CheckSource::Probe, "healthy", 5).await;
    }

    let all = body_json(admin.get("/admin/v1/health/latest").send(&rig.app).await).await;
    let items = all["items"].as_array().unwrap();
    assert_eq!(items.len(), 2, "one row per deployment");
    assert!(items.iter().all(|row| row["status"] == "healthy"));

    let org_admin = rig.browser_with("health-oa@example.test", None, true).await;
    let scoped = body_json(
        org_admin
            .get("/admin/v1/health/latest")
            .send(&rig.app)
            .await,
    )
    .await;
    let rows = scoped["items"].as_array().unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["deployment_id"], own.to_string());
    let denied = org_admin
        .get(&format!("/admin/v1/deployments/{global}/health-checks"))
        .send(&rig.app)
        .await;
    assert_eq!(denied.status(), StatusCode::FORBIDDEN);

    let anonymous = Req::get("/admin/v1/health/latest").send(&rig.app).await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
}
