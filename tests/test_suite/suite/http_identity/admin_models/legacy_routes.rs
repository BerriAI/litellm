//! The legacy model, credential, access group, fallback, router-settings and Kubernetes pod
//! routes of appendix A.2 (g28, g29, g31, g32), requested at the routes they were mapped to
//! (fixtures `g28-models`, `g28-access-groups`, `g32-routing`). Organization-private models,
//! fallbacks and access groups are core (design 8.17.2): every route answers alike with no
//! license, a lapsed one and a licensed one.

use std::future::Future;
use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use futures_util::future::BoxFuture;
use http::{Method, StatusCode};
use jiff::Timestamp;
use litellm_api_http::admin::extract::AdminAuthority;
use litellm_api_http::session::PublicEdge;
use litellm_app::UlidGen;
use litellm_app::admin::health::{HealthAdmin, HealthParts, PodLookup};
use litellm_app::admin::models::ReachabilityProbe;
use litellm_domain::ids::DeploymentId;
use litellm_domain::router::policy::K8sEndpoint;
use litellm_infra_http::{HttpAgentOutbound, HttpClients, HttpConfig};
use litellm_infra_postgres::admin_models::PgModelAdminRepo;
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_infra_postgres::billing::{BillingConfig, PgBillingRepo};
use litellm_infra_postgres::health_checks::PgHealthChecks;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_redis::{KeySpace, RedisHealthStore, RedisManualCheckGate};
use litellm_ports::admin::{DeploymentProbe as ReachabilityCheck, ModelAdminRepo, ProbeError};
use litellm_ports::health::HealthStore;
use litellm_ports::health_log::{
    CheckSource, DeploymentProbe, HealthCheckEntry, HealthCheckLog, ManualCheckError,
};
use litellm_util::redaction::{DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH, SecretRedactor};
use serde_json::json;

use super::super::admin_identity::{AdminRig, code};
use super::super::{Base, Req};
use super::{CANARY, call, cast, deployment_body, ensure_kek, get, group_body, id, post};
use crate::support::license_kit::Condition;

const POD: &str = "10.0.0.7";

/// The manual check of the rig: a real request to the base address of the stored deployment (the
/// outbound the connection check uses, loopback allowed), recorded as a `manual` health check
/// row. The production probe needs the loaded snapshot (the rig's is never reloaded), an adapter
/// registry, a credential resolver and a billing ledger; this one needs none of them, so the
/// route, its authorization, its once-a-minute window and its row are the real ones.
struct ReachabilityManualProbe {
    deployments: PgModelAdminRepo,
    reach: ReachabilityProbe<HttpAgentOutbound>,
    log: PgHealthChecks,
}

impl DeploymentProbe for ReachabilityManualProbe {
    fn check(
        &self,
        deployment: DeploymentId,
        requested_by: String,
    ) -> BoxFuture<'_, Result<HealthCheckEntry, ManualCheckError>> {
        Box::pin(async move {
            let row = self
                .deployments
                .deployment(deployment)
                .await
                .map_err(|error| ManualCheckError::Failed(error.to_string()))?
                .ok_or(ManualCheckError::NotFound)?;
            let (status, latency_ms, error_class, error_message) =
                match self.reach.probe(&row, None).await {
                    Ok(summary) => (
                        "healthy",
                        u32::try_from(summary.latency_ms).unwrap_or(u32::MAX),
                        None,
                        None,
                    ),
                    Err(error) => {
                        let class = match error {
                            ProbeError::Refused => "refused",
                            ProbeError::Unreachable => "unreachable",
                            ProbeError::Timeout => "timeout",
                            ProbeError::NoAddress => "no_address",
                        };
                        (
                            "unhealthy",
                            0,
                            Some(class.to_owned()),
                            Some(error.to_string()),
                        )
                    }
                };
            let entry = HealthCheckEntry {
                deployment_id: deployment,
                model_group_id: Some(row.model_group_id),
                checked_at: Timestamp::now(),
                source: CheckSource::Manual,
                status: status.to_owned(),
                latency_ms: Some(latency_ms),
                error_class,
                error_message,
                checked_by: Some(requested_by),
                instance_id: None,
            };
            self.log
                .record(entry.clone())
                .await
                .map_err(|error| ManualCheckError::Failed(error.to_string()))?;
            Ok(entry)
        })
    }
}

struct FixedPods;

impl PodLookup for FixedPods {
    fn fresh_pods(
        &self,
        _deployment: DeploymentId,
        _endpoint: &K8sEndpoint,
    ) -> BoxFuture<'_, Result<Vec<IpAddr>, String>> {
        Box::pin(async { Ok(vec![POD.parse().unwrap()]) })
    }
}

/// The health routes of `/admin/v1/deployments/{id}` over the real use case; the pod lookup is a
/// fixed answer (the real resolver is DNS, which is the external boundary), the manual check is
/// `ReachabilityManualProbe`.
pub(in crate::http_identity) fn health_routes<Au: AdminAuthority>(
    base: &Base,
    auth: Au,
    edge: PublicEdge,
) -> Router {
    let service = HealthAdmin::new(HealthParts {
        reads: PgHealthChecks::new(&base.pools),
        probe: ReachabilityManualProbe {
            deployments: PgModelAdminRepo::new(&base.pools),
            reach: ReachabilityProbe::new(Arc::new(HttpAgentOutbound::new(
                Arc::new(HttpClients::new(HttpConfig::default()).unwrap()),
                vec!["127.0.0.0/8".parse().unwrap()],
            ))),
            log: PgHealthChecks::new(&base.pools),
        },
        store: Arc::new(RedisHealthStore::new(
            base.client.clone(),
            KeySpace::new(base.redis.prefix()),
        )) as Arc<dyn HealthStore>,
        billing: PgBillingRepo::new(
            &base.pools,
            BillingConfig {
                lease_ttl: Duration::from_secs(600),
                accrual_lookback_days: 7,
            },
            Arc::new(UlidGen),
        ),
        idempotency: PgIdempotencyRepo::new(&base.pools),
        pods: FixedPods,
        limiter: RedisManualCheckGate::new(base.client.clone(), KeySpace::new(base.redis.prefix())),
        redactor: SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).unwrap(),
        audit: Arc::new(PgAuditSink::new(&base.pools)),
    });
    litellm_api_http::admin::health::router(auth, Arc::new(service), edge)
}

#[derive(Clone, Copy, Debug)]
enum Setup {
    Community,
    Lapsed,
    Licensed,
}

const SETUPS: [Setup; 3] = [Setup::Community, Setup::Lapsed, Setup::Licensed];

async fn apply(rig: &AdminRig, setup: Setup) {
    match setup {
        Setup::Community => {}
        Setup::Lapsed => {
            rig.base
                .condition(Condition::Lapsed, &["scim", "saml_sso"])
                .await
        }
        Setup::Licensed => rig.base.grant(&["scim", "saml_sso"]).await,
    }
}

/// Runs `body` on a fresh rig under every license situation.
async fn under_every_license<F, Fut>(case: &str, body: F)
where
    F: Fn(AdminRig, Setup) -> Fut,
    Fut: Future<Output = ()>,
{
    for setup in SETUPS {
        let rig = AdminRig::new(&format!("{case}_{setup:?}").to_lowercase()).await;
        body(rig, setup).await;
    }
}

fn etag(version: u64) -> String {
    format!("\"{version}\"")
}

/// `POST /model/new`, `POST /model/update`, `PATCH /model/{model_id}/update`,
/// `POST /model/delete`, `POST /model/block`, `POST /model/unblock`,
/// `GET /credentials/by_model/{model_id}`, `POST /model_group/make_public`,
/// `GET /model/settings` at their routes, for an organization's private model.
#[tokio::test]
async fn organization_model_lifecycle_answers_alike_unlicensed_lapsed_and_licensed() {
    under_every_license("legacy_model_life", |rig, setup| async move {
        ensure_kek(&rig).await;
        let c = cast(&rig).await;
        apply(&rig, setup).await;
        let group = post(
            &rig,
            &c.org_admin,
            "/admin/v1/model-groups",
            &group_body(Some(&c.org), "private"),
        )
        .await;
        assert_eq!(group.status, StatusCode::CREATED, "{setup:?}");
        let group_id = id(&group);
        let credential = post(
            &rig,
            &c.org_admin,
            "/admin/v1/credentials",
            &json!({"owner_org_id": c.org, "name": "k", "kind": "api_key",
                    "payload": {"api_key": CANARY}}),
        )
        .await;
        assert_eq!(credential.status, StatusCode::CREATED, "{setup:?}");
        let credential_id = id(&credential);
        // POST /model/new
        let mut body = deployment_body(&group_id, "https://api.example.com");
        body["credential_id"] = json!(credential_id);
        let created = post(&rig, &c.org_admin, "/admin/v1/deployments", &body).await;
        assert_eq!(created.status, StatusCode::CREATED, "{setup:?}");
        assert_eq!(created.body["state"], "enabled");
        let uri = format!("/admin/v1/deployments/{}", id(&created));
        let version = created.body["version"].as_u64().unwrap();
        // GET /credentials/by_model/{model_id}: the deployment names its credential.
        let read = get(&rig, &c.org_admin, &uri).await;
        assert_eq!(
            read.body["credential_id"],
            json!(credential_id),
            "{setup:?}"
        );
        // POST /model/update
        let updated = call(
            &rig,
            &c.org_admin,
            Method::PATCH,
            &uri,
            Some(&json!({"weight": 3})),
            Some(&etag(version)),
        )
        .await;
        assert_eq!(updated.status, StatusCode::OK, "{setup:?}");
        assert_eq!(updated.body["weight"], 3);
        assert_eq!(updated.body["version"], json!(version + 1));
        // PATCH /model/{model_id}/update: a stale version is a conflict, none is required.
        let stale = call(
            &rig,
            &c.org_admin,
            Method::PATCH,
            &uri,
            Some(&json!({"tags": ["t"]})),
            Some(&etag(version)),
        )
        .await;
        assert_eq!(
            (stale.status, code(&stale.body)),
            (StatusCode::CONFLICT, "version_conflict"),
            "{setup:?}"
        );
        let missing = call(
            &rig,
            &c.org_admin,
            Method::PATCH,
            &uri,
            Some(&json!({"tags": ["t"]})),
            None,
        )
        .await;
        assert_eq!(
            missing.status,
            StatusCode::PRECONDITION_REQUIRED,
            "{setup:?}"
        );
        let tagged = call(
            &rig,
            &c.org_admin,
            Method::PATCH,
            &uri,
            Some(&json!({"tags": ["t"]})),
            Some(&etag(version + 1)),
        )
        .await;
        assert_eq!(tagged.body["tags"], json!(["t"]), "{setup:?}");
        // POST /model/block and POST /model/unblock
        let blocked = post(&rig, &c.org_admin, &format!("{uri}/disable"), &json!({})).await;
        assert_eq!(blocked.status, StatusCode::OK, "{setup:?}");
        assert_eq!(blocked.body["state"], "disabled");
        let unblocked = post(&rig, &c.org_admin, &format!("{uri}/enable"), &json!({})).await;
        assert_eq!(unblocked.body["state"], "enabled", "{setup:?}");
        // A member writes none of it.
        for (method, suffix) in [
            (Method::POST, "/disable"),
            (Method::POST, "/enable"),
            (Method::DELETE, ""),
        ] {
            let denied = call(
                &rig,
                &c.member,
                method.clone(),
                &format!("{uri}{suffix}"),
                None,
                None,
            )
            .await;
            assert_eq!(
                denied.status,
                StatusCode::FORBIDDEN,
                "{setup:?} {method} {suffix}"
            );
        }
        // POST /model_group/make_public: only a gateway-wide group can be public (design §8.23.17),
        // so the platform publishes a global group; a member cannot.
        let global = post(
            &rig,
            &c.platform,
            "/admin/v1/model-groups",
            &group_body(None, "hub-visible"),
        )
        .await;
        assert_eq!(global.status, StatusCode::CREATED, "{setup:?}");
        let group_uri = format!("/admin/v1/model-groups/{}/visibility", id(&global));
        let denied = call(
            &rig,
            &c.member,
            Method::PUT,
            &group_uri,
            Some(&json!({"visibility": "public"})),
            Some(&etag(1)),
        )
        .await;
        assert_eq!(denied.status, StatusCode::FORBIDDEN, "{setup:?}");
        let public = call(
            &rig,
            &c.platform,
            Method::PUT,
            &group_uri,
            Some(&json!({"visibility": "public"})),
            Some(&etag(1)),
        )
        .await;
        assert_eq!(public.body["visibility"], "public", "{setup:?}");
        // GET /model/settings: any signed-in caller lists the providers.
        let providers = get(&rig, &c.member, "/admin/v1/meta/providers").await;
        assert_eq!(providers.status, StatusCode::OK, "{setup:?}");
        // POST /model/delete
        let deleted = call(&rig, &c.org_admin, Method::DELETE, &uri, None, None).await;
        assert_eq!(deleted.status, StatusCode::NO_CONTENT, "{setup:?}");
        assert_eq!(
            get(&rig, &c.org_admin, &uri).await.status,
            StatusCode::NOT_FOUND,
            "{setup:?}"
        );
    })
    .await;
}

/// `PATCH /credentials/{credential_name:path}` and `DELETE /credentials/{credential_name:path}`
/// at `/admin/v1/credentials/{id}`.
#[tokio::test]
async fn credential_rename_and_delete_follow_ownership_and_versions() {
    let rig = AdminRig::new("legacy_credential_write").await;
    ensure_kek(&rig).await;
    let c = cast(&rig).await;
    let created = post(
        &rig,
        &c.org_admin,
        "/admin/v1/credentials",
        &json!({"owner_org_id": c.org, "name": "k", "kind": "api_key",
                "payload": {"api_key": CANARY}}),
    )
    .await;
    let uri = format!("/admin/v1/credentials/{}", id(&created));
    let renamed = call(
        &rig,
        &c.org_admin,
        Method::PATCH,
        &uri,
        Some(&json!({"name": "k2"})),
        Some(&etag(1)),
    )
    .await;
    assert_eq!(renamed.body, json!({"version": 2}));
    for who in [&c.member, &c.viewer] {
        let denied = call(
            &rig,
            who,
            Method::PATCH,
            &uri,
            Some(&json!({"name": "k3"})),
            Some(&etag(2)),
        )
        .await;
        assert_eq!(denied.status, StatusCode::FORBIDDEN);
        let denied = call(&rig, who, Method::DELETE, &uri, None, None).await;
        assert_eq!(denied.status, StatusCode::FORBIDDEN);
    }
    assert_eq!(get(&rig, &c.org_admin, &uri).await.body["name"], "k2");
    let deleted = call(&rig, &c.org_admin, Method::DELETE, &uri, None, None).await;
    assert_eq!(deleted.status, StatusCode::NO_CONTENT);
    assert_eq!(
        get(&rig, &c.org_admin, &uri).await.status,
        StatusCode::NOT_FOUND
    );
}

/// `PUT /v1/access_group/{id}`, `DELETE /v1/access_group/{id}`, `PUT
/// /access_group/{name}/update`, `DELETE /access_group/{name}/delete`, `PUT
/// /v1/unified_access_group/{id}` and `DELETE /v1/unified_access_group/{id}`: one resource, so
/// each family renames with the version last read and deletes the same way.
#[tokio::test]
async fn access_group_rename_and_delete_serve_every_legacy_family() {
    under_every_license("legacy_access_group", |rig, setup| async move {
        let c = cast(&rig).await;
        apply(&rig, setup).await;
        for family in ["v1-access-group", "access-group-update", "unified"] {
            let created = post(
                &rig,
                &c.platform,
                "/admin/v1/access-groups",
                &json!({"name": family}),
            )
            .await;
            assert_eq!(created.status, StatusCode::CREATED, "{setup:?} {family}");
            let uri = format!("/admin/v1/access-groups/{}", id(&created));
            let version = get(&rig, &c.platform, &uri).await.body["version"]
                .as_u64()
                .unwrap();
            let missing = call(
                &rig,
                &c.platform,
                Method::PATCH,
                &uri,
                Some(&json!({"name": "renamed"})),
                None,
            )
            .await;
            assert_eq!(
                missing.status,
                StatusCode::PRECONDITION_REQUIRED,
                "{family}"
            );
            let unknown = call(
                &rig,
                &c.platform,
                Method::PATCH,
                &uri,
                Some(&json!({"nope": 1})),
                Some(&etag(version)),
            )
            .await;
            assert_eq!(unknown.status, StatusCode::BAD_REQUEST, "{family}");
            let denied = call(
                &rig,
                &c.member,
                Method::PATCH,
                &uri,
                Some(&json!({"name": "renamed"})),
                Some(&etag(version)),
            )
            .await;
            assert_eq!(denied.status, StatusCode::FORBIDDEN, "{family}");
            let renamed = call(
                &rig,
                &c.platform,
                Method::PATCH,
                &uri,
                Some(&json!({"name": format!("{family}-renamed"), "description": "d"})),
                Some(&etag(version)),
            )
            .await;
            assert_eq!(renamed.status, StatusCode::OK, "{setup:?} {family}");
            let stale = call(
                &rig,
                &c.platform,
                Method::PATCH,
                &uri,
                Some(&json!({"name": "again"})),
                Some(&etag(version)),
            )
            .await;
            assert_eq!(
                (stale.status, code(&stale.body)),
                (StatusCode::CONFLICT, "version_conflict"),
                "{family}"
            );
            assert_eq!(
                get(&rig, &c.platform, &uri).await.body["name"],
                json!(format!("{family}-renamed"))
            );
            let denied = call(&rig, &c.member, Method::DELETE, &uri, None, None).await;
            assert_eq!(denied.status, StatusCode::FORBIDDEN, "{family}");
            let deleted = call(&rig, &c.platform, Method::DELETE, &uri, None, None).await;
            assert_eq!(deleted.status, StatusCode::NO_CONTENT, "{setup:?} {family}");
            assert_eq!(
                get(&rig, &c.platform, &uri).await.status,
                StatusCode::NOT_FOUND,
                "{family}"
            );
        }
    })
    .await;
}

/// `POST /model_hub/update_useful_links` at `PUT /admin/v1/hub-settings`: links are https only,
/// and only a platform administrator writes them.
#[tokio::test]
async fn hub_useful_links_are_https_only_and_platform_written() {
    let rig = AdminRig::new("legacy_hub_links").await;
    let c = cast(&rig).await;
    let links = json!({"public_catalog": true, "introduction": "Models",
                       "useful_links": ["https://docs.example.com"]});
    let written = call(
        &rig,
        &c.platform,
        Method::PUT,
        "/admin/v1/hub-settings",
        Some(&links),
        None,
    )
    .await;
    assert_eq!(written.status, StatusCode::OK);
    let read = get(&rig, &c.platform, "/admin/v1/hub-settings").await;
    assert_eq!(
        read.body["value"]["useful_links"],
        json!(["https://docs.example.com"])
    );
    let plain = json!({"public_catalog": true, "introduction": null,
                       "useful_links": ["http://docs.example.com"]});
    let refused = call(
        &rig,
        &c.platform,
        Method::PUT,
        "/admin/v1/hub-settings",
        Some(&plain),
        None,
    )
    .await;
    assert!(matches!(
        refused.status,
        StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY
    ));
    for who in [&c.org_admin, &c.member] {
        let denied = call(
            &rig,
            who,
            Method::PUT,
            "/admin/v1/hub-settings",
            Some(&links),
            None,
        )
        .await;
        assert_eq!(denied.status, StatusCode::FORBIDDEN);
    }
    let anonymous = Req::new(Method::PUT, "/admin/v1/hub-settings")
        .json(&links)
        .send(&rig.app)
        .await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
}

/// `GET [/v1]/model/deprecations`: the deprecation date is a capability of the model group, read
/// with the group (null when the catalog has none, null for a group with nothing to price).
#[tokio::test]
async fn model_group_reads_carry_the_catalog_deprecation_date() {
    let rig = AdminRig::new("legacy_deprecations").await;
    let c = cast(&rig).await;
    let mut ids = Vec::new();
    for (name, model) in [("old", "gpt-old"), ("current", "gpt-test")] {
        let group = id(&post(
            &rig,
            &c.platform,
            "/admin/v1/model-groups",
            &group_body(None, name),
        )
        .await);
        let mut deployment = deployment_body(&group, "https://api.example.com");
        deployment["upstream_model"] = json!(model);
        assert_eq!(
            post(&rig, &c.platform, "/admin/v1/deployments", &deployment)
                .await
                .status,
            StatusCode::CREATED
        );
        ids.push(group);
    }
    let one = get(
        &rig,
        &c.platform,
        &format!("/admin/v1/model-groups/{}", ids[0]),
    )
    .await;
    assert_eq!(one.body["info"]["deprecation_date"], "2026-06-30");
    let listed = get(&rig, &c.platform, "/admin/v1/model-groups").await;
    let items = listed.body["items"].as_array().unwrap();
    let find = |name: &str| items.iter().find(|g| g["name"] == name).unwrap();
    assert_eq!(find("old")["info"]["deprecation_date"], "2026-06-30");
    assert!(find("current")["info"]["deprecation_date"].is_null());
    // A viewer reads the same list; an anonymous caller reads nothing.
    assert_eq!(
        get(&rig, &c.viewer, "/admin/v1/model-groups").await.status,
        StatusCode::OK
    );
    let anonymous = Req::get("/admin/v1/model-groups").send(&rig.app).await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
}

/// `POST /fallback`, `GET /fallback/{model}`, `DELETE /fallback/{model}`: the three chains of a
/// group are written whole with the version last read, an empty write clears them, and a chain
/// longer than the limit is refused. `GET /router/fields` names that limit and
/// `GET /router/settings` is the platform's routing defaults.
#[tokio::test]
async fn fallback_chains_are_set_read_cleared_and_bounded() {
    under_every_license("legacy_fallbacks", |rig, setup| async move {
        let c = cast(&rig).await;
        apply(&rig, setup).await;
        let mut backups = Vec::new();
        for n in 0..6 {
            backups.push(id(&post(
                &rig,
                &c.platform,
                "/admin/v1/model-groups",
                &group_body(None, &format!("backup{n}")),
            )
            .await));
        }
        let primary = id(&post(
            &rig,
            &c.platform,
            "/admin/v1/model-groups",
            &group_body(None, "primary"),
        )
        .await);
        let uri = format!("/admin/v1/model-groups/{primary}/fallbacks");
        let chains = json!({"general": ["backup0"], "context_window": ["backup1"],
                            "content_policy": ["backup2"]});
        let missing = call(&rig, &c.platform, Method::PUT, &uri, Some(&chains), None).await;
        assert_eq!(
            missing.status,
            StatusCode::PRECONDITION_REQUIRED,
            "{setup:?}"
        );
        // POST /fallback
        let set = call(
            &rig,
            &c.platform,
            Method::PUT,
            &uri,
            Some(&chains),
            Some(&etag(1)),
        )
        .await;
        assert_eq!(set.status, StatusCode::OK, "{setup:?}");
        assert_eq!(set.body["general"], json!([backups[0]]));
        assert_eq!(set.body["context_window"], json!([backups[1]]));
        assert_eq!(set.body["content_policy"], json!([backups[2]]));
        // GET /fallback/{model}
        let read = get(&rig, &c.platform, &uri).await;
        assert_eq!(
            read.body["context_window"],
            json!([backups[1]]),
            "{setup:?}"
        );
        assert_eq!(read.etag.as_deref(), Some("\"2\""));
        // A chain over the limit of `GET /router/fields` is refused and changes nothing.
        let fields = get(&rig, &c.member, "/admin/v1/meta/routing-fields").await;
        let limit =
            usize::try_from(fields.body["fallbacks"]["max_chain_len"].as_u64().unwrap()).unwrap();
        assert!(
            limit < backups.len(),
            "the rig has more groups than the limit"
        );
        let names: Vec<String> = (0..=limit).map(|n| format!("backup{n}")).collect();
        let long = call(
            &rig,
            &c.platform,
            Method::PUT,
            &uri,
            Some(&json!({"general": names})),
            Some(&etag(2)),
        )
        .await;
        assert_eq!(
            (long.status, code(&long.body)),
            (StatusCode::UNPROCESSABLE_ENTITY, "validation_failed"),
            "{setup:?}"
        );
        assert_eq!(
            get(&rig, &c.platform, &uri).await.body["general"],
            json!([backups[0]])
        );
        // A member cannot write; an organization administrator cannot write a global group.
        for who in [&c.member, &c.org_admin] {
            let denied = call(&rig, who, Method::PUT, &uri, Some(&chains), Some(&etag(2))).await;
            assert_eq!(denied.status, StatusCode::FORBIDDEN, "{setup:?}");
        }
        // DELETE /fallback/{model}: an empty write clears all three chains.
        let cleared = call(
            &rig,
            &c.platform,
            Method::PUT,
            &uri,
            Some(&json!({})),
            Some(&etag(2)),
        )
        .await;
        assert_eq!(cleared.status, StatusCode::OK, "{setup:?}");
        for chain in ["general", "context_window", "content_policy"] {
            assert_eq!(
                get(&rig, &c.platform, &uri).await.body[chain],
                json!([]),
                "{setup:?} {chain}"
            );
        }
        // GET /router/settings: the platform reads the defaults; an organization does not.
        // A setting never written is a 404 (design §8.11 settings), so the platform writes first.
        let written = call(
            &rig,
            &c.platform,
            Method::PUT,
            "/admin/v1/routing-defaults",
            Some(&json!({})),
            None,
        )
        .await;
        assert_eq!(written.status, StatusCode::OK, "{setup:?}");
        let defaults = get(&rig, &c.platform, "/admin/v1/routing-defaults").await;
        assert_eq!(defaults.status, StatusCode::OK, "{setup:?}");
        assert_eq!(defaults.body["namespace"], "routing-defaults");
        assert_eq!(
            get(&rig, &c.org_admin, "/admin/v1/routing-defaults")
                .await
                .status,
            StatusCode::FORBIDDEN
        );
    })
    .await;
}

/// `GET /model/{model_id}/kubernetes_pods` at `GET /admin/v1/deployments/{id}/k8s-pods`: platform
/// callers read a fresh lookup; other callers, a deployment that is not a Kubernetes Service and
/// an unknown deployment are refused alike what the design says.
#[tokio::test]
async fn kubernetes_pods_are_read_by_platform_callers_only() {
    let rig = AdminRig::new("legacy_k8s_pods").await;
    let c = cast(&rig).await;
    let group = id(&post(
        &rig,
        &c.platform,
        "/admin/v1/model-groups",
        &group_body(None, "pods"),
    )
    .await);
    let mut service = deployment_body(&group, "https://unused.example.com");
    service["endpoint"] = json!({"kind": "k8s_service", "scheme": "http",
        "service_host": "svc.ns.svc.cluster.local", "port": 8080,
        "allowed_cidrs": ["10.0.0.0/8"]});
    let pods = post(&rig, &c.platform, "/admin/v1/deployments", &service).await;
    assert_eq!(pods.status, StatusCode::CREATED, "{}", pods.body);
    let plain = post(
        &rig,
        &c.platform,
        "/admin/v1/deployments",
        &deployment_body(&group, "https://api.example.com"),
    )
    .await;
    let uri = format!("/admin/v1/deployments/{}/k8s-pods", id(&pods));
    for who in [&c.platform, &c.viewer] {
        let seen = get(&rig, who, &uri).await;
        assert_eq!(seen.status, StatusCode::OK);
        assert_eq!(seen.body["service_host"], "svc.ns.svc.cluster.local");
        assert_eq!(seen.body["pod_ips"], json!([POD]));
        assert_eq!(seen.body["pod_count"], 1);
    }
    for who in [&c.org_admin, &c.member] {
        assert_eq!(get(&rig, who, &uri).await.status, StatusCode::FORBIDDEN);
    }
    let not_service = get(
        &rig,
        &c.platform,
        &format!("/admin/v1/deployments/{}/k8s-pods", id(&plain)),
    )
    .await;
    assert_eq!(
        (not_service.status, code(&not_service.body)),
        (StatusCode::BAD_REQUEST, "not_k8s_service")
    );
    let unknown = get(
        &rig,
        &c.platform,
        &format!("/admin/v1/deployments/{}/k8s-pods", ulid::Ulid::new()),
    )
    .await;
    assert_eq!(unknown.status, StatusCode::NOT_FOUND);
}
