//! `/admin/v1/system/*`, `/admin/v1/job-runs` and `/admin/v1/cache/*` (plan P10 Tasks 22 and 23;
//! design §8.11.8, §8.23.26) over the real authentication chain.

use std::time::Duration;

use axum::Router;
use futures_util::future::BoxFuture;
use http::{Method, StatusCode};
use jiff::Timestamp;
use litellm_api_http::admin::extract::AdminAuthority;
use litellm_api_http::session::PublicEdge;
use litellm_app::admin::cache::CacheAdminService;
use litellm_app::admin::provider_connections::ProviderConnections;
use litellm_app::admin::system::SystemService;
use litellm_app::secrets::TeamSealer;
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::authz::Role;
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::instances::PgInstanceRegistry;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::provider_connections::PgPersonalConnections;
use litellm_infra_postgres::system_admin::PgSystemRepo;
use litellm_infra_postgres::team_deks::PgTeamDekRepo;
use litellm_infra_redis::RedisPersonalTokens;
use litellm_infra_redis::{KeySpace, RedisCacheAdmin};
use litellm_infra_secrets::KeyRing;
use litellm_ports::provider_connections::{
    FlowError, FlowPoll, FlowResume, FlowStart, PersonalCredential, PersonalFlow, PersonalFlows,
};
use litellm_ports::secrets::{Envelope, TeamDekRepo};
use litellm_ports::secrets::{KekId, KekStore};
use litellm_ports::system_admin::{DependencyStatus, SystemProbe};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::admin_audit::member_of_fixture_team;
use super::admin_identity::{AdminRig, code};
use super::{Base, body_json};

/// The facts of the instance: break-glass on, one KEK, one egress address.
struct Probe;

impl SystemProbe for Probe {
    fn license_expires_at(&self) -> Option<Timestamp> {
        None
    }

    fn redis_degraded(&self) -> bool {
        false
    }

    fn break_glass_enabled(&self) -> bool {
        true
    }

    fn dropped_request_logs(&self) -> Option<u64> {
        None
    }

    fn loaded_keks(&self) -> Vec<KekId> {
        vec![KekId("kek-a".to_owned()), KekId("kek-b".to_owned())]
    }

    fn egress_ips(&self) -> Vec<String> {
        vec!["203.0.113.7".to_owned()]
    }

    fn dependencies(&self, test: bool) -> BoxFuture<'_, Vec<DependencyStatus>> {
        Box::pin(async move {
            vec![DependencyStatus {
                name: "postgres",
                configured: true,
                reachable: test.then_some(true),
                latency_ms: None,
                error_class: None,
                basis: "configuration_only",
            }]
        })
    }

    fn secret_backends(&self, test: bool) -> BoxFuture<'_, Vec<DependencyStatus>> {
        Box::pin(async move {
            vec![DependencyStatus {
                name: "vault",
                configured: true,
                reachable: test.then_some(true),
                latency_ms: None,
                error_class: None,
                basis: "configuration_only",
            }]
        })
    }

    fn heartbeat_ttl(&self) -> Duration {
        Duration::from_secs(60)
    }
}

/// The system and cache routes over the rig's databases.
pub(super) fn routes<Au: AdminAuthority>(
    base: &Base,
    snapshot: litellm_app::config::SnapshotHandle,
    auth: Au,
    edge: PublicEdge,
) -> Router {
    let keys = || KeySpace::new(base.redis.prefix());
    let system = litellm_api_http::admin::system::router(
        auth.clone(),
        std::sync::Arc::new(SystemService::new(
            PgSystemRepo::new(&base.pools),
            PgKekStore::new(&base.pools),
            PgInstanceRegistry::new(&base.pools),
            Probe,
            PgAuditSink::new(&base.pools),
            SystemClock,
            UlidGen,
        )),
        edge.clone(),
    );
    let cache = litellm_api_http::admin::cache::router(
        auth.clone(),
        std::sync::Arc::new(CacheAdminService::new(
            RedisCacheAdmin::new(base.client.clone(), keys()),
            PgIdempotencyRepo::new(&base.pools),
            PgAuditSink::new(&base.pools),
            UlidGen,
        )),
        edge.clone(),
    );
    let connections = litellm_api_http::admin::provider_connections::router(
        auth,
        std::sync::Arc::new(ProviderConnections::new(
            PgPersonalConnections::new(&base.pools),
            FakeFlows,
            TeamSealer::new(
                KeyRing::from_material(KekId(KEK.to_owned()), SecretValue::new(MATERIAL))
                    .unwrap()
                    .merge(super::admin_collab::ring())
                    .unwrap(),
                PgTeamDekRepo::new(&base.pools),
                snapshot,
                Duration::from_secs(60),
                16,
            ),
            RedisPersonalTokens::new(base.client.clone(), keys()),
            SystemClock,
            UlidGen,
        )),
        edge,
    );
    system.merge(cache).merge(connections)
}

async fn ready(rig: &AdminRig) {
    PgKekStore::new(&rig.base.pools)
        .initialize(&KekId("kek-a".to_owned()))
        .await
        .unwrap();
    rig.bootstrap().await;
}

#[tokio::test]
async fn warnings_can_be_acknowledged_and_org_admins_reach_nothing() {
    let rig = AdminRig::new("ops_system").await;
    ready(&rig).await;
    let admin = rig.admin_browser().await;
    let listed = body_json(admin.get("/admin/v1/system/warnings").send(&rig.app).await).await;
    let id = listed["items"][0]["id"].as_str().unwrap().to_owned();
    assert_eq!(listed["items"][0]["kind"], json!("break_glass_enabled"));
    let until = (Timestamp::now() + jiff::SignedDuration::from_hours(2)).to_string();
    let acked = admin
        .write(Method::PATCH, &format!("/admin/v1/system/warnings/{id}"))
        .json(&json!({"action": "snooze", "until": until}))
        .send(&rig.app)
        .await;
    assert_eq!(acked.status(), StatusCode::NO_CONTENT);
    let after = body_json(admin.get("/admin/v1/system/warnings").send(&rig.app).await).await;
    assert!(after["items"].as_array().unwrap().is_empty());
    let too_long = (Timestamp::now() + jiff::SignedDuration::from_hours(24 * 31)).to_string();
    let refused = admin
        .write(Method::PATCH, &format!("/admin/v1/system/warnings/{id}"))
        .json(&json!({"action": "snooze", "until": too_long}))
        .send(&rig.app)
        .await;
    assert_eq!(refused.status(), StatusCode::UNPROCESSABLE_ENTITY);

    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    for path in [
        "/admin/v1/system/warnings",
        "/admin/v1/system/instances",
        "/admin/v1/system/dependencies",
        "/admin/v1/system/secret-backends",
        "/admin/v1/system/kek",
        "/admin/v1/job-runs",
        "/admin/v1/cache/ping",
        "/admin/v1/cache/info",
    ] {
        let denied = org_admin.get(path).send(&rig.app).await;
        assert_eq!(denied.status(), StatusCode::FORBIDDEN, "{path}");
        assert_eq!(code(&body_json(denied).await), "forbidden");
    }
}

#[tokio::test]
async fn connectivity_tests_ignore_a_url_in_the_body_and_status_has_fixed_fields() {
    let rig = AdminRig::new("ops_backends").await;
    ready(&rig).await;
    let admin = rig.admin_browser().await;
    let tested = admin
        .write(Method::POST, "/admin/v1/system/secret-backends:test")
        .json(&json!({"url": "http://169.254.169.254/latest/meta-data"}))
        .send(&rig.app)
        .await;
    assert_eq!(tested.status(), StatusCode::OK);
    let body: Value = body_json(tested).await;
    let item = body["items"][0].as_object().unwrap();
    let mut names: Vec<&str> = item.keys().map(String::as_str).collect();
    names.sort_unstable();
    assert_eq!(
        names,
        [
            "basis",
            "configured",
            "error_class",
            "latency_ms",
            "name",
            "reachable"
        ]
    );
    let egress = body_json(
        admin
            .get("/admin/v1/system/egress-ips")
            .send(&rig.app)
            .await,
    )
    .await;
    assert_eq!(egress["items"], json!(["203.0.113.7"]));
}

#[tokio::test]
async fn egress_ips_are_readable_with_system_read_or_mcp_server_write_and_refused_otherwise() {
    let rig = AdminRig::new("ops_egress").await;
    ready(&rig).await;
    // Ruling 139: system:read holders, and whoever writes MCP servers in some organization.
    let viewer = rig
        .browser_with("pv3@example.test", Some(Role::PlatformViewer), false)
        .await;
    let org_admin = rig.browser_with("oa3@example.test", None, true).await;
    for (who, caller) in [("platform_viewer", &viewer), ("org_admin", &org_admin)] {
        let read = caller
            .get("/admin/v1/system/egress-ips")
            .send(&rig.app)
            .await;
        assert_eq!(read.status(), StatusCode::OK, "{who}");
        assert_eq!(body_json(read).await["items"], json!(["203.0.113.7"]), "{who}");
    }
    let plain = rig.browser_with("plain@example.test", None, false).await;
    let team_admin =
        member_of_fixture_team(&rig, "ta3@example.test", Role::TeamAdmin).await;
    let member = member_of_fixture_team(&rig, "m3@example.test", Role::Member).await;
    for (who, caller) in [
        ("plain", &plain),
        ("team_admin", &team_admin),
        ("member", &member),
    ] {
        let denied = caller
            .get("/admin/v1/system/egress-ips")
            .send(&rig.app)
            .await;
        assert_eq!(denied.status(), StatusCode::FORBIDDEN, "{who}");
        assert_eq!(code(&body_json(denied).await), "forbidden");
    }
}

#[tokio::test]
async fn kek_rotation_needs_a_loaded_target() {
    let rig = AdminRig::new("ops_kek").await;
    ready(&rig).await;
    let admin = rig.admin_browser().await;
    let unknown = admin
        .write(Method::POST, "/admin/v1/system/kek")
        .json(&json!({"target_kek_id": "kek-z"}))
        .send(&rig.app)
        .await;
    assert_eq!(unknown.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let started = admin
        .write(Method::POST, "/admin/v1/system/kek")
        .json(&json!({"target_kek_id": "kek-b"}))
        .send(&rig.app)
        .await;
    assert_eq!(started.status(), StatusCode::OK);
    let state = body_json(admin.get("/admin/v1/system/kek").send(&rig.app).await).await;
    assert_eq!(state["phase"], json!("waiting_for_instances"));
    assert_eq!(state["target"], json!("kek-b"));
}

#[tokio::test]
async fn flush_requires_an_idempotency_key_and_a_platform_administrator() {
    let rig = AdminRig::new("ops_cache").await;
    ready(&rig).await;
    let admin = rig.admin_browser().await;
    let body = json!({"namespace": rig.base.team.to_string()});
    let missing = admin
        .write(Method::POST, "/admin/v1/cache/flush")
        .json(&body)
        .send(&rig.app)
        .await;
    assert_eq!(missing.status(), StatusCode::BAD_REQUEST);
    assert_eq!(code(&body_json(missing).await), "idempotency_key_required");
    let flushed = admin
        .write(Method::POST, "/admin/v1/cache/flush")
        .header("idempotency-key", "flush-http-1")
        .json(&body)
        .send(&rig.app)
        .await;
    assert_eq!(flushed.status(), StatusCode::OK);
    assert_eq!(body_json(flushed).await["removed"], json!(0));
    let org_admin = rig.browser_with("oa2@example.test", None, true).await;
    let denied = org_admin
        .write(Method::POST, "/admin/v1/cache/flush")
        .header("idempotency-key", "flush-http-2")
        .json(&body)
        .send(&rig.app)
        .await;
    assert_eq!(denied.status(), StatusCode::FORBIDDEN);
}

const KEK: &str = "kek-a";
/// 32 zero bytes, base64: the key ring of the rig's sealer, so a test can create the same
/// team data key the service opens.
const MATERIAL: &str = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=";
const TOKEN: &str = "gho_httpleaktest0123456789abcdefghijkl";

/// A device flow that answers from the credential's name: `github-copilot` is granted on the
/// first poll, `pending-copilot` never is.
struct FakeFlow {
    grants: bool,
}

impl PersonalFlow for FakeFlow {
    fn host(&self) -> &str {
        "github.example.test"
    }

    fn start(&self) -> BoxFuture<'_, Result<FlowStart, FlowError>> {
        Box::pin(async {
            Ok(FlowStart {
                user_code: "WXYZ-9876".to_owned(),
                verification_uri: "https://github.example.test/login/device".to_owned(),
                interval_s: 5,
                expires_in_s: 900,
                host: "github.example.test".to_owned(),
                device_code: SecretValue::new("device-code-secret"),
            })
        })
    }

    fn poll<'a>(&'a self, _resume: &'a FlowResume) -> BoxFuture<'a, Result<FlowPoll, FlowError>> {
        Box::pin(async move {
            Ok(if self.grants {
                FlowPoll::Granted {
                    token: SecretValue::new(TOKEN),
                    login: Some("octocat".to_owned()),
                }
            } else {
                FlowPoll::Pending
            })
        })
    }
}

struct FakeFlows;

impl PersonalFlows for FakeFlows {
    fn flow<'a>(
        &'a self,
        credential: &'a PersonalCredential,
    ) -> BoxFuture<'a, Result<std::sync::Arc<dyn PersonalFlow>, FlowError>> {
        Box::pin(async move {
            Ok(std::sync::Arc::new(FakeFlow {
                grants: credential.name == "github-copilot",
            }) as std::sync::Arc<dyn PersonalFlow>)
        })
    }
}

async fn personal_credential(rig: &AdminRig, name: &str) {
    sqlx::query!(
        "INSERT INTO credentials (id, name, credential_kind, allowed_provider, ciphertext,
                                  wrapped_dek, kek_id, per_user_oauth)
         VALUES ($1, $2, 'oauth_device', 'github_copilot', '\\x00'::bytea, '\\x00'::bytea,
                 'kek-a', true)",
        litellm_infra_postgres::ids::to_uuid(ulid::Ulid::new()),
        name
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
}

/// The data key of the fixture team, created the way the sealer will open it.
async fn team_key(rig: &AdminRig) {
    let kek = KekId(KEK.to_owned());
    let ring = KeyRing::from_material(kek.clone(), SecretValue::new(MATERIAL)).unwrap();
    PgTeamDekRepo::new(&rig.base.pools)
        .get_or_create(rig.base.team, &kek, || ring.new_wrapped_data_key(&kek))
        .await
        .unwrap();
}

#[tokio::test]
async fn provider_connection_routes_list_start_poll_delete_and_never_show_the_token() {
    let rig = AdminRig::new("ops_connections").await;
    ready(&rig).await;
    personal_credential(&rig, "github-copilot").await;
    personal_credential(&rig, "pending-copilot").await;
    team_key(&rig).await;
    let user = rig
        .base
        .user_with_password("dev@example.test", super::PASSWORD)
        .await;
    rig.base
        .tenancy
        .add_membership(
            &rig.base.root,
            litellm_ports::tenancy::NewMembership {
                user,
                org: rig.base.org,
                team: Some(rig.base.team),
                project: None,
                role: litellm_domain::authz::Role::Member,
            },
        )
        .await
        .unwrap();
    let me = rig.login("dev@example.test", super::PASSWORD).await;
    let mut seen = String::new();
    let mut record = |text: String| seen.push_str(&text);

    let listed = me
        .get("/admin/v1/me/provider-connections")
        .send(&rig.app)
        .await;
    assert_eq!(listed.status(), StatusCode::OK);
    let body = body_json(listed).await;
    record(body.to_string());
    assert_eq!(body["items"].as_array().unwrap().len(), 2);
    assert_eq!(body["items"][0]["connected"], json!(false));

    let started = me
        .write(
            Method::POST,
            "/admin/v1/me/provider-connections/github-copilot/start",
        )
        .json(&json!({}))
        .send(&rig.app)
        .await;
    assert_eq!(started.status(), StatusCode::OK);
    let started = body_json(started).await;
    assert_eq!(started["user_code"], json!("WXYZ-9876"));
    assert_eq!(started["interval"], json!(5));
    let handle = started["flow_handle"].as_str().unwrap().to_owned();
    record(started.to_string());

    let polled = me
        .write(
            Method::POST,
            "/admin/v1/me/provider-connections/github-copilot/poll",
        )
        .json(&json!({"flow_handle": handle}))
        .send(&rig.app)
        .await;
    assert_eq!(polled.status(), StatusCode::OK);
    let polled = body_json(polled).await;
    assert_eq!(polled["status"], json!("connected"));
    record(polled.to_string());

    let after = body_json(
        me.get("/admin/v1/me/provider-connections")
            .send(&rig.app)
            .await,
    )
    .await;
    record(after.to_string());
    let connected = after["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["credential_name"] == json!("github-copilot"))
        .unwrap();
    assert_eq!(connected["connected"], json!(true));
    assert_eq!(connected["github_login"], json!("octocat"));
    assert_eq!(
        connected.as_object().unwrap().len(),
        5,
        "credential_name, provider, connected, github_login, connected_at"
    );

    let pending = me
        .write(
            Method::POST,
            "/admin/v1/me/provider-connections/pending-copilot/poll",
        )
        .json(&json!({"flow_handle": handle}))
        .send(&rig.app)
        .await;
    assert_eq!(
        pending.status(),
        StatusCode::BAD_REQUEST,
        "a handle of another credential is refused"
    );

    // Another user sees the credential but not my connection, and cannot delete mine.
    let other_user = rig
        .base
        .user_with_password("other@example.test", super::PASSWORD)
        .await;
    rig.base
        .tenancy
        .add_membership(
            &rig.base.root,
            litellm_ports::tenancy::NewMembership {
                user: other_user,
                org: rig.base.org,
                team: Some(rig.base.team),
                project: None,
                role: litellm_domain::authz::Role::Member,
            },
        )
        .await
        .unwrap();
    let other = rig.login("other@example.test", super::PASSWORD).await;
    let theirs = body_json(
        other
            .get("/admin/v1/me/provider-connections")
            .send(&rig.app)
            .await,
    )
    .await;
    assert!(
        theirs["items"]
            .as_array()
            .unwrap()
            .iter()
            .all(|item| item["connected"] == json!(false))
    );
    let unknown = other
        .write(Method::DELETE, "/admin/v1/me/provider-connections/not-mine")
        .send(&rig.app)
        .await;
    assert_eq!(unknown.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        other
            .write(
                Method::DELETE,
                "/admin/v1/me/provider-connections/github-copilot"
            )
            .send(&rig.app)
            .await
            .status(),
        StatusCode::NO_CONTENT
    );
    let mine = body_json(
        me.get("/admin/v1/me/provider-connections")
            .send(&rig.app)
            .await,
    )
    .await;
    assert!(
        mine["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| item["connected"] == json!(true)),
        "the stranger's delete left my connection"
    );

    let removed = me
        .write(
            Method::DELETE,
            "/admin/v1/me/provider-connections/github-copilot",
        )
        .send(&rig.app)
        .await;
    assert_eq!(removed.status(), StatusCode::NO_CONTENT);
    let again = me
        .write(
            Method::DELETE,
            "/admin/v1/me/provider-connections/github-copilot",
        )
        .send(&rig.app)
        .await;
    assert_eq!(again.status(), StatusCode::NO_CONTENT, "idempotent");

    for forbidden in [TOKEN, "device-code-secret"] {
        assert!(!seen.contains(forbidden), "a reply carried `{forbidden}`");
    }
    // A master key is not a console session: it manages nobody's connections.
    let by_key = rig
        .key(Method::GET, "/admin/v1/me/provider-connections")
        .send(&rig.app)
        .await;
    assert_eq!(by_key.status(), StatusCode::FORBIDDEN);
}

mod cache_routes;
