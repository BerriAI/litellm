//! Deployment health administration (plan P10 Task 21; design §8.26.6, §8.11.4, §8.14.1) over
//! PostgreSQL and Redis. The upstream call of a manual check is the recording fake of the rig:
//! the real call and its billing to the system team belong to the active probe, whose billing
//! is covered with the probe itself and whose live case is recorded as acceptance debt.

use std::net::IpAddr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::SignedDuration;
use litellm_app::UlidGen;
use litellm_app::admin::failure::AdminFailure;
use litellm_app::admin::health::{
    HealthAdmin, HealthParts, HistoryRequest, PodLookup, PodsOutcome, bounded_message,
};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId, UserId};
use litellm_domain::router::policy::K8sEndpoint;
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_infra_postgres::billing::{BillingConfig, PgBillingRepo};
use litellm_infra_postgres::health_checks::PgHealthChecks;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_redis::{KeySpace, RedisHealthStore, RedisManualCheckGate};
use litellm_ports::health::HealthStore;
use litellm_ports::health_log::{
    CheckSource, DeploymentProbe, HealthCheckEntry, HealthCheckLog, MAX_ERROR_MESSAGE_BYTES,
    ManualCheckError,
};
use litellm_ports::tenancy::Actor;
use litellm_test_suite::redis::TestRedis;
use litellm_util::redaction::{DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH, SecretRedactor};
use ulid::Ulid;

use crate::app::keys::{Fx, TestClock, fixture};
use crate::infra_redis::limiter::connect;
use crate::support::bounded;

/// A manual check that answers `healthy` and writes its row like the real one.
struct FakeProbe {
    log: PgHealthChecks,
    clock: TestClock,
    requested_by: Mutex<Vec<String>>,
}

impl DeploymentProbe for FakeProbe {
    fn check(
        &self,
        deployment: DeploymentId,
        requested_by: String,
    ) -> BoxFuture<'_, Result<HealthCheckEntry, ManualCheckError>> {
        Box::pin(async move {
            self.requested_by.lock().unwrap().push(requested_by.clone());
            let entry = HealthCheckEntry {
                deployment_id: deployment,
                model_group_id: None,
                checked_at: litellm_ports::clock::Clock::now(&self.clock),
                source: CheckSource::Manual,
                status: "healthy".to_owned(),
                latency_ms: Some(12),
                error_class: None,
                error_message: None,
                checked_by: Some(requested_by),
                instance_id: None,
            };
            self.log
                .record(entry.clone())
                .await
                .map_err(|e| ManualCheckError::Failed(e.to_string()))?;
            Ok(entry)
        })
    }
}

#[derive(Default)]
struct FakePods {
    lookups: AtomicU32,
}

/// The rig keeps its own handle on the pods; the service holds this wrapper.
struct SharedPods(Arc<FakePods>);

impl PodLookup for SharedPods {
    fn fresh_pods(
        &self,
        _deployment: DeploymentId,
        _endpoint: &K8sEndpoint,
    ) -> BoxFuture<'_, Result<Vec<IpAddr>, String>> {
        self.0.lookups.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Ok(vec!["10.0.0.7".parse().unwrap()]) })
    }
}

type Service = HealthAdmin<
    PgHealthChecks,
    SharedProbe,
    PgBillingRepo,
    PgIdempotencyRepo,
    SharedPods,
    RedisManualCheckGate,
>;

/// The rig keeps its own handle on the probe; the service holds this wrapper.
struct SharedProbe(Arc<FakeProbe>);

impl DeploymentProbe for SharedProbe {
    fn check(
        &self,
        deployment: DeploymentId,
        requested_by: String,
    ) -> BoxFuture<'_, Result<HealthCheckEntry, ManualCheckError>> {
        self.0.check(deployment, requested_by)
    }
}

struct Rig {
    fx: Fx,
    _redis: TestRedis,
    service: Service,
    probe: Arc<FakeProbe>,
    pods: Arc<FakePods>,
    log: PgHealthChecks,
}

async fn rig(case: &str) -> Rig {
    let fx = fixture(case).await;
    let redis = TestRedis::new(case).unwrap();
    let client = connect(&redis).await;
    let log = PgHealthChecks::new(&fx.h.pools);
    let probe = Arc::new(FakeProbe {
        log: log.clone(),
        clock: fx.clock.clone(),
        requested_by: Mutex::default(),
    });
    let pods = Arc::new(FakePods::default());
    let service = HealthAdmin::new(HealthParts {
        reads: log.clone(),
        probe: SharedProbe(Arc::clone(&probe)),
        store: Arc::new(RedisHealthStore::new(
            client.clone(),
            KeySpace::new(redis.prefix()),
        )) as Arc<dyn HealthStore>,
        billing: PgBillingRepo::new(
            &fx.h.pools,
            BillingConfig {
                lease_ttl: Duration::from_secs(600),
                accrual_lookback_days: 7,
            },
            Arc::new(UlidGen),
        ),
        idempotency: PgIdempotencyRepo::new(&fx.h.pools),
        pods: SharedPods(Arc::clone(&pods)),
        limiter: RedisManualCheckGate::new(client.clone(), KeySpace::new(redis.prefix())),
        redactor: SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).unwrap(),
        audit: Arc::new(PgAuditSink::new(&fx.h.pools)),
    });
    Rig {
        fx,
        _redis: redis,
        service,
        probe,
        pods,
        log,
    }
}

const URL_ENDPOINT: &str = r#"{"kind":"url","base_url":"https://api.example.test/v1"}"#;
const K8S_ENDPOINT: &str = r#"{"kind":"k8s_service","scheme":"http","service_host":"svc.ns.svc.cluster.local","port":8080,"allowed_cidrs":["10.0.0.0/8"]}"#;

/// A live deployment of `owner` (`None`: gateway-wide) with its model group.
async fn deployment(rig: &Rig, owner: Option<OrgId>, endpoint: &str) -> DeploymentId {
    let group = ModelGroupId::new(Ulid::new());
    let id = DeploymentId::new(Ulid::new());
    let owner = owner.map(|o| to_uuid(o.ulid()));
    sqlx::query!(
        "INSERT INTO model_groups (id, owner_org, name) VALUES ($1, $2, $3)",
        to_uuid(group.ulid()),
        owner,
        format!("group-{id}")
    )
    .execute(&rig.fx.h.pool)
    .await
    .unwrap();
    let endpoint: serde_json::Value = serde_json::from_str(endpoint).unwrap();
    sqlx::query!(
        "INSERT INTO deployments (id, model_group_id, owner_org, provider, endpoint, upstream_model)
         VALUES ($1, $2, $3, 'openai', $4, 'gpt-test')",
        to_uuid(id.ulid()),
        to_uuid(group.ulid()),
        owner,
        endpoint
    )
    .execute(&rig.fx.h.pool)
    .await
    .unwrap();
    id
}

fn platform(user: UserId, role: Role) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant {
                role,
                scope: RoleScope::Platform,
            }],
        },
        audit_id: user.to_string(),
    }
}

fn history(deployment: DeploymentId) -> HistoryRequest {
    HistoryRequest {
        deployment,
        source: None,
        from: None,
        to: None,
        after: None,
        limit: 50,
    }
}

#[test]
fn error_message_is_redacted_and_bounded() {
    let redactor = SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).unwrap();
    let key = "sk-abcdefghijklmnopqrstuvwxyz0123456789ABCD";
    let text = bounded_message(
        &redactor,
        &format!("upstream said: bad key {key} {}", "x".repeat(2_000)),
    );
    assert!(!text.contains(key));
    assert!(text.len() <= MAX_ERROR_MESSAGE_BYTES);
    let multibyte = bounded_message(&redactor, &"é".repeat(2_000));
    assert!(multibyte.len() <= MAX_ERROR_MESSAGE_BYTES);
}

#[tokio::test]
async fn manual_check_delegates_to_the_probe_with_the_requester() {
    bounded(async {
        let rig = rig("health_manual_delegates").await;
        let id = deployment(&rig, None, URL_ENDPOINT).await;
        let entry = rig.service.manual_check(&rig.fx.h.root, id).await.unwrap();
        assert_eq!(entry.status, "healthy");
        assert_eq!(
            rig.probe.requested_by.lock().unwrap().as_slice(),
            std::slice::from_ref(&rig.fx.h.root.audit_id)
        );
        let rows = rig
            .service
            .history(&rig.fx.h.root, history(id))
            .await
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].entry.source, CheckSource::Manual);
    })
    .await;
}

#[tokio::test]
async fn manual_check_is_limited_to_once_per_minute_per_deployment() {
    bounded(async {
        let rig = rig("health_manual_limit").await;
        let id = deployment(&rig, None, URL_ENDPOINT).await;
        let other = deployment(&rig, None, URL_ENDPOINT).await;
        rig.service.manual_check(&rig.fx.h.root, id).await.unwrap();
        assert!(matches!(
            rig.service.manual_check(&rig.fx.h.root, id).await,
            Err(AdminFailure::RateLimited { retry_after }) if (1..=60).contains(&retry_after)
        ));
        rig.service
            .manual_check(&rig.fx.h.root, other)
            .await
            .expect("the limit is per deployment");
    })
    .await;
}

#[tokio::test]
async fn the_manual_check_window_holds_across_instances_sharing_redis() {
    bounded(async {
        let first = rig("health_manual_two_instances").await;
        let id = deployment(&first, None, URL_ENDPOINT).await;
        let client = connect(&first._redis).await;
        let second = HealthAdmin::new(HealthParts {
            reads: first.log.clone(),
            probe: SharedProbe(Arc::clone(&first.probe)),
            store: Arc::new(RedisHealthStore::new(
                client.clone(),
                KeySpace::new(first._redis.prefix()),
            )) as Arc<dyn HealthStore>,
            billing: PgBillingRepo::new(
                &first.fx.h.pools,
                BillingConfig {
                    lease_ttl: Duration::from_secs(600),
                    accrual_lookback_days: 7,
                },
                Arc::new(UlidGen),
            ),
            idempotency: PgIdempotencyRepo::new(&first.fx.h.pools),
            pods: SharedPods(Arc::clone(&first.pods)),
            limiter: RedisManualCheckGate::new(client, KeySpace::new(first._redis.prefix())),
            redactor: SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).unwrap(),
            audit: Arc::new(PgAuditSink::new(&first.fx.h.pools)),
        });
        let root = &first.fx.h.root;
        let (a, b) = tokio::join!(
            first.service.manual_check(root, id),
            second.manual_check(root, id)
        );
        assert!(
            a.is_ok() ^ b.is_ok(),
            "exactly one instance starts the check: {a:?} {b:?}"
        );
        let refused = a.err().or(b.err()).unwrap();
        assert!(matches!(refused, AdminFailure::RateLimited { retry_after } if (1..=60).contains(&retry_after)));
        assert_eq!(first.probe.requested_by.lock().unwrap().len(), 1);
    })
    .await;
}

#[tokio::test]
async fn latest_merges_the_db_row_and_the_redis_breaker_state() {
    bounded(async {
        let rig = rig("health_latest").await;
        let id = deployment(&rig, None, URL_ENDPOINT).await;
        for status in ["unhealthy", "healthy"] {
            rig.log
                .record(HealthCheckEntry {
                    deployment_id: id,
                    model_group_id: None,
                    checked_at: litellm_ports::clock::Clock::now(&rig.fx.clock),
                    source: CheckSource::Probe,
                    status: status.to_owned(),
                    latency_ms: None,
                    error_class: None,
                    error_message: None,
                    checked_by: None,
                    instance_id: None,
                })
                .await
                .unwrap();
            rig.fx.clock.advance(SignedDuration::from_secs(1));
        }
        let rows = rig.service.latest(&rig.fx.h.root).await.unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].check.entry.status, "healthy", "the newest row");
        assert_eq!(
            rows[0].breaker.map(|state| state.name()),
            Some("healthy"),
            "the breaker state of Redis rides along"
        );
    })
    .await;
}

#[tokio::test]
async fn org_admin_sees_only_own_org_deployments() {
    bounded(async {
        let rig = rig("health_org_scope").await;
        let own = deployment(&rig, Some(rig.fx.org), URL_ENDPOINT).await;
        let global = deployment(&rig, None, URL_ENDPOINT).await;
        let other_org = rig.fx.h.org("other").await;
        let foreign = deployment(&rig, Some(other_org), URL_ENDPOINT).await;
        let lead = rig.fx.h.user("oa@example.test", None).await;
        let org_admin = rig
            .fx
            .h
            .member(lead, rig.fx.org, None, Role::OrgAdmin)
            .await;
        rig.service.history(&org_admin, history(own)).await.unwrap();
        for denied in [global, foreign] {
            assert_eq!(
                rig.service
                    .history(&org_admin, history(denied))
                    .await
                    .unwrap_err(),
                AdminFailure::Forbidden
            );
            assert_eq!(
                rig.service
                    .manual_check(&org_admin, denied)
                    .await
                    .unwrap_err(),
                AdminFailure::Forbidden
            );
        }
        for id in [own, global, foreign] {
            rig.log
                .record(HealthCheckEntry {
                    deployment_id: id,
                    model_group_id: None,
                    checked_at: litellm_ports::clock::Clock::now(&rig.fx.clock),
                    source: CheckSource::Probe,
                    status: "healthy".to_owned(),
                    latency_ms: None,
                    error_class: None,
                    error_message: None,
                    checked_by: None,
                    instance_id: None,
                })
                .await
                .unwrap();
        }
        let listed = rig.service.latest(&org_admin).await.unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].check.entry.deployment_id, own);
    })
    .await;
}

#[tokio::test]
async fn member_gets_403() {
    bounded(async {
        let rig = rig("health_member").await;
        let id = deployment(&rig, Some(rig.fx.org), URL_ENDPOINT).await;
        let member = &rig.fx.member;
        assert_eq!(
            rig.service.history(member, history(id)).await.unwrap_err(),
            AdminFailure::Forbidden
        );
        assert_eq!(
            rig.service.manual_check(member, id).await.unwrap_err(),
            AdminFailure::Forbidden
        );
        assert_eq!(
            rig.service.latest(member).await.unwrap_err(),
            AdminFailure::Forbidden
        );
        assert_eq!(
            rig.service.k8s_pods(member, id).await.unwrap_err(),
            AdminFailure::Forbidden
        );
    })
    .await;
}

async fn health_check_audit_rows(rig: &Rig, id: DeploymentId) -> Vec<(String, String, String)> {
    sqlx::query!(
        r#"SELECT actor_id, target_kind, details->>'status' AS "status!"
             FROM audit_log WHERE action = 'deployment.health_check' AND target_id = $1"#,
        id.to_string()
    )
    .fetch_all(&rig.fx.h.pool)
    .await
    .unwrap()
    .into_iter()
    .map(|row| (row.actor_id, row.target_kind, row.status))
    .collect()
}

#[tokio::test]
async fn a_manual_check_that_ran_writes_one_audit_row_and_a_refused_one_writes_none() {
    bounded(async {
        let rig = rig("health_manual_audit").await;
        let id = deployment(&rig, Some(rig.fx.org), URL_ENDPOINT).await;
        assert_eq!(
            rig.service
                .manual_check(&rig.fx.member, id)
                .await
                .unwrap_err(),
            AdminFailure::Forbidden
        );
        assert!(health_check_audit_rows(&rig, id).await.is_empty());

        let root = &rig.fx.h.root;
        rig.service.manual_check(root, id).await.unwrap();
        assert_eq!(
            health_check_audit_rows(&rig, id).await,
            [(
                root.audit_id.clone(),
                "deployment".to_owned(),
                "healthy".to_owned()
            )]
        );
        assert!(matches!(
            rig.service.manual_check(root, id).await,
            Err(AdminFailure::RateLimited { .. })
        ));
        assert_eq!(
            health_check_audit_rows(&rig, id).await.len(),
            1,
            "a rate-limited check writes no row"
        );
    })
    .await;
}

async fn pause(rig: &Rig, id: DeploymentId) {
    sqlx::query!(
        "INSERT INTO deployment_contract_pauses (deployment_id, operation_id, meters)
         VALUES ($1, $2, '{}')",
        to_uuid(id.ulid()),
        to_uuid(Ulid::new())
    )
    .execute(&rig.fx.h.pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn clear_contract_pause_lifts_the_pause_audits_and_requires_idempotency_key() {
    bounded(async {
        let rig = rig("health_pause_clear").await;
        let id = deployment(&rig, None, URL_ENDPOINT).await;
        pause(&rig, id).await;
        let root = &rig.fx.h.root;
        assert!(rig.service.contract_pause(root, id).await.unwrap().paused);
        assert_eq!(
            rig.service
                .clear_contract_pause(root, id, None)
                .await
                .unwrap_err(),
            AdminFailure::IdempotencyKeyRequired
        );
        rig.service
            .clear_contract_pause(root, id, Some("clear-1"))
            .await
            .unwrap();
        assert!(!rig.service.contract_pause(root, id).await.unwrap().paused);
        rig.service
            .clear_contract_pause(root, id, Some("clear-1"))
            .await
            .expect("a retry replays");
        let audited = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'contract_pause.clear'"#
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(audited, 1, "the ledger audits the clearing once");
    })
    .await;
}

#[tokio::test]
async fn clear_contract_pause_is_denied_for_org_admin_and_noop_without_a_pause() {
    bounded(async {
        let rig = rig("health_pause_denied").await;
        let id = deployment(&rig, Some(rig.fx.org), URL_ENDPOINT).await;
        let lead = rig.fx.h.user("oa2@example.test", None).await;
        let org_admin = rig
            .fx
            .h
            .member(lead, rig.fx.org, None, Role::OrgAdmin)
            .await;
        assert_eq!(
            rig.service
                .clear_contract_pause(&org_admin, id, Some("k"))
                .await
                .unwrap_err(),
            AdminFailure::Forbidden
        );
        rig.service
            .clear_contract_pause(&rig.fx.h.root, id, Some("noop-1"))
            .await
            .expect("no pause is a no-op");
    })
    .await;
}

#[tokio::test]
async fn k8s_pods_is_platform_only() {
    bounded(async {
        let rig = rig("health_k8s_platform").await;
        let id = deployment(&rig, None, K8S_ENDPOINT).await;
        let viewer_user = rig
            .fx
            .h
            .user("pv@example.test", Some(Role::PlatformViewer))
            .await;
        let viewer = platform(viewer_user, Role::PlatformViewer);
        assert!(matches!(
            rig.service.k8s_pods(&viewer, id).await.unwrap(),
            PodsOutcome::Pods(view) if view.pod_ips.len() == 1
        ));
        assert_eq!(
            rig.service.k8s_pods(&rig.fx.admin, id).await.unwrap_err(),
            AdminFailure::Forbidden
        );
    })
    .await;
}

#[tokio::test]
async fn not_k8s_service_is_400_and_each_call_looks_up_afresh() {
    bounded(async {
        let rig = rig("health_k8s_fresh").await;
        let url = deployment(&rig, None, URL_ENDPOINT).await;
        let service = deployment(&rig, None, K8S_ENDPOINT).await;
        let root = &rig.fx.h.root;
        assert_eq!(
            rig.service.k8s_pods(root, url).await.unwrap(),
            PodsOutcome::NotK8sService
        );
        rig.service.k8s_pods(root, service).await.unwrap();
        rig.service.k8s_pods(root, service).await.unwrap();
        assert_eq!(rig.pods.lookups.load(Ordering::SeqCst), 2);
    })
    .await;
}
