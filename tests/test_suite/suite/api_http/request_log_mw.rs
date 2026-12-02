//! The request log at the HTTP edge (plan P10 Task 29; design §8.26.3): one record per request,
//! made after the response, never able to fail or delay it.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::{Body, to_bytes};
use axum::http::StatusCode;
use litellm_app::request_log::{PolicyCache, RequestLogHook, RequestLogQueue};
use litellm_domain::request_log::{
    AuthFailureDetailLimiter, Outcome, RequestLogRecord, RollupAccumulator,
};
use litellm_ports::clock::{Clock, RandomDraw};
use litellm_ports::request_log::{BodyPayload, DropReason, RequestLogMetrics, RequestLogSink};
use litellm_util::redaction::SecretRedactor;
use serde_json::json;
use tower::ServiceExt;

use super::inference::{Site, post_json, request, with_headers};
use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::chat;
use crate::support::bounded;

#[derive(Default)]
pub(super) struct Recorder(pub(super) Mutex<Vec<RequestLogRecord>>);

impl RequestLogSink for Recorder {
    fn try_record(&self, record: RequestLogRecord, _: Option<BodyPayload>) {
        self.0.lock().unwrap().push(record);
    }
}

struct Now;
impl Clock for Now {
    fn now(&self) -> jiff::Timestamp {
        jiff::Timestamp::now()
    }
}

struct Draw;
impl RandomDraw for Draw {
    fn draw(&self) -> u64 {
        0
    }
}

pub(super) fn hook(sink: Arc<dyn RequestLogSink>, per_ip_per_min: u32) -> Arc<RequestLogHook> {
    RequestLogHook::new(
        sink,
        Arc::new(PolicyCache::new()),
        SecretRedactor::new(16).unwrap(),
        AuthFailureDetailLimiter::new(50, per_ip_per_min),
        Arc::new(Draw),
        Arc::new(Now),
        uuid::Uuid::nil(),
    )
}

pub(super) async fn records(sink: &Recorder, n: usize) -> Vec<RequestLogRecord> {
    for _ in 0..100 {
        {
            let seen = sink.0.lock().unwrap();
            if seen.len() >= n {
                return seen.clone();
            }
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("fewer than {n} records arrived");
}

const CHAT: &str = "/v1/chat/completions";

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_served_call_and_a_bad_key_each_produce_exactly_one_record() {
    bounded(async {
        let mut site = Site::open("rl_mw_classes", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let sink = Arc::new(Recorder::default());
        let app = site.app_with_request_log(hook(sink.clone(), 20));
        let bad = app
            .clone()
            .oneshot(post_json(
                CHAT,
                Some("sk-badbadbadbad-and-the-rest"),
                &chat("alpha"),
            ))
            .await
            .unwrap();
        assert_eq!(bad.status(), StatusCode::UNAUTHORIZED);
        to_bytes(bad.into_body(), usize::MAX).await.unwrap();
        let served = app
            .clone()
            .oneshot(post_json(CHAT, Some(site.key()), &chat("alpha")))
            .await
            .unwrap();
        assert_eq!(served.status(), StatusCode::OK);
        let request_id = served.headers()["x-request-id"]
            .to_str()
            .unwrap()
            .to_owned();
        to_bytes(served.into_body(), usize::MAX).await.unwrap();
        let seen = records(&sink, 2).await;
        assert_eq!(seen.len(), 2, "exactly one record per request");
        let failed = seen
            .iter()
            .find(|r| r.outcome == Outcome::RejectedAuth)
            .unwrap();
        assert_eq!(failed.http_status, 401);
        assert_eq!(failed.key_prefix.as_deref(), Some("badbadba"));
        assert!(failed.org_id.is_none() && failed.team_id.is_none() && failed.key_id.is_none());
        let ok = seen.iter().find(|r| r.outcome == Outcome::Success).unwrap();
        assert_eq!(ok.request_id.to_string(), request_id);
        assert!(ok.org_id.is_some() && ok.team_id.is_some() && ok.key_id.is_some());
        assert!(
            ok.served_group_id.is_some() && ok.deployment_id.is_some(),
            "the settlement named the route"
        );
        assert!(ok.attempts >= 1);
        assert!(
            ok.cost_display.is_some(),
            "the cost is set once the call settled"
        );
        assert_eq!(failed.route_family.as_str(), "chat");
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn enqueue_happens_after_the_last_response_byte() {
    bounded(async {
        let mut site = Site::open("rl_mw_after_bytes", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let sink = Arc::new(Recorder::default());
        let app = site.app_with_request_log(hook(sink.clone(), 20));
        let resp = app
            .oneshot(request("POST", CHAT, None, Body::from("{}")))
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            sink.0.lock().unwrap().is_empty(),
            "nothing is recorded while the body is unread"
        );
        to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        assert_eq!(records(&sink, 1).await.len(), 1);
        site.close().await;
    })
    .await;
}

#[derive(Default)]
struct Counting(std::sync::atomic::AtomicU64);

impl RequestLogMetrics for Counting {
    fn dropped(&self, _: DropReason, n: u64) {
        self.0.fetch_add(n, std::sync::atomic::Ordering::SeqCst);
    }
    fn written(&self, _: u64) {}
    fn queue_depth(&self, _: usize) {}
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_full_queue_never_fails_or_delays_the_request() {
    bounded(async {
        let mut site = Site::open("rl_mw_full_queue", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let metrics = Arc::new(Counting::default());
        let (sink, _rx) =
            RequestLogQueue::channel(1, metrics.clone(), Arc::new(RollupAccumulator::new()));
        let app = site.app_with_request_log(hook(Arc::new(sink), 20));
        for _ in 0..4 {
            let resp = app
                .clone()
                .oneshot(post_json(CHAT, Some(site.key()), &chat("alpha")))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            metrics.0.load(std::sync::atomic::Ordering::SeqCst) >= 3,
            "the overflow was counted"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn flood_of_bad_keys_increments_rollups_and_caps_detail_rows() {
    bounded(async {
        let site = Site::open("rl_mw_flood", Setup::default(), 100).await;
        let sink = Arc::new(Recorder::default());
        let app = site.app_with_request_log(hook(sink.clone(), 3));
        for i in 0..8 {
            let key = format!("sk-flood{i:03}-xxxxxxxxxxxxxxxx");
            let resp = app
                .clone()
                .oneshot(post_json(CHAT, Some(&key), &json!({})))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
            to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        }
        let seen = records(&sink, 8).await;
        assert_eq!(seen.len(), 8);
        assert_eq!(
            seen.iter().filter(|r| r.sample_weight > 0).count(),
            3,
            "detail rows are capped per client IP"
        );
        let counted = RollupAccumulator::new();
        seen.iter().for_each(|r| counted.add(r));
        let total: i64 = counted
            .drain()
            .requests
            .iter()
            .map(|(_, c)| c.requests)
            .sum();
        assert_eq!(total, 8, "the rollup counts every request");
        site.close().await;
    })
    .await;
}

fn streamed(model: &str) -> serde_json::Value {
    let mut body = chat(model);
    body["stream"] = json!(true);
    body
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_completed_stream_records_route_usage_and_cost_from_its_settlement() {
    bounded(async {
        let mut site = Site::open("rl_mw_stream_done", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let sink = Arc::new(Recorder::default());
        let app = site.app_with_request_log(hook(sink.clone(), 20));
        let resp = app
            .oneshot(post_json(CHAT, Some(site.key()), &streamed("alpha")))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let seen = records(&sink, 1).await;
        assert_eq!(seen.len(), 1);
        let record = &seen[0];
        assert_eq!(record.outcome, Outcome::Success);
        assert!(record.stream, "the record says it was a stream");
        assert!(
            record.served_group_id.is_some() && record.deployment_id.is_some(),
            "the settlement on the stream's own task reached the record"
        );
        assert!(record.usage_summary.is_some() && record.cost_display.is_some());
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_stream_the_client_cuts_is_recorded_as_cancelled_after_it_settled() {
    bounded(async {
        let mut site = Site::open("rl_mw_stream_cut", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        site.rig.stall_next_stream();
        let sink = Arc::new(Recorder::default());
        let app = site.app_with_request_log(hook(sink.clone(), 20));
        let resp = app
            .oneshot(post_json(CHAT, Some(site.key()), &streamed("alpha")))
            .await
            .unwrap();
        let mut frames = resp.into_body().into_data_stream();
        let first = tokio::time::timeout(
            Duration::from_secs(10),
            futures_util::StreamExt::next(&mut frames),
        )
        .await
        .unwrap();
        assert!(first.is_some());
        drop(frames);
        let seen = records(&sink, 1).await;
        let record = &seen[0];
        assert_eq!(record.outcome, Outcome::ClientCancelled);
        assert!(record.stream);
        assert!(
            record.served_group_id.is_some() && record.deployment_id.is_some(),
            "a cut stream still names what served it: the record waited for the settlement"
        );
        assert!(record.usage_summary.is_some());
        site.close().await;
    })
    .await;
}

#[derive(Default)]
struct Bodies(
    Mutex<Vec<(RequestLogRecord, Option<BodyPayload>)>>,
    std::sync::atomic::AtomicU64,
);

impl RequestLogSink for Bodies {
    fn try_record(&self, record: RequestLogRecord, body: Option<BodyPayload>) {
        self.0.lock().unwrap().push((record, body));
    }

    fn stream_body_over_bound(&self) {
        self.1.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

fn hook_with_policy(
    sink: Arc<dyn RequestLogSink>,
    policy: litellm_domain::request_log::RetentionPolicy,
) -> Arc<RequestLogHook> {
    let policies = PolicyCache::new();
    policies.apply(litellm_ports::request_log::PolicyRows {
        platform: Some(policy),
        orgs: Vec::new(),
        teams: Vec::new(),
    });
    RequestLogHook::new(
        sink,
        Arc::new(policies),
        SecretRedactor::new(16).unwrap(),
        AuthFailureDetailLimiter::new(50, 20),
        Arc::new(Draw),
        Arc::new(Now),
        uuid::Uuid::nil(),
    )
}

async fn one_call_with(
    site: &Site,
    hook: Arc<RequestLogHook>,
    sink: &Bodies,
) -> (RequestLogRecord, Option<BodyPayload>) {
    let resp = site
        .app_with_request_log(hook)
        .oneshot(post_json(CHAT, Some(site.key()), &chat("alpha")))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    for _ in 0..100 {
        if let Some(found) = sink.0.lock().unwrap().pop() {
            return found;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("no record arrived");
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn bodies_are_stored_only_under_a_policy_that_keeps_them_and_a_masked_only_policy_without_a_masked_version_keeps_none()
 {
    use litellm_domain::admin::settings::BodyMode;
    use litellm_domain::request_log::RetentionPolicy;
    bounded(async {
        let mut site = Site::open("rl_mw_bodies", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let sink = Arc::new(Bodies::default());
        let off = one_call_with(
            &site,
            hook_with_policy(sink.clone(), RetentionPolicy::default()),
            &sink,
        )
        .await;
        assert!(
            off.1.is_none() && !off.0.body_stored,
            "the default policy keeps no body"
        );

        let all = RetentionPolicy {
            body_mode: BodyMode::All,
            ..RetentionPolicy::default()
        };
        let (record, payload) =
            one_call_with(&site, hook_with_policy(sink.clone(), all.clone()), &sink).await;
        let payload = payload.expect("the body policy keeps the bodies");
        assert!(record.body_stored);
        assert!(String::from_utf8_lossy(&payload.request).contains("alpha"));
        assert!(!payload.response.is_empty());

        let masked_only = RetentionPolicy {
            redaction: litellm_domain::admin::settings::RedactionSettings {
                use_guardrail_mask: true,
                ..all.redaction.clone()
            },
            ..all
        };
        let (record, payload) =
            one_call_with(&site, hook_with_policy(sink.clone(), masked_only), &sink).await;
        assert!(
            payload.is_none() && !record.body_stored,
            "no masked version was handed over: nothing is kept"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_request_that_asks_for_redaction_keeps_no_body_in_the_log_under_a_policy_that_keeps_bodies()
 {
    use litellm_domain::admin::settings::BodyMode;
    use litellm_domain::request_log::RetentionPolicy;
    bounded(async {
        let mut site = Site::open("rl_mw_redact_request", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let sink = Arc::new(Bodies::default());
        let all = RetentionPolicy {
            body_mode: BodyMode::All,
            ..RetentionPolicy::default()
        };
        let mut redacted = chat("alpha");
        redacted["litellm"] = serde_json::json!({"logging": {"redact": true}});
        let resp = site
            .app_with_request_log(hook_with_policy(sink.clone(), all.clone()))
            .oneshot(post_json(CHAT, Some(site.key()), &redacted))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let mut found = None;
        for _ in 0..100 {
            if let Some(item) = sink.0.lock().unwrap().pop() {
                found = Some(item);
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let (record, payload) = found.expect("the record arrived");
        assert!(
            payload.is_none() && !record.body_stored,
            "a request that asks for redaction keeps no body"
        );
        let (record, payload) =
            one_call_with(&site, hook_with_policy(sink.clone(), all), &sink).await;
        assert!(
            payload.is_some() && record.body_stored,
            "the same policy keeps the body of a request that does not ask"
        );
        site.close().await;
    })
    .await;
}

struct NoAlerts;

impl litellm_ports::alerting::OpsAlertWriter for NoAlerts {
    fn emit<'a>(
        &'a self,
        _: &'a litellm_ports::alerting::OpsAlert,
    ) -> futures_util::future::BoxFuture<'a, Result<(), litellm_ports::alerting::AlertWriteError>>
    {
        Box::pin(std::future::ready(Ok(())))
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_real_team_sealer_seals_a_served_calls_bodies_and_opens_them_again() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use litellm_app::secrets::TeamSealer;
    use litellm_domain::admin::settings::BodyMode;
    use litellm_domain::request_log::RetentionPolicy;
    use litellm_infra_postgres::ids::from_uuid;
    use litellm_infra_postgres::request_log::{RequestLogWriter, WriterConfig};
    use litellm_infra_postgres::team_deks::PgTeamDekRepo;
    use litellm_infra_secrets::KeyRing;
    use litellm_ports::blob::ChunkSealer;
    use litellm_ports::secrets::KekId;
    use litellm_util::secret::SecretValue;
    use rand::RngCore;
    bounded(async {
        let mut site = Site::open("rl_mw_real_sealer", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let mut material = [0u8; 32];
        rand::rngs::OsRng.fill_bytes(&mut material);
        let ring = KeyRing::from_material(
            KekId("responses-kek".to_owned()),
            SecretValue::new(STANDARD.encode(material)),
        )
        .unwrap();
        let sealer = Arc::new(TeamSealer::new(
            ring,
            PgTeamDekRepo::new(site.rig.pools()),
            site.rig.services().snapshot.clone(),
            Duration::from_secs(60),
            16,
        ));
        let rollups = Arc::new(RollupAccumulator::new());
        let (sink, rx) =
            RequestLogQueue::channel(100, Arc::new(Counting::default()), rollups.clone());
        let writer = RequestLogWriter::new(
            site.rig.pools().logging().clone(),
            sealer.clone(),
            Arc::new(Counting::default()),
            rollups,
            Arc::new(NoAlerts),
        );
        let stop = tokio_util::sync::CancellationToken::new();
        let cfg = WriterConfig {
            batch_interval: Duration::from_millis(50),
            batch_rows: 1,
            rollup_interval: Duration::from_secs(3_600),
            statement_timeout: Duration::from_secs(5),
            retries: 1,
            backoff_base: Duration::from_millis(20),
            alert_after: Duration::from_secs(60),
            shutdown_grace: Duration::from_secs(5),
        };
        let task = tokio::spawn(writer.run(rx, cfg, stop.clone()));
        let policy = RetentionPolicy {
            body_mode: BodyMode::All,
            ..RetentionPolicy::default()
        };
        let resp = site
            .app_with_request_log(hook_with_policy(Arc::new(sink), policy))
            .oneshot(post_json(CHAT, Some(site.key()), &chat("alpha")))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let pool = site.rig.pools().admin().clone();
        let mut stored = None;
        for _ in 0..100 {
            stored = sqlx::query!(
                r#"SELECT b.request_id, b.team_id, b.request_body, b.response_body
                     FROM request_log_bodies b"#
            )
            .fetch_optional(&pool)
            .await
            .unwrap();
            if stored.is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let stored = stored.expect("the writer stored the sealed body");
        let team = litellm_domain::ids::TeamId::new(from_uuid(stored.team_id));
        let sealed = stored.request_body.expect("a request body");
        assert!(
            !String::from_utf8_lossy(&sealed).contains("alpha"),
            "what the table holds is not the plaintext"
        );
        let aad = format!("request_log:{}:request", stored.request_id);
        let plain = ChunkSealer::open(&*sealer, team, aad.as_bytes(), &sealed)
            .await
            .unwrap();
        assert!(String::from_utf8_lossy(&plain).contains("alpha"));
        let wrong = format!("request_log:{}:response", stored.request_id);
        assert!(
            ChunkSealer::open(&*sealer, team, wrong.as_bytes(), &sealed)
                .await
                .is_err(),
            "a body is bound to its request id and part"
        );
        stop.cancel();
        task.await.unwrap();
        site.close().await;
    })
    .await;
}

async fn the_only_record(
    sink: &Recorder,
    status: StatusCode,
    resp: axum::response::Response,
) -> RequestLogRecord {
    assert_eq!(resp.status(), status);
    to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let seen = records(sink, 1).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(
        sink.0.lock().unwrap().len(),
        1,
        "exactly one record for the request"
    );
    seen[0].clone()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_forbidden_a_budget_refusal_and_an_unavailable_limiter_each_leave_one_record_with_their_outcome()
 {
    use crate::app::admission::e2e::{RedisChoice, policy, rates};
    use crate::infra_postgres::billing::monthly;
    use litellm_domain::limits::LimitPolicy;
    use litellm_domain::resource::ResourceRef;
    bounded(async {
        // 403: a harness session key is confined to the harness routes, so inference refuses it
        // after it authenticated.
        let mut site = Site::open("rl_mw_class_403", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let harness = site.rig.session_key("harness", false).await;
        let sink = Arc::new(Recorder::default());
        let app = site.app_with_request_log(hook(sink.clone(), 20));
        let resp = app
            .oneshot(post_json(CHAT, Some(harness.expose()), &chat("alpha")))
            .await
            .unwrap();
        let record = the_only_record(&sink, StatusCode::FORBIDDEN, resp).await;
        assert_eq!(record.outcome, Outcome::RejectedForbidden);
        // The route is refused by the authentication step itself, which hands the log no principal:
        // the row carries the outcome and the status.
        site.close().await;

        // 402: the bound of the call is above what the model budget has left.
        let mut site = Site::open("rl_mw_class_402", Setup::default(), 100).await;
        let group = site.stub_group("alpha").await;
        site.rig
            .stack
            .set_team(
                &LimitPolicy {
                    resource_budgets: [(ResourceRef::ModelGroup(group), monthly("0.005"))].into(),
                    ..LimitPolicy::default()
                },
                None,
            )
            .await;
        let sink = Arc::new(Recorder::default());
        let app = site.app_with_request_log(hook(sink.clone(), 20));
        let resp = app
            .oneshot(post_json(CHAT, Some(site.key()), &chat("alpha")))
            .await
            .unwrap();
        let record = the_only_record(&sink, StatusCode::PAYMENT_REQUIRED, resp).await;
        assert_eq!(record.outcome, Outcome::RejectedBudget);
        assert_eq!(record.error_code.as_deref(), Some("budget_exceeded"));
        site.close().await;

        // 503: the rate limiter's store is down and the default is to refuse.
        let setup = Setup {
            redis: RedisChoice::Unreachable,
            team_policy: Some(policy(None, Some(rates(Some(10), None, None)))),
            ..Setup::default()
        };
        let mut site = Site::open("rl_mw_class_503", setup, 100).await;
        site.stub_group("alpha").await;
        let sink = Arc::new(Recorder::default());
        let app = site.app_with_request_log(hook(sink.clone(), 20));
        let resp = app
            .oneshot(post_json(CHAT, Some(site.key()), &chat("alpha")))
            .await
            .unwrap();
        let record = the_only_record(&sink, StatusCode::SERVICE_UNAVAILABLE, resp).await;
        assert_eq!(record.outcome, Outcome::Unavailable);
        assert_eq!(record.error_code.as_deref(), Some("ratelimit_unavailable"));
        site.close().await;
    })
    .await;
}

#[derive(Default)]
struct Stamped(Mutex<Vec<(RequestLogRecord, jiff::Timestamp)>>);

impl RequestLogSink for Stamped {
    fn try_record(&self, record: RequestLogRecord, _: Option<BodyPayload>) {
        self.0
            .lock()
            .unwrap()
            .push((record, jiff::Timestamp::now()));
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_record_is_enqueued_after_the_ledger_settled_the_call() {
    bounded(async {
        let mut site = Site::open("rl_mw_step_order", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let sink = Arc::new(Stamped::default());
        let app = site.app_with_request_log(hook(sink.clone(), 20));
        let resp = app
            .oneshot(post_json(CHAT, Some(site.key()), &chat("alpha")))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let mut seen = None;
        for _ in 0..100 {
            seen = sink.0.lock().unwrap().first().cloned();
            if seen.is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let (record, enqueued_at) = seen.expect("the record was enqueued");
        let settled_us = sqlx::query_scalar!(
            r#"SELECT (extract(epoch FROM max(event_at)) * 1000000)::bigint AS "us!"
                 FROM spend_events WHERE request_id = $1"#,
            litellm_infra_postgres::ids::to_uuid(record.request_id.ulid())
        )
        .fetch_one(site.rig.pools().admin())
        .await
        .unwrap();
        assert!(
            enqueued_at.as_microsecond() >= settled_us,
            "step 10 comes after settlement: the ledger line is older than the enqueue"
        );
        assert!(record.ended_at >= record.started_at);
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_stream_response_body_is_kept_whole_within_the_bound_and_never_when_over_it_or_cut() {
    use litellm_domain::admin::settings::BodyMode;
    use litellm_domain::request_log::RetentionPolicy;
    bounded(async {
        let mut site = Site::open("rl_mw_stream_body", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let all = |max_body_bytes: u32| RetentionPolicy {
            body_mode: BodyMode::All,
            max_body_bytes,
            ..RetentionPolicy::default()
        };
        let sink = Arc::new(Bodies::default());
        let stream_call = |hook: Arc<RequestLogHook>| {
            site.app_with_request_log(hook).oneshot(post_json(
                CHAT,
                Some(site.key()),
                &streamed("alpha"),
            ))
        };
        // Within the bound: the frames the client was sent are the stored response.
        let resp = stream_call(hook_with_policy(sink.clone(), all(64 * 1024)))
            .await
            .unwrap();
        let sent = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let (_, payload) = wait_one(&sink).await;
        let payload = payload.expect("the body policy keeps the bodies");
        assert_eq!(
            payload.response,
            sent.to_vec(),
            "what the client saw is what is kept"
        );

        // Over the bound: no response body, and the request body is still kept.
        let resp = stream_call(hook_with_policy(sink.clone(), all(16)))
            .await
            .unwrap();
        to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let (_, payload) = wait_one(&sink).await;
        assert!(
            payload.is_none_or(|p| p.response.is_empty()),
            "over the bound nothing of the stream is kept"
        );
        assert_eq!(
            sink.1.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "the stream body over the bound was counted once"
        );

        // Cut before the verdict: no response body.
        site.rig.stall_next_stream();
        let resp = stream_call(hook_with_policy(sink.clone(), all(64 * 1024)))
            .await
            .unwrap();
        let mut frames = resp.into_body().into_data_stream();
        let first = tokio::time::timeout(
            Duration::from_secs(10),
            futures_util::StreamExt::next(&mut frames),
        )
        .await
        .unwrap();
        assert!(first.is_some());
        drop(frames);
        let (record, payload) = wait_one(&sink).await;
        assert_eq!(record.outcome, Outcome::ClientCancelled);
        assert!(
            payload.is_none_or(|p| p.response.is_empty()),
            "a cut stream stores no response body"
        );
        site.close().await;
    })
    .await;
}

async fn wait_one(sink: &Bodies) -> (RequestLogRecord, Option<BodyPayload>) {
    for _ in 0..200 {
        if let Some(found) = sink.0.lock().unwrap().pop() {
            return found;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("no record arrived");
}

const TRACEPARENT: &str = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn session_trace_and_requested_model_are_recorded_for_a_served_call_and_a_refused_one() {
    bounded(async {
        let mut site = Site::open("rl_mw_ids", Setup::default(), 100).await;
        let group = site.stub_group("alpha").await;
        let sink = Arc::new(Recorder::default());
        let app = site.app_with_request_log(hook(sink.clone(), 20));
        let req = with_headers(
            post_json(CHAT, Some(site.key()), &chat("alpha")),
            &[
                ("x-litellm-session-id", "sess-77"),
                ("traceparent", TRACEPARENT),
            ],
        );
        let resp = app.oneshot(req).await.unwrap();
        let served = the_only_record(&sink, StatusCode::OK, resp).await;
        assert_eq!(served.session_id.as_deref(), Some("sess-77"));
        assert_eq!(
            served.trace_id.as_deref(),
            Some("0af7651916cd43dd8448eb211c80319c")
        );
        assert_eq!(served.requested_model.as_deref(), Some("alpha"));
        assert_eq!(served.requested_group_id, Some(group));

        // A call refused for its model still says what it asked for, and no group.
        let sink = Arc::new(Recorder::default());
        let app = site.app_with_request_log(hook(sink.clone(), 20));
        let resp = app
            .oneshot(post_json(CHAT, Some(site.key()), &chat("no-such-model")))
            .await
            .unwrap();
        let refused = the_only_record(&sink, StatusCode::NOT_FOUND, resp).await;
        assert_eq!(refused.outcome, Outcome::RejectedInvalid);
        assert_eq!(refused.requested_model.as_deref(), Some("no-such-model"));
        assert!(refused.requested_group_id.is_none());
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_malformed_body_a_rate_limited_call_and_a_stream_that_fails_midway_each_leave_one_record()
{
    use crate::app::admission::e2e::{policy, rates};
    bounded(async {
        // 400: the body is not JSON.
        let mut site = Site::open("rl_mw_class_400", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let sink = Arc::new(Recorder::default());
        let app = site.app_with_request_log(hook(sink.clone(), 20));
        let mut bad = request("POST", CHAT, Some(site.key()), Body::from("{not json"));
        bad.headers_mut().insert(
            axum::http::header::CONTENT_TYPE,
            axum::http::HeaderValue::from_static("application/json"),
        );
        let resp = app.oneshot(bad).await.unwrap();
        let record = the_only_record(&sink, StatusCode::BAD_REQUEST, resp).await;
        assert_eq!(record.outcome, Outcome::RejectedInvalid);
        assert!(record.org_id.is_some() && record.key_id.is_some());
        site.close().await;

        // 429: the second call of a team limited to one request per minute.
        let setup = Setup {
            team_policy: Some(policy(None, Some(rates(Some(1), None, None)))),
            ..Setup::default()
        };
        let mut site = Site::open("rl_mw_class_429", setup, 100).await;
        site.stub_group("alpha").await;
        let sink = Arc::new(Recorder::default());
        let app = site.app_with_request_log(hook(sink.clone(), 20));
        let first = app
            .clone()
            .oneshot(post_json(CHAT, Some(site.key()), &chat("alpha")))
            .await
            .unwrap();
        assert_eq!(first.status(), StatusCode::OK);
        to_bytes(first.into_body(), usize::MAX).await.unwrap();
        let second = app
            .oneshot(post_json(CHAT, Some(site.key()), &chat("alpha")))
            .await
            .unwrap();
        assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS);
        to_bytes(second.into_body(), usize::MAX).await.unwrap();
        let seen = records(&sink, 2).await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(sink.0.lock().unwrap().len(), 2, "one record per request");
        assert_eq!(
            seen.iter()
                .filter(|r| r.outcome == Outcome::RejectedRateLimit)
                .count(),
            1
        );
        site.close().await;

        // A stream the upstream breaks after its first chunks: status 200, an error code, an
        // upstream error outcome.
        let mut site = Site::open("rl_mw_class_stream_fail", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        site.rig.fail_next_stream_midway();
        let sink = Arc::new(Recorder::default());
        let app = site.app_with_request_log(hook(sink.clone(), 20));
        let resp = app
            .oneshot(post_json(CHAT, Some(site.key()), &streamed("alpha")))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let seen = records(&sink, 1).await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(sink.0.lock().unwrap().len(), 1, "one record for the stream");
        let record = &seen[0];
        assert_eq!(record.outcome, Outcome::UpstreamError);
        assert!(record.stream && record.error_code.is_some());
        site.close().await;
    })
    .await;
}
