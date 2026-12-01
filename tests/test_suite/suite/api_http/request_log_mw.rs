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

use super::inference::{Site, post_json, request};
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
        let site = Site::open("rl_mw_classes", Setup::default(), 100).await;
        let sink = Arc::new(Recorder::default());
        let app = site.app_with_request_log(hook(sink.clone(), 20));
        let bad = app
            .clone()
            .oneshot(post_json(CHAT, Some("sk-badbadbadbad-and-the-rest"), &chat("alpha")))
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
        let request_id = served.headers()["x-request-id"].to_str().unwrap().to_owned();
        to_bytes(served.into_body(), usize::MAX).await.unwrap();
        let seen = records(&sink, 2).await;
        assert_eq!(seen.len(), 2, "exactly one record per request");
        let failed = seen.iter().find(|r| r.outcome == Outcome::RejectedAuth).unwrap();
        assert_eq!(failed.http_status, 401);
        assert_eq!(failed.key_prefix.as_deref(), Some("badbadba"));
        assert!(failed.org_id.is_none() && failed.team_id.is_none() && failed.key_id.is_none());
        let ok = seen.iter().find(|r| r.outcome == Outcome::Success).unwrap();
        assert_eq!(ok.request_id.to_string(), request_id);
        assert!(ok.org_id.is_some() && ok.team_id.is_some() && ok.key_id.is_some());
        assert!(ok.served_group_id.is_some() && ok.deployment_id.is_some(), "the settlement named the route");
        assert!(ok.attempts >= 1);
        assert!(ok.cost_display.is_some(), "the cost is set once the call settled");
        assert_eq!(failed.route_family.as_str(), "chat");
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn enqueue_happens_after_the_last_response_byte() {
    bounded(async {
        let site = Site::open("rl_mw_after_bytes", Setup::default(), 100).await;
        let sink = Arc::new(Recorder::default());
        let app = site.app_with_request_log(hook(sink.clone(), 20));
        let resp = app.oneshot(request("POST", CHAT, None, Body::from("{}"))).await.unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(sink.0.lock().unwrap().is_empty(), "nothing is recorded while the body is unread");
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
        let site = Site::open("rl_mw_full_queue", Setup::default(), 100).await;
        let metrics = Arc::new(Counting::default());
        let (sink, _rx) = RequestLogQueue::new(1, metrics.clone(), Arc::new(RollupAccumulator::new()));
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
        assert!(metrics.0.load(std::sync::atomic::Ordering::SeqCst) >= 3, "the overflow was counted");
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
        assert_eq!(seen.iter().filter(|r| r.sample_weight > 0).count(), 3, "detail rows are capped per client IP");
        let counted = RollupAccumulator::new();
        seen.iter().for_each(|r| counted.add(r));
        let total: i64 = counted.drain().requests.iter().map(|(_, c)| c.requests).sum();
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
        let first = tokio::time::timeout(Duration::from_secs(10), futures_util::StreamExt::next(&mut frames))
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
struct Bodies(Mutex<Vec<(RequestLogRecord, Option<BodyPayload>)>>);

impl RequestLogSink for Bodies {
    fn try_record(&self, record: RequestLogRecord, body: Option<BodyPayload>) {
        self.0.lock().unwrap().push((record, body));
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
        let site = Site::open("rl_mw_bodies", Setup::default(), 100).await;
        let sink = Arc::new(Bodies::default());
        let off = one_call_with(
            &site,
            hook_with_policy(sink.clone(), RetentionPolicy::default()),
            &sink,
        )
        .await;
        assert!(off.1.is_none() && !off.0.body_stored, "the default policy keeps no body");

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
