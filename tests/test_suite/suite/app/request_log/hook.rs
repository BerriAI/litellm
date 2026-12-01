use std::net::IpAddr;
use std::sync::{Arc, Mutex};

use jiff::Timestamp;
use litellm_app::request_log::{RequestLogHook, ResponseEnd};
use litellm_app::request_log::PolicyCache;
use litellm_domain::request_log::{
    AuthFailureDetailLimiter, Outcome, RequestLogRecord, RouteFamily, Surface,
};
use litellm_ports::clock::{Clock, RandomDraw};
use litellm_ports::request_log::{BodyPayload, RequestLogSink};
use litellm_util::redaction::SecretRedactor;
use ulid::Ulid;

#[derive(Default)]
struct Recorder(Mutex<Vec<(RequestLogRecord, Option<BodyPayload>)>>);

impl RequestLogSink for Recorder {
    fn try_record(&self, record: RequestLogRecord, body: Option<BodyPayload>) {
        self.0.lock().expect("records").push((record, body));
    }
}

struct Now;
impl Clock for Now {
    fn now(&self) -> Timestamp {
        Timestamp::now()
    }
}

struct Fixed(u64);
impl RandomDraw for Fixed {
    fn draw(&self) -> u64 {
        self.0
    }
}

fn hook(sink: Arc<Recorder>, per_ip_per_min: u32) -> Arc<RequestLogHook> {
    RequestLogHook::new(
        sink,
        Arc::new(PolicyCache::new()),
        SecretRedactor::new(16).expect("redactor"),
        AuthFailureDetailLimiter::new(50, per_ip_per_min),
        Arc::new(Fixed(0)),
        Arc::new(Now),
        uuid::Uuid::nil(),
    )
}

fn end(status: u16, id: Option<litellm_domain::ids::RequestId>, cancelled: bool) -> ResponseEnd {
    ResponseEnd {
        request_id: id,
        http_status: status,
        ended_at: Timestamp::now(),
        cancelled_by_client: cancelled,
        ttft_ms: None,
    }
}

fn begin(hook: &Arc<RequestLogHook>) -> Arc<litellm_app::request_log::RequestLogContext> {
    hook.begin(
        IpAddr::from([10, 1, 1, 1]),
        Some("curl/8.0"),
        Surface::Inference,
        RouteFamily::new("chat").expect("family"),
    )
}

fn id() -> litellm_domain::ids::RequestId {
    litellm_domain::ids::RequestId::from_ulid(Ulid::new())
}

#[test]
fn auth_failure_record_has_the_key_prefix_only_and_no_tenant_columns() {
    let sink = Arc::new(Recorder::default());
    let hook = hook(sink.clone(), 20);
    let ctx = begin(&hook);
    ctx.set_presented_key("sk-abcdefgh-the-rest-of-the-secret");
    ctx.set_error("unauthenticated", "bad key sk-abcdefghijklmnopqrstuvwxyz012345");
    assert!(ctx.finish(end(401, Some(id()), false)));
    let records = sink.0.lock().expect("records");
    let (r, body) = &records[0];
    assert_eq!(r.outcome, Outcome::RejectedAuth);
    assert_eq!(r.key_prefix.as_deref(), Some("abcdefgh"));
    assert!(r.org_id.is_none() && r.team_id.is_none() && r.user_id.is_none() && r.key_id.is_none());
    assert!(body.is_none() && !r.body_stored);
    assert!(!r.error_message.as_deref().unwrap_or("").contains("klmnop"), "the message is redacted");
    assert_eq!(r.user_agent.as_deref(), Some("curl/8.0"));
}

#[test]
fn a_credential_that_is_not_an_sk_key_leaves_no_prefix() {
    let sink = Arc::new(Recorder::default());
    let hook = hook(sink.clone(), 20);
    let ctx = begin(&hook);
    ctx.set_presented_key("eyJhbGciOiJIUzI1NiJ9.payload.sig");
    ctx.finish(end(401, Some(id()), false));
    assert!(sink.0.lock().expect("records")[0].0.key_prefix.is_none());
}

#[test]
fn flood_of_bad_keys_keeps_the_detail_limit_and_counts_every_request() {
    let sink = Arc::new(Recorder::default());
    let hook = hook(sink.clone(), 3);
    let kept = (0..10)
        .filter(|_| {
            let ctx = begin(&hook);
            ctx.finish(end(401, Some(id()), false))
        })
        .count();
    assert_eq!(kept, 3);
    let records = sink.0.lock().expect("records");
    assert_eq!(records.len(), 10, "every request reaches the sink, so the rollup counts all");
    assert_eq!(records.iter().filter(|(r, _)| r.sample_weight == 0).count(), 7);
}

#[test]
fn a_client_that_leaves_is_cancelled_and_a_response_without_an_id_is_not_logged() {
    let sink = Arc::new(Recorder::default());
    let hook = hook(sink.clone(), 20);
    begin(&hook).finish(end(200, Some(id()), true));
    begin(&hook).finish(end(404, None, false));
    let records = sink.0.lock().expect("records");
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].0.outcome, Outcome::ClientCancelled);
}
