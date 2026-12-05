use std::net::IpAddr;
use std::sync::{Arc, Mutex};

use jiff::Timestamp;
use litellm_app::request_log::PolicyCache;
use litellm_app::request_log::{RequestLogHook, ResponseEnd};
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
    ctx.set_error(
        "unauthenticated",
        "bad key sk-abcdefghijklmnopqrstuvwxyz012345",
    );
    assert!(ctx.finish(end(401, Some(id()), false)));
    let records = sink.0.lock().expect("records");
    let (r, body) = &records[0];
    assert_eq!(r.outcome, Outcome::RejectedAuth);
    assert_eq!(r.key_prefix.as_deref(), Some("abcdefgh"));
    assert!(r.org_id.is_none() && r.team_id.is_none() && r.user_id.is_none() && r.key_id.is_none());
    assert!(body.is_none() && !r.body_stored);
    assert!(
        !r.error_message.as_deref().unwrap_or("").contains("klmnop"),
        "the message is redacted"
    );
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
    assert_eq!(
        records.len(),
        10,
        "every request reaches the sink, so the rollup counts all"
    );
    assert_eq!(
        records.iter().filter(|(r, _)| r.sample_weight == 0).count(),
        7
    );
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

#[test]
fn a_hold_defers_the_record_until_the_work_under_it_has_ended() {
    let sink = Arc::new(Recorder::default());
    let hook = hook(sink.clone(), 20);
    let ctx = begin(&hook);
    let hold = ctx.hold_end();
    ctx.end_response(end(200, Some(id()), false));
    assert!(
        sink.0.lock().expect("records").is_empty(),
        "the body ended, the settlement did not"
    );
    drop(hold);
    assert_eq!(sink.0.lock().expect("records").len(), 1);
}

#[test]
fn the_record_waits_for_every_hold_and_is_made_once() {
    let sink = Arc::new(Recorder::default());
    let hook = hook(sink.clone(), 20);
    let ctx = begin(&hook);
    let (first, second) = (ctx.hold_end(), ctx.hold_end());
    ctx.end_response(end(200, Some(id()), false));
    drop(first);
    assert!(sink.0.lock().expect("records").is_empty());
    drop(second);
    assert_eq!(sink.0.lock().expect("records").len(), 1);
}

#[test]
fn work_that_finished_before_the_response_ended_records_at_the_end() {
    let sink = Arc::new(Recorder::default());
    let hook = hook(sink.clone(), 20);
    let ctx = begin(&hook);
    drop(ctx.hold_end());
    assert!(
        sink.0.lock().expect("records").is_empty(),
        "no response has ended yet"
    );
    ctx.end_response(end(200, Some(id()), false));
    assert_eq!(sink.0.lock().expect("records").len(), 1);
}

#[test]
fn a_socket_closed_by_a_limit_records_the_status_and_outcome_of_the_close() {
    let sink = Arc::new(Recorder::default());
    let hook = hook(sink.clone(), 20);
    let ctx = begin(&hook);
    let hold = ctx.hold_end();
    ctx.end_response(end(101, Some(id()), false));
    hold.ended_with(429, "session_limit_reached", "the session reached a limit");
    drop(hold);
    let records = sink.0.lock().expect("records");
    let (r, _) = &records[0];
    assert_eq!(
        (r.http_status, r.outcome),
        (429, Outcome::RejectedRateLimit)
    );
    assert_eq!(r.error_code.as_deref(), Some("session_limit_reached"));
}

#[test]
fn a_socket_the_client_dropped_is_cancelled_and_one_closed_cleanly_is_a_success() {
    let sink = Arc::new(Recorder::default());
    let hook = hook(sink.clone(), 20);
    let gone = begin(&hook);
    let hold = gone.hold_end();
    gone.end_response(end(101, Some(id()), false));
    hold.client_gone();
    drop(hold);
    let clean = begin(&hook);
    let hold = clean.hold_end();
    clean.end_response(end(101, Some(id()), false));
    drop(hold);
    let records = sink.0.lock().expect("records");
    assert_eq!(records[0].0.outcome, Outcome::ClientCancelled);
    assert_eq!(records[1].0.outcome, Outcome::Success);
}

#[test]
fn the_edge_can_name_the_surface_and_family_of_what_served_the_request() {
    let sink = Arc::new(Recorder::default());
    let hook = hook(sink.clone(), 20);
    let ctx = begin(&hook);
    ctx.set_class(
        Surface::Passthrough,
        RouteFamily::new("passthrough_provider").expect("family"),
    );
    ctx.finish(end(200, Some(id()), false));
    let records = sink.0.lock().expect("records");
    assert_eq!(records[0].0.surface, Surface::Passthrough);
    assert_eq!(records[0].0.route_family.as_str(), "passthrough_provider");
}

#[tokio::test]
async fn facts_set_on_a_task_that_carries_the_context_land_in_a_record_held_open() {
    use litellm_app::request_log::RequestLogContext;
    use litellm_domain::ids::{DeploymentId, ModelGroupId};
    let sink = Arc::new(Recorder::default());
    let hook = hook(sink.clone(), 20);
    let ctx = begin(&hook);
    let (log, hold) = ctx
        .scope(async {
            let log = RequestLogContext::current().expect("the request's context");
            let hold = log.hold_end();
            (log, hold)
        })
        .await;
    ctx.end_response(end(200, Some(id()), true));
    assert!(sink.0.lock().expect("records").is_empty());
    let (group, deployment) = (
        ModelGroupId::new(Ulid::new()),
        DeploymentId::new(Ulid::new()),
    );
    tokio::spawn(async move {
        log.scope(async move {
            RequestLogContext::with_current(|log| {
                log.set_route(
                    "alpha",
                    Some(group),
                    Some(group),
                    Some(deployment),
                    Some("openai"),
                );
            });
        })
        .await;
        drop(hold);
    })
    .await
    .expect("the settlement task");
    let records = sink.0.lock().expect("records");
    let (r, _) = &records[0];
    assert_eq!(
        r.outcome,
        Outcome::ClientCancelled,
        "a cut stream is a client cancel"
    );
    assert_eq!(
        (r.served_group_id, r.deployment_id),
        (Some(group), Some(deployment))
    );
}

#[test]
fn guardrail_runs_accumulate_and_a_block_keeps_every_body_out() {
    let sink = Arc::new(Recorder::default());
    let hook = hook(sink.clone(), 20);
    let ctx = begin(&hook);
    let decision = |decision| litellm_domain::request_log::record::GuardrailDecision {
        guardrail_id: litellm_domain::ids::GuardrailId::new(Ulid::new()),
        decision,
        duration_ms: 3,
    };
    ctx.add_guardrails(vec![decision("mask")]);
    ctx.add_guardrails(vec![decision("block")]);
    ctx.finish(end(400, Some(id()), false));
    let records = sink.0.lock().expect("records");
    assert_eq!(
        records[0].0.guardrails.len(),
        2,
        "both runs are in the record"
    );
    assert!(!records[0].0.body_stored);
}

fn priced_item(total: &str) -> litellm_ports::billing::SettleItem {
    use litellm_domain::billing::{BillingEvent, SettlementBasis};
    use litellm_domain::cost::apply::CostBreakdown;
    use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
    use litellm_domain::ids::{CatalogVersionId, DeploymentId, ModelGroupId, OperationId};
    use litellm_domain::money::Money;
    use litellm_domain::usage::Usage;
    use litellm_domain::usage::detail::UsageDetail;
    let group = ModelGroupId::new(Ulid::new());
    litellm_ports::billing::SettleItem {
        op: OperationId::new(Ulid::new()),
        event: BillingEvent::Settle {
            basis: SettlementBasis::Authoritative,
        },
        usage_detail: UsageDetail::Llm {
            requested_group: group,
            served_group: group,
            deployment: DeploymentId::new(Ulid::new()),
            provider: "openai".to_owned(),
            captured_model: None,
            usage: Usage::default(),
            cache_hit: false,
        },
        cost: CostBreakdown {
            total: Money::new(total.parse().expect("decimal")),
            lines: Vec::new(),
            price_missing: std::collections::BTreeSet::new(),
            price_tier_fallback: std::collections::BTreeSet::new(),
            price_version: PriceVersion {
                catalog: CatalogVersionId::new(Ulid::new()),
                overrides: OverridesRevision(0),
            },
        },
        evidence: None,
        meta: Default::default(),
        free_quota: None,
        settle_at_reservation: None,
    }
}

#[test]
fn a_response_cost_never_overrides_the_settlements_and_fills_in_only_when_nothing_settled() {
    use litellm_app::request_log::ResponseFacts;
    use litellm_domain::money::Money;
    let money = |text: &str| Money::new(text.parse().expect("decimal"));
    let sink = Arc::new(Recorder::default());
    let hook = hook(sink.clone(), 20);

    let settled = begin(&hook);
    settled.note_settlement(&[priced_item("3")]);
    settled.note_response(ResponseFacts {
        deployment: None,
        fallback: false,
        cost: Some(money("7")),
    });
    settled.finish(end(200, Some(id()), false));

    let unsettled = begin(&hook);
    unsettled.note_response(ResponseFacts {
        deployment: None,
        fallback: false,
        cost: Some(money("7")),
    });
    unsettled.finish(end(200, Some(id()), false));

    let records = sink.0.lock().expect("records");
    assert_eq!(
        records[0].0.cost_display,
        Some(money("3")),
        "the ledger's figure wins"
    );
    assert_eq!(
        records[1].0.cost_display,
        Some(money("7")),
        "without a settlement the response's figure shows"
    );
}

#[derive(Default)]
struct OverBoundSink(std::sync::atomic::AtomicU64);

impl RequestLogSink for OverBoundSink {
    fn try_record(&self, _: RequestLogRecord, _: Option<BodyPayload>) {}

    fn stream_body_over_bound(&self) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

#[test]
fn a_stream_body_over_the_bound_is_reported_to_the_sink() {
    let sink = Arc::new(OverBoundSink::default());
    let hook = hook_over(sink.clone());
    begin(&hook).note_stream_body_over_bound();
    assert_eq!(sink.0.load(std::sync::atomic::Ordering::SeqCst), 1);
}

fn hook_over(sink: Arc<OverBoundSink>) -> Arc<RequestLogHook> {
    RequestLogHook::new(
        sink,
        Arc::new(PolicyCache::new()),
        SecretRedactor::new(16).expect("redactor"),
        AuthFailureDetailLimiter::new(50, 20),
        Arc::new(Fixed(0)),
        Arc::new(Now),
        uuid::Uuid::nil(),
    )
}

// ---------------------------------------------------------------------------------------------
// The body a request keeps (design 8.26.4): the one read before the plugin stage is for requests
// no guardrail saw; a guardrail's version is kept alone, and a block keeps nothing.

const RAW: &str =
    r#"{"model":"no-such-model","messages":[{"role":"user","content":"RAWSECRET-4711"}]}"#;
const MASKED: &str = r#"{"model":"m","messages":[{"role":"user","content":"[REDACTED]"}]}"#;

fn hook_with_policy(
    sink: Arc<Recorder>,
    policy: litellm_domain::request_log::RetentionPolicy,
) -> Arc<RequestLogHook> {
    let cache = PolicyCache::new();
    cache.apply(litellm_ports::request_log::PolicyRows {
        platform: Some(policy),
        orgs: Vec::new(),
        teams: Vec::new(),
    });
    RequestLogHook::new(
        sink,
        Arc::new(cache),
        SecretRedactor::new(16).expect("redactor"),
        AuthFailureDetailLimiter::new(50, 20),
        Arc::new(Fixed(0)),
        Arc::new(Now),
        uuid::Uuid::nil(),
    )
}

fn keeping(
    mode: litellm_domain::admin::settings::BodyMode,
) -> litellm_domain::request_log::RetentionPolicy {
    litellm_domain::request_log::RetentionPolicy {
        body_mode: mode,
        ..Default::default()
    }
}

fn keeping_masked_only() -> litellm_domain::request_log::RetentionPolicy {
    let mut policy = keeping(litellm_domain::admin::settings::BodyMode::All);
    policy.redaction.use_guardrail_mask = true;
    policy
}

fn principal() -> Arc<litellm_app::auth::Principal> {
    crate::app::mcp::features::mcp_principal(litellm_domain::mcp::permission::TriState::Off)
        .principal
}

fn decision(decision: &'static str) -> litellm_domain::request_log::record::GuardrailDecision {
    litellm_domain::request_log::record::GuardrailDecision {
        guardrail_id: litellm_domain::ids::GuardrailId::new(Ulid::new()),
        decision,
        duration_ms: 1,
    }
}

/// The request body the one record of `sink` keeps, `None` when it keeps none.
fn kept(sink: &Recorder) -> Option<String> {
    let records = sink.0.lock().expect("records");
    let (record, payload) = &records[0];
    assert_eq!(
        record.body_stored,
        payload.is_some(),
        "the flag follows the payload"
    );
    payload
        .as_ref()
        .map(|payload| String::from_utf8(payload.request.clone()).expect("utf-8"))
}

#[test]
fn a_refusal_before_the_plugin_stage_keeps_its_body_by_the_policy_of_the_team() {
    use litellm_domain::admin::settings::BodyMode;
    for (mode, stored) in [
        (BodyMode::All, true),
        (BodyMode::ErrorsOnly, true),
        (BodyMode::None, false),
    ] {
        let sink = Arc::new(Recorder::default());
        let hook = hook_with_policy(sink.clone(), keeping(mode));
        let ctx = begin(&hook);
        ctx.set_principal(&principal());
        ctx.set_early_request(bytes::Bytes::from(RAW));
        ctx.set_guardrails_free();
        assert!(ctx.finish(end(404, Some(id()), false)));
        assert_eq!(kept(&sink).is_some(), stored, "{mode:?}");
    }
}

#[test]
fn errors_only_keeps_no_body_of_a_success() {
    let sink = Arc::new(Recorder::default());
    let hook = hook_with_policy(
        sink.clone(),
        keeping(litellm_domain::admin::settings::BodyMode::ErrorsOnly),
    );
    let ctx = begin(&hook);
    ctx.set_principal(&principal());
    ctx.set_early_request(bytes::Bytes::from(RAW));
    ctx.set_guardrails_free();
    assert!(ctx.finish(end(200, Some(id()), false)));
    assert_eq!(kept(&sink), None);
}

#[test]
fn a_request_without_a_principal_and_a_failed_authentication_keep_no_body() {
    let all = keeping(litellm_domain::admin::settings::BodyMode::All);
    let sink = Arc::new(Recorder::default());
    let ctx = begin(&hook_with_policy(sink.clone(), all.clone()));
    ctx.set_early_request(bytes::Bytes::from(RAW));
    ctx.set_bodies(Some(bytes::Bytes::from(RAW)), None);
    ctx.finish(end(400, Some(id()), false));
    assert_eq!(kept(&sink), None, "no principal");

    let sink = Arc::new(Recorder::default());
    let ctx = begin(&hook_with_policy(sink.clone(), all));
    ctx.set_principal(&principal());
    ctx.set_early_request(bytes::Bytes::from(RAW));
    ctx.set_error("unauthenticated", "no");
    ctx.finish(end(401, Some(id()), false));
    assert_eq!(kept(&sink), None, "a failed authentication");
}

#[test]
fn a_guardrail_block_takes_every_body_out_the_early_copy_included() {
    let all = keeping(litellm_domain::admin::settings::BodyMode::All);
    for handed_over_first in [false, true] {
        let sink = Arc::new(Recorder::default());
        let ctx = begin(&hook_with_policy(sink.clone(), all.clone()));
        ctx.set_principal(&principal());
        ctx.set_early_request(bytes::Bytes::from(RAW));
        ctx.set_guardrails_bound();
        if handed_over_first {
            ctx.set_bodies(Some(bytes::Bytes::from(RAW)), None);
        }
        ctx.add_guardrails(vec![decision("block")]);
        ctx.finish(end(400, Some(id()), false));
        assert_eq!(kept(&sink), None, "handed over first: {handed_over_first}");
    }
}

#[test]
fn a_bound_guardrail_keeps_the_body_of_the_plugin_stage_alone_never_the_early_one() {
    let sink = Arc::new(Recorder::default());
    let ctx = begin(&hook_with_policy(
        sink.clone(),
        keeping(litellm_domain::admin::settings::BodyMode::All),
    ));
    ctx.set_principal(&principal());
    ctx.set_early_request(bytes::Bytes::from(RAW));
    ctx.set_guardrails_bound();
    ctx.finish(end(400, Some(id()), false));
    assert_eq!(
        kept(&sink),
        None,
        "refused before the plugin stage handed anything over"
    );
}

#[test]
fn under_a_masked_only_policy_the_raw_body_is_never_kept() {
    // No guardrail at all: the early copy is raw, and the policy keeps masked bodies only.
    let sink = Arc::new(Recorder::default());
    let ctx = begin(&hook_with_policy(sink.clone(), keeping_masked_only()));
    ctx.set_principal(&principal());
    ctx.set_early_request(bytes::Bytes::from(RAW));
    ctx.set_guardrails_free();
    ctx.finish(end(404, Some(id()), false));
    assert_eq!(kept(&sink), None, "early copy, no guardrail");

    // A guardrail edited the request and the run ended before the edited body was handed over.
    let sink = Arc::new(Recorder::default());
    let ctx = begin(&hook_with_policy(sink.clone(), keeping_masked_only()));
    ctx.set_principal(&principal());
    ctx.set_early_request(bytes::Bytes::from(RAW));
    ctx.set_guardrails_bound();
    ctx.add_guardrails(vec![decision("mask")]);
    ctx.note_guardrail_edit();
    ctx.finish(end(502, Some(id()), false));
    assert_eq!(
        kept(&sink),
        None,
        "edit applied, edited body never handed over"
    );

    // The edited body is handed over and the request is refused afterwards: the masked version only.
    let sink = Arc::new(Recorder::default());
    let ctx = begin(&hook_with_policy(sink.clone(), keeping_masked_only()));
    ctx.set_principal(&principal());
    ctx.set_early_request(bytes::Bytes::from(RAW));
    ctx.set_guardrails_bound();
    ctx.add_guardrails(vec![decision("mask")]);
    ctx.note_guardrail_edit();
    ctx.set_bodies(Some(bytes::Bytes::from(MASKED)), None);
    ctx.finish(end(502, Some(id()), false));
    let body = kept(&sink).expect("the masked body is kept");
    assert!(
        body.contains("[REDACTED]") && !body.contains("RAWSECRET"),
        "{body}"
    );
}

#[test]
fn a_body_handed_over_without_a_guardrail_edit_is_not_taken_for_a_masked_one() {
    // A policy that wants masked bodies, a guardrail that masked (decision recorded), and a body
    // handed over without the edit having been applied to it: nothing is kept.
    let sink = Arc::new(Recorder::default());
    let ctx = begin(&hook_with_policy(sink.clone(), keeping_masked_only()));
    ctx.set_principal(&principal());
    ctx.set_guardrails_bound();
    ctx.add_guardrails(vec![decision("mask")]);
    ctx.set_bodies(Some(bytes::Bytes::from(RAW)), None);
    ctx.finish(end(502, Some(id()), false));
    assert_eq!(kept(&sink), None);
}

#[test]
fn a_body_is_kept_only_once_the_guardrails_of_the_request_are_known() {
    // The request was refused before its guardrails were resolved: unknown is not none.
    let sink = Arc::new(Recorder::default());
    let ctx = begin(&hook_with_policy(
        sink.clone(),
        keeping(litellm_domain::admin::settings::BodyMode::All),
    ));
    ctx.set_principal(&principal());
    ctx.set_early_request(bytes::Bytes::from(RAW));
    ctx.finish(end(404, Some(id()), false));
    assert_eq!(kept(&sink), None, "resolution never completed");

    // Once it completed with none, the same request keeps its body.
    let sink = Arc::new(Recorder::default());
    let ctx = begin(&hook_with_policy(
        sink.clone(),
        keeping(litellm_domain::admin::settings::BodyMode::All),
    ));
    ctx.set_principal(&principal());
    ctx.set_early_request(bytes::Bytes::from(RAW));
    ctx.set_guardrails_free();
    ctx.finish(end(404, Some(id()), false));
    assert_eq!(kept(&sink).as_deref(), Some(RAW));

    // A guardrail found later takes it back: bound is never undone by a later "free".
    let sink = Arc::new(Recorder::default());
    let ctx = begin(&hook_with_policy(
        sink.clone(),
        keeping(litellm_domain::admin::settings::BodyMode::All),
    ));
    ctx.set_principal(&principal());
    ctx.set_early_request(bytes::Bytes::from(RAW));
    ctx.set_guardrails_bound();
    ctx.set_guardrails_free();
    ctx.finish(end(404, Some(id()), false));
    assert_eq!(kept(&sink), None);
}

#[test]
fn a_body_that_lacks_a_later_guardrail_edit_is_not_kept_as_masked() {
    let edited_twice = |hand_over_again: bool| {
        let sink = Arc::new(Recorder::default());
        let ctx = begin(&hook_with_policy(sink.clone(), keeping_masked_only()));
        ctx.set_principal(&principal());
        ctx.set_guardrails_bound();
        ctx.add_guardrails(vec![decision("mask")]);
        ctx.note_guardrail_edit();
        ctx.set_bodies(Some(bytes::Bytes::from(MASKED)), None);
        // A second edit, after the body was handed over.
        ctx.add_guardrails(vec![decision("mask")]);
        ctx.note_guardrail_edit();
        if hand_over_again {
            ctx.set_bodies(Some(bytes::Bytes::from(MASKED)), None);
        }
        ctx.finish(end(502, Some(id()), false));
        kept(&sink)
    };
    assert_eq!(
        edited_twice(false),
        None,
        "the body predates the second edit"
    );
    let body = edited_twice(true).expect("the re-masked body is kept");
    assert!(
        body.contains("[REDACTED]") && !body.contains("RAWSECRET"),
        "{body}"
    );
}

#[test]
fn attribution_is_merged_so_a_call_made_for_the_request_never_removes_what_the_request_recorded() {
    let sink = Arc::new(Recorder::default());
    let hook = hook(sink.clone(), 20);
    let ctx = begin(&hook);
    ctx.set_principal(&principal());
    let end_user = litellm_domain::ids::EndUserId::new(Ulid::new());
    ctx.set_route("alpha", None, None, None, None);
    ctx.set_session(Some("sess-1"), Some("0af7651916cd43dd8448eb211c80319c"));
    ctx.set_attribution(Some(end_user), vec!["team-a".to_owned(), "prod".to_owned()]);
    // A judge call admitted under the same context: no end user, a subset of the tags, one more.
    ctx.set_attribution(None, vec!["prod".to_owned(), "judge".to_owned()]);
    assert!(ctx.finish(end(200, Some(id()), false)));
    let records = sink.0.lock().expect("records");
    let (r, _) = &records[0];
    assert_eq!(r.end_user_id, Some(end_user));
    assert_eq!(r.tags, ["team-a", "prod", "judge"]);
    assert_eq!(r.session_id.as_deref(), Some("sess-1"));
    assert_eq!(
        r.trace_id.as_deref(),
        Some("0af7651916cd43dd8448eb211c80319c")
    );
    assert_eq!(r.requested_model.as_deref(), Some("alpha"));
}

#[test]
fn a_request_that_never_authenticated_keeps_no_session_and_no_end_user() {
    let sink = Arc::new(Recorder::default());
    let hook = hook(sink.clone(), 20);
    let ctx = begin(&hook);
    ctx.set_session(Some("sess-1"), None);
    ctx.set_attribution(
        Some(litellm_domain::ids::EndUserId::new(Ulid::new())),
        Vec::new(),
    );
    assert!(ctx.finish(end(401, Some(id()), false)));
    let records = sink.0.lock().expect("records");
    let (r, _) = &records[0];
    assert!(r.session_id.is_none() && r.end_user_id.is_none());
}

#[test]
fn a_later_route_without_a_serving_side_never_erases_what_served_the_call() {
    let sink = Arc::new(Recorder::default());
    let hook = hook(sink.clone(), 20);
    let ctx = begin(&hook);
    ctx.set_principal(&principal());
    let (group, deployment) = (
        litellm_domain::ids::ModelGroupId::new(Ulid::new()),
        litellm_domain::ids::DeploymentId::new(Ulid::new()),
    );
    ctx.set_route(
        "alpha",
        Some(group),
        Some(group),
        Some(deployment),
        Some("openai"),
    );
    // The next round of the same request names its request only.
    ctx.set_route("alpha", Some(group), None, None, None);
    assert!(ctx.finish(end(200, Some(id()), false)));
    let records = sink.0.lock().expect("records");
    let (r, _) = &records[0];
    assert_eq!(
        (r.served_group_id, r.deployment_id, r.provider.as_deref()),
        (Some(group), Some(deployment), Some("openai"))
    );
}
