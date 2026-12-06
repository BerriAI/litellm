//! P8 exit cases (plan Task 72). The generated integration and guardrail sources agree with their
//! manifests and the P8 source guards hold; the legacy callback and guardrail names are all
//! accounted for; the outbox sequencer, the delivery loop and the retention job hold together
//! over one log; the guardrail modes act at their hooks and the MCP guardrails through the tool
//! call pipeline of the gateway process; the 27 designed alert types reach a webhook channel
//! without a license; the metrics port carries no tenant text after a mixed workload.
//!
//! The gateway-process cases run `litellm-server` over a real PostgreSQL and Redis. The only
//! doubles are at the vendor boundary: a scripted OpenAI-compatible endpoint and an MCP upstream.
//! The guardrails are `cel_rule` instances, which declare all eight modes and need no vendor.

use std::convert::Infallible;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use futures_util::StreamExt;
use litellm_app::jobs::Job;
use litellm_domain::ids::{GuardrailId, OrgId};
use litellm_domain::integrations::IntegrationScope;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::clock::Clock;
use litellm_ports::integration::{DlqRepo, GapReason, GapRepo};
use litellm_ports::ops::Role;
use litellm_test_suite::fake_destination::{Behavior, FakeDestination};
use litellm_test_suite::mcp_client::{McpSession, McpTestClient, Opened, Transport};
use litellm_test_suite::mcp_fixture::{FakeMcpConfig, FakeMcpUpstream};
use litellm_test_suite::tenant::{GuardrailFixture, InstanceSpec};
use serde_json::{Value, json};
use tokio::task::JoinHandle;
use ulid::Ulid;
use xtask::repo::workspace_root;

use crate::app::integrations::delivery::{Env, ManualClock, Rig, WIDE, micros, setup, start};
use crate::app::integrations::retention::{
    Clk, DROPPED_HIGH, MARCH_5_NOON, SEVEN_DAYS, add, elect, job, mentions, seeded_february,
    set_cursor, stalled_alerts, ts,
};
use crate::app::integrations::sequencer::{
    ELECTION_INTERVAL, assert_dense, high, outbox_len, seed, start_instance, wait_for_high,
};
use crate::infra_alerting::basic::every_designed_alert_type_reaches_a_webhook_without_a_license;
use crate::server::metrics_port::{
    PRIVATE_GROUP, gateway_with_private_group_over, metrics_after_private_request,
};
use crate::server::p3_wiring::{
    DEFAULT_UPSTREAM_MODEL, Gateway, Reply, Upstream, post_request, send,
};
use crate::server::set;
use crate::support::bounded;
use crate::xtask::gen_integrations::every_legacy_name_maps_to_a_driver_or_an_owner;
use crate::xtask::guardrail_manifest::every_legacy_guardrail_name_is_accounted_for;

const CHAT: &str = "/v1/chat/completions";
const MODEL: &str = "mistral-small-latest";

#[test]
fn generated_sources_agree_with_their_manifests() {
    let root = workspace_root().unwrap();
    let stale = xtask::gen_integrations::run(&root, true).unwrap();
    assert!(
        stale.is_empty(),
        "run `xtask gen-integrations`, these differ: {stale:?}"
    );
}

#[test]
fn p8_source_guards_hold() {
    let root = workspace_root().unwrap();
    let violations = xtask::p8_guards::run(&root).unwrap();
    let found: Vec<String> = violations
        .iter()
        .map(|v| format!("{} {}: {}", v.rule, v.path, v.message))
        .collect();
    assert!(found.is_empty(), "{found:?}");
}

// ---------------------------------------------------------------------------------------------
// Legacy names (appendix A.3.1 and A.3.2)
// ---------------------------------------------------------------------------------------------

#[test]
fn every_legacy_callback_name_is_accounted_for() {
    let root = workspace_root().unwrap();
    let stale = xtask::gen_integrations::run(&root, true).unwrap();
    assert!(
        stale.is_empty(),
        "`xtask gen-integrations --check` differs: {stale:?}"
    );
    every_legacy_name_maps_to_a_driver_or_an_owner();
}

#[test]
fn sixty_four_guardrail_names_are_accounted_for() {
    every_legacy_guardrail_name_is_accounted_for();
}

// ---------------------------------------------------------------------------------------------
// Outbox sequencer, delivery and retention over one log
// ---------------------------------------------------------------------------------------------

/// No hole in seq while the leader changes: the events written while nobody leads wait in the
/// outbox and follow the first leader's range.
async fn leader_switch_leaves_no_seq_hole(env: &Env) {
    seed(&env.pool, "before", 100).await;
    let first = start_instance(&env._db, Role::Admin).await;
    wait_for_high(&env.pool, 100).await;
    first.stop().await;

    seed(&env.pool, "during", 50).await;
    tokio::time::sleep(ELECTION_INTERVAL * 4).await;
    assert_eq!(
        outbox_len(&env.pool).await,
        50,
        "nobody sequences while no leader runs"
    );
    assert_eq!(high(&env.pool).await, 100);

    let second = start_instance(&env._db, Role::Admin).await;
    wait_for_high(&env.pool, 150).await;
    second.stop().await;
    assert_eq!(outbox_len(&env.pool).await, 0);
    assert_dense(&env.pool, 150).await;
}

/// A destination that answers 5xx opens its breaker and holds nobody else back; a destination
/// that refuses one event parks exactly that event in the dead letter queue; events that enter the
/// outbox while the breaker is open are sequenced and delivered all the same.
async fn failing_and_poisoned_destinations_do_not_hold_back_the_healthy_one(env: &Env) {
    const BAD_SEQ: i64 = 77;
    let healthy = FakeDestination::start().await.unwrap();
    let broken = FakeDestination::start().await.unwrap();
    let poisoned = FakeDestination::start().await.unwrap();
    broken.set(Behavior::Status(500));
    let ids = env.event_ids().await;
    poisoned.set(Behavior::RejectBatchHolding {
        ids: vec![ids[&BAD_SEQ].clone()],
        delay: Duration::ZERO,
    });
    let ok = env
        .add("healthy", IntegrationScope::Global, &healthy.endpoint())
        .await;
    let failing = env
        .add("broken", IntegrationScope::Global, &broken.endpoint())
        .await;
    let poison = env
        .add("poisoned", IntegrationScope::Global, &poisoned.endpoint())
        .await;
    // A destination created now starts at the head of the log (`create` of the integration store),
    // and these three are to receive the 150 events already sequenced.
    for id in [ok, failing, poison] {
        set_cursor(&env.pool, id, 0, "active").await;
    }
    let clock = ManualClock::new();
    let running = start(env.worker(Rig::new(WIDE).clock(clock.clone())));

    // The rig runs on a manual clock and a destination holds its lease for `LEASE_TTL` of that
    // clock. The healthy and the poisoned destination are served to the head first: advancing the
    // clock by 600 s below while a round is still sending would expire its lease, a second claim
    // would then send the same range again (the epoch fence only stops the cursor), and each event
    // would reach the destination twice.
    env.wait_cursor(ok, 150).await;
    env.wait_cursor(poison, 150).await;

    for failures in 1..=10 {
        env.wait_failures(failing, failures).await;
        if failures < 10 {
            clock.advance(600);
        }
    }
    let row = env.cursor(failing).await;
    assert_eq!(row.breaker_state, "open");
    assert_eq!(row.cursor_seq, 0, "a refused batch does not advance");
    assert_eq!(
        row.next_micros,
        micros(clock.now()) + 60_000_000,
        "an open breaker keeps the destination idle until the open period ends"
    );

    let mut accepted = poisoned.accepted_ids();
    accepted.sort();
    let mut expected: Vec<String> = ids
        .iter()
        .filter(|(seq, _)| **seq != BAD_SEQ)
        .map(|(_, id)| id.clone())
        .collect();
    expected.sort();
    assert_eq!(accepted, expected, "149 delivered, each once");
    let parked = DlqRepo::list(&env.repo(), poison, 10).await.unwrap();
    assert_eq!(parked.len(), 1);
    assert_eq!(i64::try_from(parked[0].event.seq).unwrap(), BAD_SEQ);
    assert_eq!(parked[0].event.event_id.to_string(), ids[&BAD_SEQ]);

    let leader = start_instance(&env._db, Role::Admin).await;
    seed(&env.pool, "while_open", 30).await;
    wait_for_high(&env.pool, 180).await;
    env.wait_cursor(ok, 180).await;
    env.wait_cursor(poison, 180).await;
    leader.stop().await;
    running.stop().await;

    let all: Vec<String> = env.event_ids().await.into_values().collect();
    assert_eq!(all.len(), 180);
    assert_eq!(healthy.accepted_ids(), all, "in seq order, each once");
    assert_eq!(
        broken.received().len(),
        10,
        "an open breaker sends nothing, however many events arrive"
    );
}

/// A destination whose cursor lies before the oldest retained event is marked `stalled`, the
/// skipped range is recorded as a gap and an alert is raised; a destination at the head is not
/// touched.
async fn lagging_destination_is_stalled_with_its_gap_on_record() {
    let env = setup("p8_exit_lagging").await;
    seeded_february(&env).await;
    let far = add(&env, "far").await;
    let head = add(&env, "head").await;
    set_cursor(&env.pool, far, 0, "active").await;
    set_cursor(&env.pool, head, 190, "active").await;
    let clock = Clk::at(ts(MARCH_5_NOON));
    let lease = elect(&env.pool, 1).await;
    job(&env.pools, clock, SEVEN_DAYS)
        .run_once(&lease)
        .await
        .unwrap();

    let behind = env.cursor(far).await;
    assert_eq!(
        (behind.cursor_seq, behind.state.as_str()),
        (DROPPED_HIGH, "stalled")
    );
    let gaps = GapRepo::list(&env.repo(), far).await.unwrap();
    assert_eq!(gaps.len(), 1);
    assert_eq!(
        (gaps[0].from_seq, gaps[0].to_seq, gaps[0].reason),
        (
            1,
            u64::try_from(DROPPED_HIGH).unwrap(),
            GapReason::Retention
        )
    );
    let current = env.cursor(head).await;
    assert_eq!(
        (current.cursor_seq, current.state.as_str()),
        (190, "active")
    );
    assert!(GapRepo::list(&env.repo(), head).await.unwrap().is_empty());
    let alerts = stalled_alerts(&env.pool).await;
    assert!(mentions(&alerts, far), "{alerts:?}");
    assert!(!mentions(&alerts, head), "{alerts:?}");
    env.close().await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn outbox_sequencer_leader_switch_target_5xx_poison_and_lagging_destination() {
    let env = setup("p8_exit_outbox").await;
    bounded(leader_switch_leaves_no_seq_hole(&env)).await;
    bounded(failing_and_poisoned_destinations_do_not_hold_back_the_healthy_one(&env)).await;
    env.close().await;
    bounded(lagging_destination_is_stalled_with_its_gap_on_record()).await;
}

// ---------------------------------------------------------------------------------------------
// The gateway process with guardrails
// ---------------------------------------------------------------------------------------------

struct Script {
    pieces: Vec<String>,
    first_byte_delay: Duration,
    frame_gap: Duration,
    bodies: Mutex<Vec<Value>>,
}

/// A scripted OpenAI-compatible chat endpoint: it records the bodies it receives and answers
/// with `pieces`, whole for a plain call and one chunk per piece for a stream.
pub(crate) struct ScriptedUpstream {
    pub(crate) base: String,
    script: Arc<Script>,
    task: JoinHandle<()>,
}

fn chunk_frame(delta: Value, finish: Value) -> String {
    let chunk = json!({
        "id": "chatcmpl-scripted", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    });
    format!("data: {chunk}\n\n")
}

fn stream_frames(pieces: &[String]) -> Vec<String> {
    let mut frames: Vec<String> = pieces
        .iter()
        .enumerate()
        .map(|(index, piece)| {
            let delta = if index == 0 {
                json!({"role": "assistant", "content": piece})
            } else {
                json!({"content": piece})
            };
            chunk_frame(delta, Value::Null)
        })
        .collect();
    frames.push(chunk_frame(json!({}), json!("stop")));
    let usage = json!({
        "id": "chatcmpl-scripted", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
        "choices": [],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    });
    frames.push(format!("data: {usage}\n\n"));
    frames.push("data: [DONE]\n\n".to_owned());
    frames
}

async fn scripted_answer(State(script): State<Arc<Script>>, body: Bytes) -> Response {
    let request: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let streaming = request["stream"] == json!(true);
    script
        .bodies
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(request);
    tokio::time::sleep(script.first_byte_delay).await;
    if !streaming {
        let answer = json!({
            "id": "chatcmpl-scripted", "object": "chat.completion", "created": 1, "model": MODEL,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": script.pieces.concat()},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        });
        return (
            [(header::CONTENT_TYPE, "application/json")],
            answer.to_string(),
        )
            .into_response();
    }
    let gap = script.frame_gap;
    let frames =
        futures_util::stream::iter(stream_frames(&script.pieces)).then(move |frame| async move {
            tokio::time::sleep(gap).await;
            Ok::<Bytes, Infallible>(Bytes::from(frame))
        });
    (
        [(header::CONTENT_TYPE, "text/event-stream")],
        Body::from_stream(frames),
    )
        .into_response()
}

impl ScriptedUpstream {
    pub(crate) async fn start(pieces: &[&str]) -> ScriptedUpstream {
        ScriptedUpstream::with_timing(pieces, Duration::ZERO, Duration::from_millis(40)).await
    }

    /// `first_byte_delay` passes before the answer starts, `frame_gap` between two stream frames.
    pub(crate) async fn with_timing(
        pieces: &[&str],
        first_byte_delay: Duration,
        frame_gap: Duration,
    ) -> ScriptedUpstream {
        let script = Arc::new(Script {
            pieces: pieces.iter().map(|piece| (*piece).to_owned()).collect(),
            first_byte_delay,
            frame_gap,
            bodies: Mutex::new(Vec::new()),
        });
        let app = Router::new()
            .route("/v1/chat/completions", post(scripted_answer))
            .with_state(Arc::clone(&script));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        ScriptedUpstream { base, script, task }
    }

    /// The request bodies that reached the endpoint, in arrival order.
    pub(crate) fn bodies(&self) -> Vec<Value> {
        self.script
            .bodies
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Drop for ScriptedUpstream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// One guardrail instance of the organization that owns the test key, mounted on the
/// organization.
pub(crate) struct Rule<'a> {
    pub(crate) name: &'a str,
    pub(crate) driver: &'a str,
    pub(crate) modes: &'a [&'a str],
    pub(crate) params: Value,
    pub(crate) stream_policy: Option<&'a str>,
    pub(crate) logging_only: bool,
    pub(crate) fail_open: bool,
}

impl<'a> Rule<'a> {
    pub(crate) fn new(
        name: &'a str,
        driver: &'a str,
        modes: &'a [&'a str],
        params: Value,
    ) -> Rule<'a> {
        Rule {
            name,
            driver,
            modes,
            params,
            stream_policy: None,
            logging_only: false,
            fail_open: false,
        }
    }
}

async fn mount_rule(gateway: &Gateway, rule: &Rule<'_>) -> GuardrailId {
    let org = gateway.ids().org;
    let mut spec = InstanceSpec::new(rule.name, rule.driver, Some(OrgId::new(org)));
    spec.modes = rule.modes.iter().map(|mode| (*mode).to_owned()).collect();
    let pool = gateway.pool();
    let id = GuardrailFixture::instance(pool, &spec).await.unwrap();
    GuardrailFixture::set_params(pool, id, &rule.params)
        .await
        .unwrap();
    if let Some(policy) = rule.stream_policy {
        GuardrailFixture::set_stream_policy(pool, id, policy)
            .await
            .unwrap();
    }
    if rule.logging_only {
        GuardrailFixture::set_logging_columns(pool, id, true, None)
            .await
            .unwrap();
    }
    if rule.fail_open {
        sqlx::query!(
            "UPDATE guardrail_configs SET on_error = 'fail_open', on_unreachable = 'fail_open' WHERE id = $1",
            to_uuid(id.ulid())
        )
        .execute(pool)
        .await
        .unwrap();
    }
    GuardrailFixture::mount(pool, "org", org, id).await.unwrap();
    id
}

/// A gateway over `upstream_base` whose organization has `rules` mounted: the rows are written
/// and the server starts again over them.
pub(crate) async fn guarded_gateway(
    case: &str,
    upstream_base: &str,
    rules: &[Rule<'_>],
    tune: fn(&mut toml::Table),
) -> Gateway {
    let mut gateway =
        Gateway::open_configured(case, upstream_base, DEFAULT_UPSTREAM_MODEL, None, |_, _| {})
            .await;
    for rule in rules {
        mount_rule(&gateway, rule).await;
    }
    gateway.restart(case, tune).await;
    gateway
}

pub(crate) async fn chat(gateway: &Gateway, text: &str) -> Reply {
    let body = json!({
        "model": "chat-main",
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 16,
    })
    .to_string();
    send(
        gateway.port(),
        &post_request(CHAT, Some(gateway.key()), &[], &body),
    )
    .await
}

fn answer_text(reply: &Reply) -> String {
    reply.json()["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

/// A CEL program that applies `decision` when a text holds `word` and allows otherwise.
pub(crate) fn when_contains(word: &str, decision: &str) -> Value {
    json!({
        "program": format!(
            r#"input.texts.exists(t, t.contains("{word}")) ? {decision} : {{"action": "allow"}}"#
        )
    })
}

pub(crate) const UPPERCASE: &str =
    r#"{"action": "modify", "texts": input.texts.map(t, text.upper(t))}"#;
const BLOCK: &str = r#"{"action": "block", "reason": "blocked by the exit rule"}"#;
const EXPLODE: &str = r#"{"action": "explode"}"#;

fn last_user_text(upstream: &ScriptedUpstream) -> String {
    upstream
        .bodies()
        .last()
        .and_then(|body| body["messages"][0]["content"].as_str().map(str::to_owned))
        .unwrap_or_default()
}

/// The modes that run in a plain call, at their hooks: `pre_call` rewrites what the upstream
/// gets, `during_call` refuses before the upstream answers, `post_call` rewrites the answer,
/// `logging_only` never blocks, and a rule that cannot be evaluated refuses when it fails closed
/// and lets the call through when it fails open. The realtime transcription and the priced
/// drivers have no rig in this tree that drives them through the process; they stay with
/// `binder::guardrails_mounted_for_realtime_input_transcription_judge_the_transcript` and
/// `billing::priced_guardrail_is_admitted_and_settled_with_the_primary`. The streamed post-call
/// hook is exercised by `e2e::p8_stream_rows`, the three MCP modes by
/// `mcp_guardrail_modes_through_the_tool_call_pipeline`.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn guardrail_eight_modes_at_their_hooks() {
    let upstream =
        ScriptedUpstream::with_timing(&["ok"], Duration::from_millis(300), Duration::ZERO).await;
    let fail_open = Rule {
        fail_open: true,
        ..Rule::new(
            "fail-open",
            "cel_rule",
            &["pre_call"],
            when_contains("failopen", EXPLODE),
        )
    };
    let rules = [
        Rule::new(
            "pre-rewrite",
            "cel_rule",
            &["pre_call"],
            when_contains("rewrite", UPPERCASE),
        ),
        Rule::new(
            "during-block",
            "cel_rule",
            &["during_call"],
            when_contains("blockduring", BLOCK),
        ),
        Rule::new(
            "post-uppercase",
            "cel_rule",
            &["post_call"],
            json!({"program": UPPERCASE}),
        ),
        Rule {
            logging_only: true,
            ..Rule::new(
                "watch",
                "cel_rule",
                &["logging_only"],
                when_contains("watchme", BLOCK),
            )
        },
        Rule::new(
            "fail-closed",
            "cel_rule",
            &["pre_call"],
            when_contains("failclosed", EXPLODE),
        ),
        fail_open,
    ];
    let gateway = guarded_gateway("e2e_p8_guardrail_modes", &upstream.base, &rules, |_| {}).await;

    let clean = chat(&gateway, "hello").await;
    assert_eq!(clean.status, 200, "{}", clean.body);
    assert_eq!(last_user_text(&upstream), "hello");
    assert_eq!(answer_text(&clean), "OK", "post_call rewrote the answer");

    let rewritten = chat(&gateway, "please rewrite me").await;
    assert_eq!(rewritten.status, 200, "{}", rewritten.body);
    assert_eq!(
        last_user_text(&upstream),
        "PLEASE REWRITE ME",
        "pre_call rewrote what the upstream received"
    );

    let refused = chat(&gateway, "blockduring now").await;
    assert_eq!(refused.status, 400, "{}", refused.body);
    assert_eq!(refused.json()["error"]["type"], "guardrail_blocked");
    assert_eq!(refused.json()["error"]["guardrail"]["name"], "during-block");
    assert!(
        !refused.body.contains("OK"),
        "the answer of a refused call never reaches the client: {}",
        refused.body
    );

    let watched = chat(&gateway, "watchme").await;
    assert_eq!(
        watched.status, 200,
        "a logging_only guardrail never blocks: {}",
        watched.body
    );
    assert_eq!(answer_text(&watched), "OK");

    let closed = chat(&gateway, "failclosed").await;
    assert_eq!(closed.status, 503, "{}", closed.body);
    assert!(
        closed.body.contains("guardrail_unavailable"),
        "{}",
        closed.body
    );

    let open = chat(&gateway, "failopen").await;
    assert_eq!(
        open.status, 200,
        "a rule that fails open lets the call through: {}",
        open.body
    );
}

/// A chat endpoint that answers a plain call with the text of the last user message and counts
/// the calls it gets.
struct EchoUpstream {
    base: String,
    calls: Arc<AtomicUsize>,
    task: JoinHandle<()>,
}

async fn echo_answer(State(calls): State<Arc<AtomicUsize>>, body: Bytes) -> Response {
    calls.fetch_add(1, Ordering::SeqCst);
    let request: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let text = request["messages"]
        .as_array()
        .and_then(|messages| messages.last())
        .and_then(|message| message["content"].as_str())
        .unwrap_or_default()
        .to_owned();
    let answer = json!({
        "id": "chatcmpl-echo", "object": "chat.completion", "created": 1, "model": MODEL,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    });
    (
        [(header::CONTENT_TYPE, "application/json")],
        answer.to_string(),
    )
        .into_response()
}

impl EchoUpstream {
    async fn start() -> EchoUpstream {
        let calls = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route("/v1/chat/completions", post(echo_answer))
            .with_state(Arc::clone(&calls));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        EchoUpstream { base, calls, task }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl Drop for EchoUpstream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// A refused result is never cached (plan P8, design §8.5): with the response cache of the group
/// on, an answer that was served twice reaches the upstream once, and a call refused by a
/// `pre_call` rule or whose answer a `post_call` rule refuses is evaluated again every time, so
/// the refusal is the guardrail's decision each time and no refused answer is replayed. Refusal
/// by admission precedes the cache lookup (design §8.5) and is not a cache question.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn a_refused_guardrail_result_is_not_cached_when_the_response_cache_is_on() {
    let upstream = EchoUpstream::start().await;
    let case = "e2e_p8_refusal_not_cached";
    let mut gateway = Gateway::open_configured(
        case,
        &upstream.base,
        DEFAULT_UPSTREAM_MODEL,
        None,
        |_, _| {},
    )
    .await;
    sqlx::query!(
        r#"UPDATE model_groups SET cache_policy = '{"enabled": true, "ttl_s": 300}'::jsonb
           WHERE name = 'chat-main' AND owner_org IS NULL"#
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    for rule in [
        Rule::new(
            "refuse-request",
            "cel_rule",
            &["pre_call"],
            when_contains("forbidden", BLOCK),
        ),
        Rule::new(
            "refuse-answer",
            "cel_rule",
            &["post_call"],
            when_contains("leaked", BLOCK),
        ),
    ] {
        mount_rule(&gateway, &rule).await;
    }
    gateway.restart(case, |_| {}).await;

    for _ in 0..2 {
        let reply = chat(&gateway, "a fine question").await;
        assert_eq!(reply.status, 200, "{}", reply.body);
        assert_eq!(answer_text(&reply), "a fine question");
    }
    assert_eq!(
        upstream.calls(),
        1,
        "the answer of the second identical call comes from the cache"
    );

    for _ in 0..2 {
        let reply = chat(&gateway, "a forbidden request").await;
        assert_eq!(reply.status, 400, "{}", reply.body);
        assert_eq!(reply.json()["error"]["type"], "guardrail_blocked");
        assert_eq!(reply.json()["error"]["guardrail"]["name"], "refuse-request");
    }
    assert_eq!(
        upstream.calls(),
        1,
        "a refused request never reaches the upstream"
    );

    for round in 1..=2 {
        let reply = chat(&gateway, "a leaked secret").await;
        assert_eq!(reply.status, 400, "round {round}: {}", reply.body);
        assert_eq!(reply.json()["error"]["type"], "guardrail_blocked");
        assert_eq!(reply.json()["error"]["guardrail"]["name"], "refuse-answer");
        assert_eq!(
            upstream.calls(),
            1 + round,
            "round {round}: the refused answer was not cached, so the upstream is asked again"
        );
        assert!(!reply.body.contains("a leaked secret"), "{}", reply.body);
    }
}

// ---------------------------------------------------------------------------------------------
// MCP guardrails through the tool call pipeline of the gateway process
// ---------------------------------------------------------------------------------------------

fn mcp_hosts(config: &mut toml::Table) {
    set(config, "mcp.allowed_hosts", vec!["127.0.0.1"].into());
}

fn tool_text(message: &Value) -> String {
    message["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

fn refused(message: &Value) -> bool {
    message.get("error").is_some() || message["result"]["isError"] == json!(true)
}

/// The three MCP modes of the guardrail through the real `tools/call` of the gateway process:
/// `pre_mcp_call` rewrites the arguments or refuses before the upstream is reached,
/// `during_mcp_call` refuses a call in flight, `post_mcp_call` rewrites the result.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn mcp_guardrail_modes_through_the_tool_call_pipeline() {
    let tools = FakeMcpUpstream::start(FakeMcpConfig::default())
        .await
        .unwrap();
    let chat_upstream = ScriptedUpstream::start(&["ok"]).await;
    let case = "e2e_p8_mcp_guardrails";
    let mut gateway = Gateway::open_configured(
        case,
        &chat_upstream.base,
        DEFAULT_UPSTREAM_MODEL,
        None,
        |_, _| {},
    )
    .await;
    let (server, tool) = (Ulid::new(), Ulid::new());
    let upstream_url = tools.url().unwrap().to_string();
    sqlx::query!(
        "INSERT INTO mcp_servers (id, name, transport, url, auth, visibility)
         VALUES ($1, $2, 'http', $3, '{\"kind\":\"none\"}'::jsonb, 'all_keys')",
        to_uuid(server),
        "fake_tools",
        upstream_url
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    // The server states its default per-call price, free (user ruling 2026-12-06, ruling 108).
    sqlx::query!(
        "INSERT INTO mcp_tool_prices (server_id, tool_name, unit_price) VALUES ($1, '*', 0)",
        to_uuid(server)
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    sqlx::query!(
        "INSERT INTO mcp_tools (id, server_id, tool_name) VALUES ($1, $2, $3)",
        to_uuid(tool),
        to_uuid(server),
        "echo"
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    sqlx::query!(
        "UPDATE api_keys SET scopes = $2 WHERE id = $1",
        to_uuid(gateway.ids().key),
        &["inference".to_owned(), "mcp".to_owned()]
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    for rule in [
        Rule::new(
            "mcp-pre",
            "cel_rule",
            &["pre_mcp_call"],
            json!({"program": format!(
                r#"input.texts.exists(t, t.contains("blockpre")) ? {BLOCK} : (input.texts.exists(t, t.contains("rewrite")) ? {UPPERCASE} : {{"action": "allow"}})"#
            )}),
        ),
        Rule::new(
            "mcp-during",
            "cel_rule",
            &["during_mcp_call"],
            when_contains("blockduring", BLOCK),
        ),
        Rule::new(
            "mcp-post",
            "cel_rule",
            &["post_mcp_call"],
            when_contains("loud", UPPERCASE),
        ),
    ] {
        mount_rule(&gateway, &rule).await;
    }
    gateway.restart(case, mcp_hosts).await;

    let client = McpTestClient::new(&gateway.server().base_url())
        .unwrap()
        .with_token(gateway.key());
    let Opened::Ready(mut session) = McpSession::open(
        client,
        Transport::StatefulStreamable,
        "2025-11-25",
        "/mcp",
        json!({}),
    )
    .await
    .unwrap() else {
        panic!("the gateway refused the session");
    };
    let listed = session.rpc("tools/list", json!({})).await.unwrap();
    let echo = listed["result"]["tools"]
        .as_array()
        .and_then(|tools| {
            tools
                .iter()
                .filter_map(|tool| tool["name"].as_str())
                .find(|name| name.ends_with("echo"))
        })
        .unwrap_or_else(|| panic!("no echo tool in {listed}"))
        .to_owned();
    let mut call = async |text: &str| {
        session
            .rpc(
                "tools/call",
                json!({"name": echo, "arguments": {"text": text}}),
            )
            .await
            .unwrap()
    };

    let clean = call("hello").await;
    assert_eq!(tool_text(&clean), "hello", "{clean}");
    let rewritten = call("please rewrite me").await;
    assert_eq!(
        tool_text(&rewritten),
        "PLEASE REWRITE ME",
        "pre_mcp_call rewrote the arguments the upstream received: {rewritten}"
    );
    let loud = call("a loud tool").await;
    assert_eq!(
        tool_text(&loud),
        "A LOUD TOOL",
        "post_mcp_call rewrote the result: {loud}"
    );

    let reached = tools.authorizations().len();
    let pre = call("blockpre now").await;
    assert!(refused(&pre), "{pre}");
    assert_eq!(
        tools.authorizations().len(),
        reached,
        "a pre_mcp_call refusal never reaches the upstream"
    );
    let during = call("blockduring now").await;
    assert!(refused(&during), "{during}");
    assert!(!tool_text(&during).contains("blockduring"), "{during}");
}

// ---------------------------------------------------------------------------------------------
// Alerts without a license
// ---------------------------------------------------------------------------------------------

/// Every designed alert type reaches a webhook channel of a database without a license, on the
/// real channel sender, alert table and ops writer. No gateway process raises all 27 types on
/// demand, so the sender is driven directly.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn twenty_seven_alert_types_reach_a_webhook_channel_without_a_license() {
    bounded(every_designed_alert_type_reaches_a_webhook_without_a_license()).await;
}

// ---------------------------------------------------------------------------------------------
// Metrics port
// ---------------------------------------------------------------------------------------------

const PROMPT_MARKER: &str = "tenant-prompt-marker-7f3a91";

/// After served, refused and unknown-model calls, the body of the metrics port holds no
/// identifier of the tenant: not the organization, team, user or key ids, not the key or its
/// parts, not the name of a private model group or the host behind it, not a prompt.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn metrics_port_has_no_tenant_text_after_a_mixed_workload() {
    let upstream = Upstream::start(Duration::ZERO).await;
    let (gateway, org) =
        gateway_with_private_group_over("e2e_p8_metrics_tenant", false, &upstream.base).await;
    let key = gateway.key().to_owned();
    let mut parts = key.split('-').skip(1).map(str::to_owned);
    let (prefix, secret) = (parts.next().unwrap(), parts.next().unwrap());

    let served = chat(&gateway, PROMPT_MARKER).await;
    assert_eq!(served.status, 200, "{}", served.body);
    let anonymous = send(
        gateway.port(),
        &post_request(CHAT, None, &[], r#"{"model":"chat-main","messages":[]}"#),
    )
    .await;
    assert_eq!(anonymous.status, 401, "{}", anonymous.body);
    let unknown = send(
        gateway.port(),
        &post_request(
            CHAT,
            Some(&key),
            &[],
            r#"{"model":"no-such-group","messages":[{"role":"user","content":"x"}]}"#,
        ),
    )
    .await;
    assert!(unknown.status >= 400, "{}", unknown.body);
    let body = metrics_after_private_request(&gateway).await;

    let ids = gateway.ids();
    for tenant in [
        org.to_string(),
        ids.team.to_string(),
        ids.user.to_string(),
        ids.key.to_string(),
        key,
        prefix,
        secret,
        PRIVATE_GROUP.to_owned(),
        "tenant.example".to_owned(),
        PROMPT_MARKER.to_owned(),
    ] {
        assert!(
            !tenant.is_empty() && !body.contains(&tenant),
            "`{tenant}` is on the metrics port:\n{body}"
        );
    }
}
