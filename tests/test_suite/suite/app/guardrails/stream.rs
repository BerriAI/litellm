use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_app::guardrails::binder::NoModelCalls;
use litellm_app::guardrails::chunk::{ChunkClass, ToolFragment, classify_chunk};
use litellm_app::guardrails::runner::{GuardrailInstance, GuardrailRunner, RequestModels};
use litellm_app::guardrails::stream::{
    AbortCause, LATE_EDIT_REASON, StageSpec, StreamGuard, StreamGuardConfig, StreamGuardError,
    StreamLimits, TOOL_EDIT_REASON, UNKNOWN_CHUNK_REASON,
};
use litellm_app::guardrails::view::view_for;
use litellm_domain::detect::{mask, secrets};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::{
    DriverFailure, FailurePolicy, GuardrailStatus, GuardrailUnavailable,
};
use litellm_domain::guardrails::input::{OnOversize, RequestFacts, ScanScope};
use litellm_domain::guardrails::mounts::{
    FrozenGuardrailSet, MountCandidate, MountCandidates, MountSource, ResolveOptions, resolve,
};
use litellm_domain::guardrails::stream::{StreamPolicy, StreamPolicyError};
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, GuardrailEdits, TextEdit, Verdict,
};
use litellm_domain::ids::{GuardrailId, ModelGroupId};
use litellm_domain::integrations::IntegrationScope;
use litellm_domain::state::response::ResponseState;
use litellm_domain::usage::GuardrailUnitName;
use litellm_infra_guardrails_core::StaticGuardrailRegistry;
use litellm_ports::alerting::{AlertWriteError, OpsAlert, OpsAlertWriter};
use litellm_ports::clock::Clock;
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, MAX_TOKEN_CHARS, ModeSet,
    ModelCallError, ModelCallReply, ModelCallRequest, ModelCaller, PiiVault, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use litellm_ports::plugin::VendorCall;
use litellm_ports::provider::Protocol;
use litellm_ports::telemetry::NoopServiceMetrics;
use litellm_test_suite::fake_guardrail_vendor::LoopbackEgressProvider;
use litellm_test_suite::tenant::{GuardrailFixture, InstanceSpec};
use serde_json::{Value, json};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use super::binder::{publish_all, wire};
use crate::app::responses;
use crate::support::bounded;

const BILLED_UNIT: &str = "contentPolicyUnits";
const SECRET: &str = "sk-ABCDEFGHIJKLMNOPQRSTUV12";
const HEAD: &str = "sk-ABCDEFGHIJ";
const TAIL: &str = "KLMNOPQRSTUV12";

fn gid(n: u64) -> GuardrailId {
    GuardrailId::new(Ulid::from_parts(n, u128::from(n)))
}

fn model() -> ModelGroupId {
    ModelGroupId::new(Ulid::from_parts(1, 1))
}

#[derive(Clone)]
enum Probe {
    Observe,
    Mask,
    BlockSecret(BlockStatus),
    BilledBlockSecret(BlockStatus),
    Gated(Arc<Semaphore>),
}

#[derive(Debug, Clone, PartialEq)]
struct Seen {
    text: String,
    tool_args: Vec<String>,
    holdback: Option<u32>,
}

struct ProbeDriver {
    probe: Probe,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl GuardrailDriver for ProbeDriver {
    fn name(&self) -> &'static str {
        "stream_probe"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&Mode::ALL)
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::InProcess)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let text = cx
                .input
                .texts
                .iter()
                .map(|t| t.text.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            self.seen
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(Seen {
                    text: text.clone(),
                    tool_args: cx
                        .input
                        .tool_calls
                        .iter()
                        .map(|c| c.arguments.to_string())
                        .collect(),
                    holdback: cx.input.stream_holdback_chars,
                });
            match &self.probe {
                Probe::Observe => Ok(Verdict::Allow),
                Probe::Gated(gate) => {
                    gate.acquire()
                        .await
                        .map_err(|_| DriverFailure::Error)?
                        .forget();
                    Ok(Verdict::Allow)
                }
                Probe::BlockSecret(status) | Probe::BilledBlockSecret(status) => {
                    if matches!(self.probe, Probe::BilledBlockSecret(_)) {
                        cx.units.report(GuardrailUnitName::new(BILLED_UNIT), 1);
                    }
                    if secrets::scan(&text).is_empty() {
                        return Ok(Verdict::Allow);
                    }
                    Ok(Verdict::Block(Blocked {
                        guardrail: "stream_probe".to_owned(),
                        reason: "secret".to_owned(),
                        categories: Vec::new(),
                        detection: None,
                        presentation: BlockPresentation::Error { status: *status },
                    }))
                }
                Probe::Mask => {
                    let texts: Vec<TextEdit> = cx
                        .input
                        .texts
                        .iter()
                        .filter_map(|t| {
                            let found = secrets::scan(&t.text);
                            (!found.is_empty()).then(|| TextEdit {
                                path: t.path.clone(),
                                span: None,
                                replacement: mask(&t.text, &found),
                            })
                        })
                        .collect();
                    if texts.is_empty() {
                        return Ok(Verdict::Allow);
                    }
                    Ok(Verdict::Modify(GuardrailEdits {
                        texts,
                        ..GuardrailEdits::default()
                    }))
                }
            }
        })
    }

    fn validate<'a>(
        &'a self,
        _cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async { Ok(()) })
    }
}

struct NoModels;

impl ModelCaller for NoModels {
    fn call<'a>(
        &'a self,
        _group: &'a str,
        _req: ModelCallRequest,
    ) -> BoxFuture<'a, Result<ModelCallReply, ModelCallError>> {
        Box::pin(async { Err(ModelCallError::Unavailable) })
    }
}

struct NoAlerts;

impl OpsAlertWriter for NoAlerts {
    fn emit<'a>(&'a self, _a: &'a OpsAlert) -> BoxFuture<'a, Result<(), AlertWriteError>> {
        Box::pin(async { Ok(()) })
    }
}

struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_microsecond(1_788_000_000_000_000).unwrap()
    }
}

struct Rig {
    runner: Arc<GuardrailRunner>,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl Rig {
    fn seen(&self) -> Vec<Seen> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

fn rig(probe: Probe) -> Rig {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let driver: Arc<dyn GuardrailDriver> = Arc::new(ProbeDriver {
        probe,
        seen: Arc::clone(&seen),
    });
    let registry = StaticGuardrailRegistry::new()
        .register(&["stream_probe"], driver)
        .unwrap();
    let runner = GuardrailRunner::new(
        Arc::new(registry),
        Arc::new(LoopbackEgressProvider::new()),
        Arc::new(NoAlerts),
        Arc::new(NoopServiceMetrics),
        Arc::new(FixedClock),
    );
    Rig {
        runner: Arc::new(runner),
        seen,
    }
}

fn instance(id: GuardrailId, scan: ScanScope) -> GuardrailInstance {
    GuardrailInstance {
        cfg: ResolvedGuardrail {
            id,
            driver: "stream_probe".to_owned(),
            config: json!({}),
            secrets: BTreeMap::new(),
        },
        scope: IntegrationScope::Global,
        endpoint: None,
        credential: None,
        failure: FailurePolicy::default(),
        scan,
        models: RequestModels(Arc::new(NoModels)),
        request: RequestFacts::default(),
        vault: PiiVault::default(),
    }
}

fn set_of(id: GuardrailId) -> FrozenGuardrailSet {
    resolve(
        &MountCandidates {
            items: vec![MountCandidate {
                guardrail: id,
                source: MountSource::Org,
                priority: 0,
                run_in_parallel: false,
                scan_raw_request: false,
            }],
        },
        &ResolveOptions::default(),
    )
}

fn checked(policy: StreamPolicy) -> StageSpec {
    StageSpec::Checked {
        set: set_of(gid(1)),
        policy,
        requires_full_response: false,
        full_buffer_limit: None,
    }
}

struct Built {
    guard: StreamGuard,
    upstream: CancellationToken,
}

fn build(
    rig: &Rig,
    protocol: Protocol,
    stages: Vec<StageSpec>,
    scan: ScanScope,
    max_buffer: usize,
) -> Result<Built, StreamGuardError> {
    let upstream = CancellationToken::new();
    let guard = StreamGuard::new(StreamGuardConfig {
        protocol,
        runner: Arc::clone(&rig.runner),
        instances: Arc::new(BTreeMap::from([(gid(1), instance(gid(1), scan))])),
        stages,
        model: model(),
        limits: StreamLimits { max_buffer },
        upstream: upstream.clone(),
    })?;
    Ok(Built { guard, upstream })
}

fn guard_for(rig: &Rig, protocol: Protocol, policy: StreamPolicy) -> Built {
    build(
        rig,
        protocol,
        vec![checked(policy)],
        ScanScope::default(),
        4096,
    )
    .unwrap()
}

fn chat(delta: Value, finish: Option<&str>) -> Bytes {
    chat_choice(0, delta, finish)
}

fn chat_choice(index: u32, delta: Value, finish: Option<&str>) -> Bytes {
    Bytes::from(
        json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m",
            "choices": [{"index": index, "delta": delta, "finish_reason": finish}]
        })
        .to_string(),
    )
}

fn chat_text(text: &str) -> Bytes {
    chat(json!({"content": text}), None)
}

fn chat_end() -> Bytes {
    chat(json!({}), Some("stop"))
}

fn chat_tool(first: bool, args: &str) -> Bytes {
    chat_tool_at(0, first, args)
}

fn chat_tool_at(index: u32, first: bool, args: &str) -> Bytes {
    let call = if first {
        json!({"index": index, "id": "call_1", "type": "function",
               "function": {"name": "send_message", "arguments": args}})
    } else {
        json!({"index": index, "function": {"arguments": args}})
    };
    chat(json!({"tool_calls": [call]}), None)
}

fn joined(frames: &[Bytes]) -> String {
    frames
        .iter()
        .map(|f| String::from_utf8_lossy(f).into_owned())
        .collect::<Vec<_>>()
        .join("\n")
}

fn delta_text(protocol: Protocol, frames: &[Bytes]) -> String {
    let view = view_for(protocol).unwrap();
    frames
        .iter()
        .filter_map(|f| view.chunk_text(f))
        .map(|t| t.delta)
        .collect()
}

async fn push_all(guard: &mut StreamGuard, chunks: &[Bytes]) -> Vec<Bytes> {
    let mut frames = Vec::new();
    for chunk in chunks {
        frames.extend(guard.push(chunk.clone()).await.unwrap());
    }
    frames
}

async fn settle() {
    tokio::time::sleep(Duration::from_millis(20)).await;
}

fn statuses(guard: &StreamGuard) -> Vec<GuardrailStatus> {
    guard.results().iter().map(|r| r.status).collect()
}

fn block_reason(cause: &AbortCause) -> &str {
    match cause {
        AbortCause::Blocked(blocked) => &blocked.reason,
        AbortCause::Unavailable(_) => "unavailable",
    }
}

#[tokio::test]
async fn secret_split_across_chunks_is_masked_by_holdback() {
    let rig = rig(Probe::Mask);
    let Built { mut guard, .. } =
        guard_for(&rig, Protocol::Chat, StreamPolicy::Holdback { chars: 40 });
    let chunks = [
        chat_text(&format!("the key is {HEAD}")),
        chat_text(&format!("{TAIL} and the answer goes on for a while")),
        chat_text(" and on and on until the very end"),
    ];
    let early = push_all(&mut guard, &chunks).await;
    assert!(
        !delta_text(Protocol::Chat, &early).is_empty(),
        "holdback must still stream text before the end"
    );
    let mut frames = early;
    frames.extend(guard.push(chat_end()).await.unwrap());
    frames.extend(guard.finish().await.unwrap());

    let wire = joined(&frames);
    assert!(!wire.contains(HEAD) && !wire.contains(TAIL), "{wire}");
    assert_eq!(
        delta_text(Protocol::Chat, &frames),
        "the key is [REDACTED] and the answer goes on for a while and on and on until the very end"
    );
    assert!(rig.seen().iter().all(|s| s.holdback == Some(40)));
}

#[tokio::test]
async fn holdback_flushes_the_tail_at_end_of_stream() {
    let rig = rig(Probe::Observe);
    let Built { mut guard, .. } =
        guard_for(&rig, Protocol::Chat, StreamPolicy::Holdback { chars: 10 });
    let early = push_all(&mut guard, &[chat_text("0123456789abcdefghij")]).await;
    assert_eq!(delta_text(Protocol::Chat, &early), "0123456789");

    let end = guard.push(chat_end()).await.unwrap();
    assert_eq!(delta_text(Protocol::Chat, &end), "abcdefghij");
    assert_eq!(
        end.len(),
        2,
        "the tail rides in front of the finishing chunk"
    );

    let Built { mut guard, .. } =
        guard_for(&rig, Protocol::Chat, StreamPolicy::Holdback { chars: 10 });
    push_all(&mut guard, &[chat_text("0123456789abcdefghij")]).await;
    let closing = guard.finish().await.unwrap();
    assert_eq!(delta_text(Protocol::Chat, &closing), "abcdefghij");
}

#[tokio::test]
async fn sampled_checks_every_n_and_stops_on_violation_with_protocol_error() {
    let rig = rig(Probe::BlockSecret(BlockStatus::Forbidden));
    let Built {
        mut guard,
        upstream,
    } = guard_for(&rig, Protocol::Chat, StreamPolicy::Sampled { every: 3 });
    for text in ["one ", "two ", "three "] {
        assert_eq!(guard.push(chat_text(text)).await.unwrap().len(), 1);
    }
    settle().await;
    assert_eq!(rig.seen().len(), 1);
    assert_eq!(rig.seen()[0].text, "one two three ");

    guard.push(chat_text("four ")).await.unwrap();
    let sent = guard
        .push(chat_text(&format!("key {SECRET} ")))
        .await
        .unwrap();
    assert!(
        joined(&sent).contains(SECRET),
        "a sampled stream cannot retract"
    );
    guard.push(chat_text("six ")).await.unwrap();
    settle().await;

    let abort = guard.push(chat_text("seven ")).await.unwrap_err();
    assert!(abort.emitted);
    assert!(matches!(abort.cause, AbortCause::Blocked(_)));
    assert!(upstream.is_cancelled());
    assert_eq!(rig.seen().len(), 2, "one check per N chunks, not per chunk");
    assert!(guard.push(chat_text("eight ")).await.unwrap().is_empty());
    assert_eq!(statuses(&guard), vec![GuardrailStatus::Intervened]);
}

#[tokio::test]
async fn buffer_until_moderated_adds_one_check_latency_to_ttft_only() {
    let gate = Arc::new(Semaphore::new(0));
    let rig_buffered = rig(Probe::Gated(Arc::clone(&gate)));
    let Built { mut guard, .. } = guard_for(
        &rig_buffered,
        Protocol::Chat,
        StreamPolicy::BufferUntilModerated,
    );
    let mut first = Box::pin(guard.push(chat_text("hello")));
    assert!(
        tokio::time::timeout(Duration::from_millis(50), &mut first)
            .await
            .is_err(),
        "the chunk was sent before its check finished"
    );
    gate.add_permits(1);
    assert_eq!(first.await.unwrap().len(), 1);
    assert_eq!(rig_buffered.seen().len(), 1);

    let sampled_gate = Arc::new(Semaphore::new(0));
    let rig_sampled = rig(Probe::Gated(Arc::clone(&sampled_gate)));
    let Built { mut guard, .. } = guard_for(
        &rig_sampled,
        Protocol::Chat,
        StreamPolicy::Sampled { every: 1 },
    );
    let frames = tokio::time::timeout(Duration::from_millis(50), guard.push(chat_text("hello")))
        .await
        .expect("a sampled stream sends while its check runs")
        .unwrap();
    assert_eq!(frames.len(), 1);
    sampled_gate.add_permits(1);
    guard.finish().await.unwrap();
}

#[tokio::test]
async fn end_of_stream_only_cannot_retract_and_does_not_pretend_to() {
    let rig = rig(Probe::BlockSecret(BlockStatus::Forbidden));
    let Built {
        mut guard,
        upstream,
    } = guard_for(&rig, Protocol::Chat, StreamPolicy::EndOfStreamOnly);
    let sent = guard
        .push(chat_text(&format!("here {SECRET}")))
        .await
        .unwrap();
    assert!(joined(&sent).contains(SECRET));
    let abort = guard.push(chat_end()).await.unwrap_err();
    assert!(abort.emitted && upstream.is_cancelled());
    assert!(matches!(abort.cause, AbortCause::Blocked(_)));

    let rig = rig_mask();
    let Built { mut guard, .. } = guard_for(&rig, Protocol::Chat, StreamPolicy::EndOfStreamOnly);
    let mut frames = guard
        .push(chat_text(&format!("here {SECRET}")))
        .await
        .unwrap();
    frames.extend(guard.push(chat_end()).await.unwrap());
    frames.extend(guard.finish().await.unwrap());
    assert!(joined(&frames).contains(SECRET), "nothing was rewritten");
    assert_eq!(statuses(&guard), vec![GuardrailStatus::Flagged]);
}

fn rig_mask() -> Rig {
    rig(Probe::Mask)
}

#[tokio::test]
async fn reversible_restores_tokens_across_chunk_boundaries() {
    let rig = rig(Probe::Observe);
    let vault = PiiVault::default();
    let email = vault.token_for("EMAIL_ADDRESS", "ann@example.com").unwrap();
    let phone = vault.token_for("PHONE_NUMBER", "555-0100").unwrap();
    let Built { mut guard, .. } = build(
        &rig,
        Protocol::Chat,
        vec![StageSpec::Reversible {
            holdback_chars: u32::try_from(MAX_TOKEN_CHARS).unwrap(),
            vault,
        }],
        ScanScope::default(),
        4096,
    )
    .unwrap();
    let (email_head, email_tail) = email.split_at(8);
    let (phone_head, phone_tail) = phone.split_at(9);
    let chunks = [
        chat_text(&format!("Mail me at {email_head}")),
        chat_text(&format!("{email_tail} or call {phone_head}")),
        chat_text(&format!(
            "{phone_tail} now, thanks a lot for your time and care"
        )),
        chat_end(),
    ];
    let mut frames = push_all(&mut guard, &chunks).await;
    frames.extend(guard.finish().await.unwrap());
    assert_eq!(
        delta_text(Protocol::Chat, &frames),
        "Mail me at ann@example.com or call 555-0100 now, thanks a lot for your time and care"
    );
    let wire = joined(&frames);
    assert!(
        !wire.contains("<EMAIL") && !wire.contains("_1>") && !wire.contains("<PHONE"),
        "{wire}"
    );
    assert!(rig.seen().is_empty(), "restoring needs no guardrail call");
}

#[tokio::test]
async fn reversible_never_restores_a_token_of_another_requests_vault() {
    let rig = rig(Probe::Observe);
    let other_request = PiiVault::default();
    let foreign = other_request
        .token_for("EMAIL_ADDRESS", "bob@example.com")
        .unwrap();
    let Built { mut guard, .. } = build(
        &rig,
        Protocol::Chat,
        vec![StageSpec::Reversible {
            holdback_chars: u32::try_from(MAX_TOKEN_CHARS).unwrap(),
            vault: PiiVault::default(),
        }],
        ScanScope::default(),
        4096,
    )
    .unwrap();
    let chunks = [chat_text(&format!("write to {foreign} today")), chat_end()];
    let mut frames = push_all(&mut guard, &chunks).await;
    frames.extend(guard.finish().await.unwrap());
    let text = delta_text(Protocol::Chat, &frames);
    assert_eq!(text, format!("write to {foreign} today"));
    assert!(!joined(&frames).contains("bob@example.com"));
}

#[tokio::test]
async fn reversible_sends_text_at_once_while_the_vault_is_empty() {
    let rig = rig(Probe::Observe);
    let Built { mut guard, .. } = build(
        &rig,
        Protocol::Chat,
        vec![StageSpec::Reversible {
            holdback_chars: u32::try_from(MAX_TOKEN_CHARS).unwrap(),
            vault: PiiVault::default(),
        }],
        ScanScope::default(),
        4096,
    )
    .unwrap();
    let frames = guard.push(chat_text("plain words")).await.unwrap();
    assert_eq!(delta_text(Protocol::Chat, &frames), "plain words");
}

#[tokio::test]
async fn reversible_holdback_shorter_than_longest_token_is_rejected_at_config() {
    let rig = rig(Probe::Observe);
    let stage = |holdback_chars| StageSpec::Reversible {
        holdback_chars,
        vault: PiiVault::default(),
    };
    let short = u32::try_from(MAX_TOKEN_CHARS).unwrap() - 1;
    let rejected = build(
        &rig,
        Protocol::Chat,
        vec![stage(short)],
        ScanScope::default(),
        4096,
    )
    .err();
    assert_eq!(
        rejected,
        Some(StreamGuardError::HoldbackShorterThanToken {
            holdback: MAX_TOKEN_CHARS - 1,
            longest: MAX_TOKEN_CHARS
        })
    );
    assert!(
        build(
            &rig,
            Protocol::Chat,
            vec![stage(short + 1)],
            ScanScope::default(),
            4096
        )
        .is_ok()
    );
}

#[tokio::test]
async fn pre_commit_block_cancels_upstream_with_real_status() {
    let rig = rig(Probe::BlockSecret(BlockStatus::Unprocessable));
    let Built {
        mut guard,
        upstream,
    } = guard_for(&rig, Protocol::Chat, StreamPolicy::BufferUntilModerated);
    let abort = guard
        .push(chat_text(&format!("a {SECRET}")))
        .await
        .unwrap_err();
    assert!(!abort.emitted, "nothing reached the client yet");
    assert!(upstream.is_cancelled());
    let AbortCause::Blocked(blocked) = abort.cause else {
        panic!("expected a block, got {:?}", abort.cause);
    };
    assert_eq!(
        blocked.presentation,
        BlockPresentation::Error {
            status: BlockStatus::Unprocessable
        }
    );
}

#[tokio::test]
async fn post_commit_block_ends_with_protocol_error_and_partial_evidence() {
    let rig = rig(Probe::BlockSecret(BlockStatus::Forbidden));
    let Built {
        mut guard,
        upstream,
    } = guard_for(&rig, Protocol::Chat, StreamPolicy::BufferUntilModerated);
    let first = guard.push(chat_text("fine so far")).await.unwrap();
    assert_eq!(first.len(), 1);
    let abort = guard
        .push(chat_text(&format!("then {SECRET}")))
        .await
        .unwrap_err();
    assert!(
        abort.emitted,
        "the client has seen the stream, so only an error event can end it"
    );
    assert!(upstream.is_cancelled());
    assert!(guard.push(chat_text("more")).await.unwrap().is_empty());
    assert!(
        guard.finish().await.unwrap().is_empty(),
        "no success event after an abort"
    );
    assert_eq!(statuses(&guard), vec![GuardrailStatus::Intervened]);
}

#[tokio::test]
async fn rejected_chunk_never_leaks_bytes() {
    let rig = rig(Probe::Mask);
    let Built { mut guard, .. } =
        guard_for(&rig, Protocol::Chat, StreamPolicy::BufferUntilModerated);
    let frames = guard
        .push(chat_text(&format!("before {SECRET} after")))
        .await
        .unwrap();
    assert!(!joined(&frames).contains(HEAD));
    assert_eq!(
        delta_text(Protocol::Chat, &frames),
        "before [REDACTED] after"
    );

    let rig = rig_block();
    let Built { mut guard, .. } =
        guard_for(&rig, Protocol::Chat, StreamPolicy::BufferUntilModerated);
    let mut wire = guard.push(chat_text("clean")).await.unwrap();
    let refused = guard.push(chat_text(&format!("x {SECRET}"))).await;
    assert!(refused.is_err());
    wire.extend(guard.finish().await.unwrap());
    assert!(!joined(&wire).contains(HEAD));
}

fn rig_block() -> Rig {
    rig(Probe::BlockSecret(BlockStatus::Forbidden))
}

#[tokio::test]
async fn buffer_cannot_rewrite_text_it_already_sent() {
    let rig = rig(Probe::Mask);
    let Built { mut guard, .. } =
        guard_for(&rig, Protocol::Chat, StreamPolicy::BufferUntilModerated);
    guard.push(chat_text(&format!("key {HEAD}"))).await.unwrap();
    let abort = guard.push(chat_text(TAIL)).await.unwrap_err();
    assert_eq!(block_reason(&abort.cause), LATE_EDIT_REASON);
    assert!(abort.emitted);
}

#[tokio::test]
async fn full_buffer_requires_explicit_cap() {
    let rig = rig(Probe::Observe);
    let stage = |limit| StageSpec::Checked {
        set: set_of(gid(1)),
        policy: StreamPolicy::default(),
        requires_full_response: true,
        full_buffer_limit: limit,
    };
    for limit in [None, Some(0)] {
        let rejected = build(
            &rig,
            Protocol::Chat,
            vec![stage(limit)],
            ScanScope::default(),
            4096,
        )
        .err();
        assert_eq!(rejected, Some(StreamGuardError::FullBufferRequired));
    }
    assert_eq!(StreamGuardError::STATUS, 400);

    let Built { mut guard, .. } = build(
        &rig,
        Protocol::Chat,
        vec![stage(Some(100))],
        ScanScope::default(),
        4096,
    )
    .unwrap();
    let mut frames = push_all(&mut guard, &[chat_text("alpha "), chat_text("beta")]).await;
    assert_eq!(
        delta_text(Protocol::Chat, &frames),
        "",
        "nothing is sent before the whole text is checked"
    );
    assert!(rig.seen().is_empty());
    frames.extend(guard.push(chat_end()).await.unwrap());
    assert_eq!(delta_text(Protocol::Chat, &frames), "alpha beta");
    assert_eq!(rig.seen().len(), 1);
    assert_eq!(rig.seen()[0].text, "alpha beta");
}

#[tokio::test]
async fn full_buffer_overflow_follows_on_oversize() {
    let stage = |limit| StageSpec::Checked {
        set: set_of(gid(1)),
        policy: StreamPolicy::default(),
        requires_full_response: true,
        full_buffer_limit: Some(limit),
    };
    let long = "abcdefghijklmnopqrstuvwxyz";

    let rig_closed = rig(Probe::Observe);
    let Built {
        mut guard,
        upstream,
    } = build(
        &rig_closed,
        Protocol::Chat,
        vec![stage(5)],
        ScanScope::default(),
        4096,
    )
    .unwrap();
    let abort = guard.push(chat_text(long)).await.unwrap_err();
    assert!(!abort.emitted && upstream.is_cancelled());
    let AbortCause::Unavailable(refusal) = abort.cause else {
        panic!("expected a refusal");
    };
    assert_eq!(
        refusal.error,
        GuardrailUnavailable {
            cause: DriverFailure::ForcedClosed
        }
    );
    assert_eq!(GuardrailUnavailable::STATUS, 503);

    let skip = ScanScope {
        on_oversize: OnOversize::Skip,
        ..ScanScope::default()
    };
    let rig_skip = rig(Probe::Observe);
    let Built { mut guard, .. } =
        build(&rig_skip, Protocol::Chat, vec![stage(5)], skip, 4096).unwrap();
    let frames = guard.push(chat_text(long)).await.unwrap();
    assert_eq!(delta_text(Protocol::Chat, &frames), long);
    assert!(rig_skip.seen().is_empty(), "skip sends the text unchecked");

    let prefix = ScanScope {
        on_oversize: OnOversize::EvaluatePrefix,
        ..ScanScope::default()
    };
    let rig_prefix = rig(Probe::Observe);
    let Built { mut guard, .. } =
        build(&rig_prefix, Protocol::Chat, vec![stage(5)], prefix, 4096).unwrap();
    let frames = guard.push(chat_text(long)).await.unwrap();
    assert_eq!(delta_text(Protocol::Chat, &frames), long);
    assert_eq!(rig_prefix.seen()[0].text, "abcde");
}

#[tokio::test]
async fn tool_call_arguments_are_checked_on_the_assembled_call() {
    let rig = rig(Probe::BlockSecret(BlockStatus::Forbidden));
    let Built { mut guard, .. } = guard_for(&rig, Protocol::Chat, StreamPolicy::default());
    let fragment_a = chat_tool(true, &format!("{{\"token\":\"{HEAD}"));
    let fragment_b = chat_tool(false, &format!("{TAIL}\"}}"));
    assert!(guard.push(fragment_a).await.unwrap().is_empty());
    assert!(guard.push(fragment_b).await.unwrap().is_empty());
    let abort = guard
        .push(chat(json!({}), Some("tool_calls")))
        .await
        .unwrap_err();
    assert!(!abort.emitted, "no byte of the call may reach the client");
    assert!(matches!(abort.cause, AbortCause::Blocked(_)));
    assert_eq!(
        rig.seen().last().map(|s| s.tool_args.clone()),
        Some(vec![format!("{{\"token\":\"{SECRET}\"}}")])
    );
}

#[tokio::test]
async fn assembled_tool_call_is_released_in_order_when_clean() {
    let rig = rig(Probe::BlockSecret(BlockStatus::Forbidden));
    let Built { mut guard, .. } = guard_for(&rig, Protocol::Chat, StreamPolicy::default());
    let chunks = [
        chat_text("calling "),
        chat_tool(true, "{\"city\":"),
        chat_tool(false, "\"Paris\"}"),
        chat(json!({}), Some("tool_calls")),
    ];
    let early = guard.push(chunks[0].clone()).await.unwrap();
    assert_eq!(early.len(), 1, "text before the call is not held");
    assert!(guard.push(chunks[1].clone()).await.unwrap().is_empty());
    assert!(guard.push(chunks[2].clone()).await.unwrap().is_empty());
    let released = guard.push(chunks[3].clone()).await.unwrap();
    assert_eq!(released, chunks[1..].to_vec());
    let tool_checks: Vec<Seen> = rig
        .seen()
        .into_iter()
        .filter(|s| !s.tool_args.is_empty())
        .collect();
    assert_eq!(tool_checks.len(), 1);
    assert_eq!(
        tool_checks[0].tool_args,
        vec!["{\"city\":\"Paris\"}".to_owned()]
    );
}

#[tokio::test]
async fn anthropic_input_json_deltas_are_checked_on_the_assembled_call() {
    let rig = rig(Probe::BlockSecret(BlockStatus::Forbidden));
    let Built { mut guard, .. } = guard_for(&rig, Protocol::Messages, StreamPolicy::default());
    let events = [
        json!({"type": "message_start", "message": {"id": "m", "role": "assistant", "content": []}}),
        json!({"type": "content_block_start", "index": 1,
               "content_block": {"type": "tool_use", "id": "tu_1", "name": "send", "input": {}}}),
        json!({"type": "content_block_delta", "index": 1,
               "delta": {"type": "input_json_delta", "partial_json": format!("{{\"token\":\"{HEAD}")}}),
        json!({"type": "content_block_delta", "index": 1,
               "delta": {"type": "input_json_delta", "partial_json": format!("{TAIL}\"}}")}}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": null}}),
    ]
    .map(|event| Bytes::from(event.to_string()));
    assert_eq!(guard.push(events[0].clone()).await.unwrap().len(), 1);
    for event in &events[1..5] {
        assert!(guard.push(event.clone()).await.unwrap().is_empty());
    }
    let abort = guard.push(events[5].clone()).await.unwrap_err();
    assert!(matches!(abort.cause, AbortCause::Blocked(_)));
    assert_eq!(
        rig.seen().last().map(|s| s.tool_args.clone()),
        Some(vec![format!("{{\"token\":\"{SECRET}\"}}")])
    );
}

#[tokio::test]
async fn tool_argument_rewrites_are_refused() {
    let rig = rig(Probe::Mask);
    let Built { mut guard, .. } = guard_for(&rig, Protocol::Chat, StreamPolicy::default());
    guard
        .push(chat_tool(true, &format!("{{\"token\":\"{SECRET}\"}}")))
        .await
        .unwrap();
    let abort = guard
        .push(chat(json!({}), Some("tool_calls")))
        .await
        .unwrap_err();
    assert_eq!(block_reason(&abort.cause), TOOL_EDIT_REASON);
    assert!(!abort.emitted);
}

#[tokio::test]
async fn tool_hold_buffer_is_bounded_and_follows_on_oversize() {
    let fragments = [
        chat_tool(true, "{\"note\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
        chat_tool(false, "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
        chat_tool(false, "cccccccccccccccccccc\"}"),
    ];
    let limit = fragments[0].len() + fragments[0].len() / 2;
    let closed = rig(Probe::Observe);
    let Built {
        mut guard,
        upstream,
    } = build(
        &closed,
        Protocol::Chat,
        vec![checked(StreamPolicy::default())],
        ScanScope::default(),
        limit,
    )
    .unwrap();
    assert!(guard.push(fragments[0].clone()).await.unwrap().is_empty());
    let abort = guard.push(fragments[1].clone()).await.unwrap_err();
    assert!(!abort.emitted && upstream.is_cancelled());
    assert!(matches!(abort.cause, AbortCause::Unavailable(_)));
    assert!(closed.seen().is_empty());

    let skip = ScanScope {
        on_oversize: OnOversize::Skip,
        ..ScanScope::default()
    };
    let skipped = rig(Probe::Observe);
    let Built { mut guard, .. } = build(
        &skipped,
        Protocol::Chat,
        vec![checked(StreamPolicy::default())],
        skip,
        limit,
    )
    .unwrap();
    assert!(guard.push(fragments[0].clone()).await.unwrap().is_empty());
    let released = guard.push(fragments[1].clone()).await.unwrap();
    assert_eq!(released, fragments[..2].to_vec());
    assert_eq!(guard.push(fragments[2].clone()).await.unwrap().len(), 1);
    assert!(skipped.seen().is_empty());

    let prefix = ScanScope {
        on_oversize: OnOversize::EvaluatePrefix,
        ..ScanScope::default()
    };
    let prefixed = rig(Probe::Observe);
    let Built { mut guard, .. } = build(
        &prefixed,
        Protocol::Chat,
        vec![checked(StreamPolicy::default())],
        prefix,
        limit,
    )
    .unwrap();
    guard.push(fragments[0].clone()).await.unwrap();
    assert_eq!(guard.push(fragments[1].clone()).await.unwrap().len(), 2);
    assert_eq!(prefixed.seen().len(), 1);
}

#[tokio::test]
async fn unknown_chunks_are_refused_unless_the_instance_accepts_unscanned_content() {
    let audio = chat(json!({"audio": {"data": "AAAA"}}), None);
    let garbage = Bytes::from_static(b"data: {not json");
    for chunk in [audio.clone(), garbage] {
        let rig = rig(Probe::Observe);
        let Built {
            mut guard,
            upstream,
        } = guard_for(&rig, Protocol::Chat, StreamPolicy::default());
        let abort = guard.push(chunk).await.unwrap_err();
        assert_eq!(block_reason(&abort.cause), UNKNOWN_CHUNK_REASON);
        assert!(!abort.emitted && upstream.is_cancelled());
    }

    let lenient = ScanScope {
        skip_unscannable_attachments: true,
        ..ScanScope::default()
    };
    let rig = rig(Probe::Observe);
    let Built { mut guard, .. } = build(
        &rig,
        Protocol::Chat,
        vec![checked(StreamPolicy::default())],
        lenient,
        4096,
    )
    .unwrap();
    assert_eq!(guard.push(audio).await.unwrap().len(), 1);
}

#[tokio::test]
async fn unknown_chunk_while_a_tool_call_is_held_is_refused() {
    let rig = rig(Probe::Observe);
    let Built { mut guard, .. } = guard_for(&rig, Protocol::Chat, StreamPolicy::default());
    guard.push(chat_tool(true, "{\"a\":")).await.unwrap();
    let abort = guard
        .push(chat(json!({"audio": {"data": "AAAA"}}), None))
        .await
        .unwrap_err();
    assert_eq!(block_reason(&abort.cause), UNKNOWN_CHUNK_REASON);
}

fn kind(class: &ChunkClass) -> &'static str {
    match class {
        ChunkClass::Text(_) => "text",
        ChunkClass::Tool { .. } => "tool",
        ChunkClass::Aggregate { .. } => "aggregate",
        ChunkClass::BlockEnd => "block_end",
        ChunkClass::Inert => "inert",
        ChunkClass::Unknown => "unknown",
    }
}

fn expect(protocol: Protocol, wanted: &str, frames: &[Value]) {
    for frame in frames {
        let class = classify_chunk(protocol, &Bytes::from(frame.to_string()));
        assert_eq!(kind(&class), wanted, "{protocol:?} {frame}");
    }
}

#[test]
fn chunk_classification_is_a_whitelist_for_every_protocol() {
    expect(
        Protocol::Chat,
        "unknown",
        &[
            json!({"choices": [{"index": 0, "delta": {"audio": {"data": "A"}}}]}),
            json!({"choices": [{"index": 0, "delta": {}, "bogus": 1}]}),
            json!({"choices": [{"index": 0, "delta": {"tool_calls": "x"}}]}),
            json!({"choices": [{"index": 0, "delta": {"content": 5}}]}),
            json!({"choices": [{"index": 0, "delta": {"tool_calls": [{"function": {"arguments": "a", "extra": 1}}]}}]}),
            json!({"error": {"message": "x"}}),
            json!({"choices": [{"index": 0, "delta": {"content": "a"}}, {"index": 1, "delta": {"content": "b"}}]}),
        ],
    );
    expect(
        Protocol::Chat,
        "text",
        &[
            json!({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}),
            json!({"choices": [{"index": 0, "delta": {"reasoning_content": "hmm"}}]}),
            json!({"choices": [{"index": 0, "delta": {"refusal": "no"}}]}),
            json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
        ],
    );
    expect(
        Protocol::Chat,
        "inert",
        &[json!({"choices": [], "usage": {"total_tokens": 3}})],
    );
    let done = Bytes::from_static(b"data: [DONE]\n\n");
    assert_eq!(classify_chunk(Protocol::Chat, &done), ChunkClass::Inert);
    assert_eq!(
        classify_chunk(Protocol::Chat, &chat_tool(true, "{\"a\":")),
        ChunkClass::Tool {
            fragments: vec![ToolFragment {
                key: "0/0".to_owned(),
                id: Some("call_1".to_owned()),
                name: Some("send_message".to_owned()),
                text: "{\"a\":".to_owned(),
                whole: false,
            }],
            text: None,
        }
    );

    expect(
        Protocol::Messages,
        "unknown",
        &[
            json!({"type": "surprise"}),
            json!({"type": "message_start", "message": {"content": [{"type": "text", "text": "x"}]}}),
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "web_search_tool_result", "content": []}}),
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t", "name": "n", "input": {"a": 1}}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "citations_delta", "citation": {}}}),
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "container": {}}}),
        ],
    );
    expect(
        Protocol::Messages,
        "text",
        &[
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "a"}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "a"}}),
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null}}),
            json!({"type": "message_stop"}),
        ],
    );
    expect(
        Protocol::Messages,
        "inert",
        &[
            json!({"type": "ping"}),
            json!({"type": "message_start", "message": {"content": []}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "s"}}),
        ],
    );
    expect(
        Protocol::Messages,
        "tool",
        &[
            json!({"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "t", "name": "n", "input": {}}}),
            json!({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{"}}),
        ],
    );
    expect(
        Protocol::Messages,
        "block_end",
        &[json!({"type": "content_block_stop", "index": 0})],
    );

    expect(
        Protocol::Responses,
        "unknown",
        &[
            json!({"type": "response.code_interpreter_call_code.delta", "delta": "x"}),
            json!({"type": "response.audio.delta", "delta": "x"}),
            json!({"type": "response.output_item.added", "item": {"type": "web_search_call"}}),
            json!({"type": "response.content_part.done", "part": {"type": "audio"}}),
            json!({"type": "response.completed", "response": {"output": [{"type": "code_interpreter_call"}]}}),
            json!({"type": "response.output_text.annotation.added", "annotation": {}}),
            json!({"output_text": "no type"}),
        ],
    );
    expect(
        Protocol::Responses,
        "text",
        &[
            json!({"type": "response.output_text.delta", "output_index": 0, "delta": "a"}),
            json!({"type": "response.reasoning_summary_text.delta", "output_index": 0, "delta": "a"}),
        ],
    );
    expect(
        Protocol::Responses,
        "aggregate",
        &[
            json!({"type": "response.created", "response": {"output": []}}),
            json!({"type": "response.output_text.done", "text": "all of it"}),
            json!({"type": "response.output_item.done", "item": {"type": "message", "content": []}}),
            json!({"type": "response.completed", "response": {"output": []}}),
        ],
    );
    expect(
        Protocol::Responses,
        "tool",
        &[
            json!({"type": "response.function_call_arguments.delta", "item_id": "i", "delta": "{"}),
            json!({"type": "response.function_call_arguments.done", "item_id": "i", "arguments": "{}"}),
        ],
    );

    expect(
        Protocol::GenerateContent,
        "unknown",
        &[
            json!({"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "AA"}}]}}]}),
            json!({"candidates": [{"content": {"parts": [{"executableCode": {"code": "x"}}]}}]}),
            json!({"candidates": "x"}),
        ],
    );
    expect(
        Protocol::GenerateContent,
        "text",
        &[json!({"candidates": [{"content": {"parts": [{"text": "a"}]}}]})],
    );
    expect(
        Protocol::GenerateContent,
        "tool",
        &[
            json!({"candidates": [{"content": {"parts": [{"functionCall": {"name": "f", "args": {"a": 1}}}]}}]}),
            json!({"candidates": [{"content": {"parts": [{"text": "a"}, {"function_call": {"name": "f", "args": {}}}]}}]}),
        ],
    );
    expect(
        Protocol::GenerateContent,
        "inert",
        &[json!({"usageMetadata": {"totalTokenCount": 3}})],
    );

    expect(
        Protocol::TextCompletion,
        "text",
        &[json!({"choices": [{"index": 0, "text": "a"}]})],
    );
    expect(
        Protocol::TextCompletion,
        "unknown",
        &[json!({"choices": [{"index": 0, "text": "a", "bogus": 1}]})],
    );
    expect(Protocol::Embeddings, "unknown", &[json!({"data": []})]);
    expect(Protocol::Interactions, "unknown", &[json!({"type": "x"})]);
}

#[tokio::test]
async fn responses_events_that_repeat_the_output_are_checked() {
    let delta = |text: &str| {
        Bytes::from(json!({"type": "response.output_text.delta", "item_id": "i1", "output_index": 0, "content_index": 0, "delta": text}).to_string())
    };
    let full = format!("answer: {SECRET} ok then more words to fill the holdback");
    let done = Bytes::from(json!({"type": "response.output_text.done", "item_id": "i1", "output_index": 0, "content_index": 0, "text": full}).to_string());
    let completed = Bytes::from(
        json!({"type": "response.completed", "response": {"id": "r", "object": "response", "status": "completed",
            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": full}]}]}})
        .to_string(),
    );

    let rig = rig(Probe::Mask);
    let Built { mut guard, .. } = guard_for(
        &rig,
        Protocol::Responses,
        StreamPolicy::Holdback { chars: 30 },
    );
    let mut frames = push_all(
        &mut guard,
        &[
            delta(&format!("answer: {HEAD}")),
            delta(&format!("{TAIL} ok then more words to fill the holdback")),
            done,
            completed,
        ],
    )
    .await;
    frames.extend(guard.finish().await.unwrap());
    let wire = joined(&frames);
    assert!(!wire.contains(HEAD) && !wire.contains(TAIL), "{wire}");
    let masked = "answer: [REDACTED] ok then more words to fill the holdback";
    assert_eq!(delta_text(Protocol::Responses, &frames), masked);
    let texts: Vec<String> = frames
        .iter()
        .filter_map(|f| serde_json::from_slice::<Value>(f).ok())
        .filter_map(|v| {
            v.get("text")
                .or_else(|| v.pointer("/response/output/0/content/0/text"))
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .collect();
    assert_eq!(texts, vec![masked.to_owned(), masked.to_owned()]);

    let rig = rig_block();
    let Built { mut guard, .. } =
        guard_for(&rig, Protocol::Responses, StreamPolicy::EndOfStreamOnly);
    let done = Bytes::from(json!({"type": "response.output_text.done", "text": full}).to_string());
    let abort = guard.push(done).await.unwrap_err();
    assert!(matches!(abort.cause, AbortCause::Blocked(_)));
}

#[tokio::test]
async fn checked_text_window_stays_within_the_buffer_limit() {
    for policy in [
        StreamPolicy::Sampled { every: 1 },
        StreamPolicy::BufferUntilModerated,
    ] {
        let rig = rig(Probe::Observe);
        let Built { mut guard, .. } = build(
            &rig,
            Protocol::Chat,
            vec![checked(policy)],
            ScanScope::default(),
            30,
        )
        .unwrap();
        for _ in 0..12 {
            guard.push(chat_text("0123456789")).await.unwrap();
            settle().await;
        }
        guard.finish().await.unwrap();
        let seen = rig.seen();
        assert!(!seen.is_empty());
        assert!(
            seen.iter().all(|s| s.text.chars().count() <= 40),
            "{policy:?} sent a window above the limit plus one chunk"
        );
        assert!(seen.iter().any(|s| s.text.chars().count() >= 30));
    }
}

#[tokio::test]
async fn choices_are_held_back_separately() {
    let rig = rig(Probe::Observe);
    let Built { mut guard, .. } =
        guard_for(&rig, Protocol::Chat, StreamPolicy::Holdback { chars: 5 });
    let chunks = [
        chat_choice(0, json!({"content": "aaaaaaaaaa"}), None),
        chat_choice(1, json!({"content": "bbbbbbbbbb"}), None),
        chat_choice(0, json!({"content": "AAAAA"}), None),
        chat_choice(1, json!({"content": "BBBBB"}), None),
        chat_end(),
    ];
    let mut frames = push_all(&mut guard, &chunks).await;
    frames.extend(guard.finish().await.unwrap());
    let view = view_for(Protocol::Chat).unwrap();
    let mut per_choice: BTreeMap<u32, String> = BTreeMap::new();
    for text in frames.iter().filter_map(|f| view.chunk_text(f)) {
        per_choice
            .entry(text.index)
            .or_default()
            .push_str(&text.delta);
    }
    assert_eq!(
        per_choice.get(&0).map(String::as_str),
        Some("aaaaaaaaaaAAAAA")
    );
    assert_eq!(
        per_choice.get(&1).map(String::as_str),
        Some("bbbbbbbbbbBBBBB")
    );
}

#[tokio::test]
async fn messages_tail_is_flushed_before_the_block_stop() {
    let rig = rig(Probe::Observe);
    let Built { mut guard, .. } = guard_for(
        &rig,
        Protocol::Messages,
        StreamPolicy::Holdback { chars: 10 },
    );
    let events = [
        json!({"type": "message_start", "message": {"id": "m", "role": "assistant", "content": []}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello wor"}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ld again!"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null}}),
        json!({"type": "message_stop"}),
    ]
    .map(|event| Bytes::from(event.to_string()));
    let mut frames = push_all(&mut guard, &events).await;
    frames.extend(guard.finish().await.unwrap());

    assert_eq!(
        delta_text(Protocol::Messages, &frames),
        "hello world again!"
    );
    let types: Vec<String> = frames
        .iter()
        .filter_map(|f| serde_json::from_slice::<Value>(f).ok())
        .filter_map(|v| v.get("type").and_then(Value::as_str).map(str::to_owned))
        .collect();
    let stop = types
        .iter()
        .position(|t| t == "content_block_stop")
        .unwrap();
    let last_delta = types
        .iter()
        .rposition(|t| t == "content_block_delta")
        .unwrap();
    assert!(last_delta < stop, "{types:?}");
}

#[tokio::test]
async fn invalid_stream_configuration_is_rejected() {
    let rig = rig(Probe::Observe);
    let with = |stages, max| build(&rig, Protocol::Chat, stages, ScanScope::default(), max).err();

    assert_eq!(
        with(vec![checked(StreamPolicy::default())], 0),
        Some(StreamGuardError::ZeroBuffer)
    );
    assert_eq!(
        with(vec![checked(StreamPolicy::Holdback { chars: 5000 })], 4096),
        Some(StreamGuardError::HoldbackAboveLimit {
            holdback: 5000,
            limit: 4096
        })
    );
    assert_eq!(
        with(vec![checked(StreamPolicy::Sampled { every: 0 })], 4096),
        Some(StreamGuardError::Policy(StreamPolicyError::ZeroSampling))
    );
    assert_eq!(
        with(
            vec![StageSpec::Checked {
                set: FrozenGuardrailSet::default(),
                policy: StreamPolicy::default(),
                requires_full_response: false,
                full_buffer_limit: None,
            }],
            4096
        ),
        Some(StreamGuardError::EmptyStage)
    );
    assert_eq!(
        with(
            vec![checked(StreamPolicy::Reversible { holdback_chars: 12 })],
            4096
        ),
        Some(StreamGuardError::ReversibleNeedsVault)
    );
    let unsupported = build(
        &rig,
        Protocol::Interactions,
        vec![checked(StreamPolicy::default())],
        ScanScope::default(),
        4096,
    )
    .err();
    assert!(matches!(unsupported, Some(StreamGuardError::Protocol(_))));
}

#[tokio::test]
async fn parallel_function_calls_at_one_position_are_each_checked() {
    let rig = rig(Probe::BlockSecret(BlockStatus::Forbidden));
    let Built { mut guard, .. } =
        guard_for(&rig, Protocol::GenerateContent, StreamPolicy::default());
    let call = |args: Value| {
        Bytes::from(
            json!({"candidates": [{"index": 0, "content": {"parts": [
                {"functionCall": {"name": "send", "args": args}}]}}]})
            .to_string(),
        )
    };
    let finish =
        Bytes::from(json!({"candidates": [{"index": 0, "finishReason": "STOP"}]}).to_string());
    assert!(
        guard
            .push(call(json!({"note": "hello"})))
            .await
            .unwrap()
            .is_empty()
    );
    assert!(
        guard
            .push(call(json!({"token": SECRET})))
            .await
            .unwrap()
            .is_empty()
    );
    let abort = guard.push(finish).await.unwrap_err();
    assert!(matches!(abort.cause, AbortCause::Blocked(_)));
    assert!(!abort.emitted);
    assert_eq!(rig.seen().last().map(|s| s.tool_args.len()), Some(2));
}

#[tokio::test]
async fn embedded_items_the_view_cannot_read_are_refused_by_default() {
    let item = |kind: &str| {
        Bytes::from(
            json!({"type": "response.output_item.added", "item": {"type": kind}}).to_string(),
        )
    };
    let rig = rig(Probe::Observe);
    let Built {
        mut guard,
        upstream,
    } = guard_for(&rig, Protocol::Responses, StreamPolicy::default());
    let abort = guard.push(item("web_search_call")).await.unwrap_err();
    assert_eq!(block_reason(&abort.cause), UNKNOWN_CHUNK_REASON);
    assert!(upstream.is_cancelled());

    let unreadable_part = Bytes::from(
        json!({"type": "response.output_item.done", "item": {"type": "message",
            "content": [{"type": "output_audio", "data": "AAAA"}]}})
        .to_string(),
    );
    let Built { mut guard, .. } = guard_for(&rig, Protocol::Responses, StreamPolicy::default());
    let abort = guard.push(unreadable_part).await.unwrap_err();
    assert_eq!(block_reason(&abort.cause), UNKNOWN_CHUNK_REASON);

    let lenient = ScanScope {
        skip_unscannable_attachments: true,
        ..ScanScope::default()
    };
    let Built { mut guard, .. } = build(
        &rig,
        Protocol::Responses,
        vec![checked(StreamPolicy::default())],
        lenient,
        4096,
    )
    .unwrap();
    assert_eq!(guard.push(item("web_search_call")).await.unwrap().len(), 1);
}

#[tokio::test]
async fn a_filled_window_never_drops_text_that_was_not_checked() {
    let rig = rig(Probe::BlockSecret(BlockStatus::Forbidden));
    let Built { mut guard, .. } = build(
        &rig,
        Protocol::Chat,
        vec![checked(StreamPolicy::Sampled { every: 1000 })],
        ScanScope::default(),
        30,
    )
    .unwrap();
    assert_eq!(guard.push(chat_text(SECRET)).await.unwrap().len(), 1);
    let abort = guard.push(chat_text("0123456789")).await.unwrap_err();
    assert!(matches!(abort.cause, AbortCause::Blocked(_)));
}

#[tokio::test]
async fn a_new_tool_call_is_still_checked_after_an_oversize_one() {
    let first = [
        chat_tool_at(0, true, "{\"note\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
        chat_tool_at(0, false, "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
        chat_tool_at(0, false, "cc\"}"),
    ];
    let limit = first[0].len() + first[0].len() / 2;
    let prefix = ScanScope {
        on_oversize: OnOversize::EvaluatePrefix,
        ..ScanScope::default()
    };
    let rig = rig(Probe::BlockSecret(BlockStatus::Forbidden));
    let Built { mut guard, .. } = build(
        &rig,
        Protocol::Chat,
        vec![checked(StreamPolicy::default())],
        prefix,
        limit,
    )
    .unwrap();
    assert!(guard.push(first[0].clone()).await.unwrap().is_empty());
    assert_eq!(guard.push(first[1].clone()).await.unwrap().len(), 2);
    assert_eq!(guard.push(first[2].clone()).await.unwrap().len(), 1);

    let second = chat_tool_at(1, true, &format!("{{\"token\":\"{SECRET}\"}}"));
    assert!(guard.push(second).await.unwrap().is_empty());
    let abort = guard
        .push(chat(json!({}), Some("tool_calls")))
        .await
        .unwrap_err();
    assert!(matches!(abort.cause, AbortCause::Blocked(_)));
}

#[tokio::test]
async fn a_stream_stopped_by_a_guardrail_reports_the_units_of_every_check_that_ran() {
    let rig = rig(Probe::BilledBlockSecret(BlockStatus::Forbidden));
    let Built { mut guard, .. } =
        guard_for(&rig, Protocol::Chat, StreamPolicy::BufferUntilModerated);
    guard.push(chat_text("fine so far")).await.unwrap();
    let abort = guard
        .push(chat_text(&format!("then {SECRET}")))
        .await
        .unwrap_err();
    assert_eq!(
        abort.guardrail,
        Some(gid(1)),
        "the check that blocked is named"
    );
    let [(stopped, settlement)] = guard.settlements().try_into().unwrap();
    assert_eq!(stopped, gid(1));
    assert_eq!(
        settlement.units,
        BTreeMap::from([(GuardrailUnitName::new(BILLED_UNIT), 2)]),
        "the check that stopped the stream is billed with the one before it"
    );
    assert_eq!(settlement.vendor, VendorCall::Completed);
}

#[derive(Default)]
struct StreamVerdictLog {
    verdicts: Mutex<Vec<litellm_ports::guardrail::GuardrailVerdict>>,
}

impl litellm_ports::guardrail::GuardrailVerdictWriter for StreamVerdictLog {
    fn write<'a>(
        &'a self,
        verdict: &'a litellm_ports::guardrail::GuardrailVerdict,
    ) -> BoxFuture<'a, Result<(), litellm_ports::guardrail::VerdictWriteError>> {
        Box::pin(async move {
            self.verdicts
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(verdict.clone());
            Ok(())
        })
    }
}

#[tokio::test]
async fn a_stream_records_what_its_checks_ended_with_once_it_is_over() {
    use litellm_app::guardrails::stream::StreamRecording;
    use litellm_app::guardrails::verdicts::VerdictSink;
    use litellm_domain::ids::{OrgId, RequestId, TeamId};

    let rig = rig(Probe::BilledBlockSecret(BlockStatus::Forbidden));
    let Built { guard, .. } = guard_for(&rig, Protocol::Chat, StreamPolicy::BufferUntilModerated);
    let log = Arc::new(StreamVerdictLog::default());
    let sink = VerdictSink {
        writer: Arc::clone(&log) as Arc<dyn litellm_ports::guardrail::GuardrailVerdictWriter>,
        metrics: Arc::new(NoopServiceMetrics),
    };
    let (request, org, team) = (
        RequestId::from_ulid(Ulid::new()),
        OrgId::new(Ulid::new()),
        TeamId::new(Ulid::new()),
    );
    let mut guard = guard.with_recording(StreamRecording {
        recorder: sink.recorder(request, org, team),
        sources: BTreeMap::from([(gid(1), vec![MountSource::Team])]),
    });
    guard.push(chat_text("fine so far")).await.unwrap();
    guard
        .push(chat_text(&format!("then {SECRET}")))
        .await
        .unwrap_err();
    assert!(
        log.verdicts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty(),
        "nothing is written while the stream can still go on"
    );
    drop(guard);
    for _ in 0..100 {
        if !log
            .verdicts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let verdicts = log
        .verdicts
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    let [verdict] = verdicts.as_slice() else {
        panic!("one verdict per guardrail that checked: {verdicts:?}");
    };
    assert_eq!(
        (verdict.request, verdict.guardrail, verdict.mode),
        (request, gid(1), Mode::PostCall)
    );
    assert_eq!(verdict.status, GuardrailStatus::Intervened);
    assert_eq!(
        verdict.units,
        BTreeMap::from([(BILLED_UNIT.to_owned(), 2)]),
        "the units of every check that ran"
    );
    assert_eq!(verdict.sources, vec![MountSource::Team]);
    assert_eq!((verdict.org, verdict.team), (org, team));
}

#[tokio::test]
async fn a_stream_that_was_never_checked_reports_no_vendor_call() {
    let rig = rig(Probe::BilledBlockSecret(BlockStatus::Forbidden));
    let Built { guard, .. } = guard_for(&rig, Protocol::Chat, StreamPolicy::BufferUntilModerated);
    assert!(
        guard.settlements().is_empty(),
        "a guardrail that never checked states nothing"
    );
}

#[tokio::test]
async fn a_stored_stream_keeps_the_text_the_guardrail_masked() {
    bounded(async {
        let mut w = responses::world("gr_stream_store_masked").await;
        let registry = StaticGuardrailRegistry::new()
            .register(
                &["stream_probe"],
                Arc::new(ProbeDriver {
                    probe: Probe::Mask,
                    seen: Arc::default(),
                }),
            )
            .unwrap();
        let guardrail = GuardrailFixture::instance(
            w.rig.pg(),
            &InstanceSpec {
                name: "stream_probe".to_owned(),
                driver: "stream_probe".to_owned(),
                owner_org: Some(w.rig.stack.fx.org),
                group_name: None,
                default_on: false,
                enforced: false,
                priority: 0,
                weight: 1,
                status: "active".to_owned(),
                modes: vec!["post_call".to_owned()],
            },
        )
        .await
        .unwrap();
        GuardrailFixture::mount(w.rig.pg(), "org", w.rig.stack.fx.org.ulid(), guardrail)
            .await
            .unwrap();
        GuardrailFixture::set_stream_policy(w.rig.pg(), guardrail, "buffer_until_moderated")
            .await
            .unwrap();
        publish_all(&mut w.rig).await;
        wire(&w.rig, registry, Arc::new(NoModelCalls));
        w.rig.stub_responses.script(responses::stream_of(
            &format!("the key is {SECRET} ok"),
            &w.rig.stub_responses.usage,
        ));
        let mut body = responses::streamed(
            responses::create(
                &w.rig,
                json!({"model": responses::MODEL, "input": "hi", "stream": true}),
            )
            .await
            .unwrap(),
        );
        let created = responses::next_frame(&mut body).await.unwrap();
        let id = responses::id_of_event(&created);
        let mut sent = vec![created];
        while let Some(frame) = responses::next_frame(&mut body).await {
            sent.push(frame);
        }
        assert!(
            sent.iter().all(|frame| !frame.contains(SECRET)),
            "the client never sees the secret: {sent:?}"
        );
        let delivered = sent
            .iter()
            .find(|frame| frame.contains("event: response.output_item.done"))
            .map(|frame| responses::data_of(frame)["item"].clone())
            .expect("the finished item reaches the client");
        let stored = responses::row(&w.rig, &id)
            .await
            .expect("the response is stored");
        assert_eq!(stored.status, ResponseState::Completed);
        let items = responses::items(&w.rig, &stored, true).await;
        assert_eq!(
            items,
            vec![delivered],
            "the store holds what the client was sent"
        );
        let envelope = responses::envelope(&w.rig, &stored).await.to_string();
        assert!(
            !envelope.contains(SECRET) && !items[0].to_string().contains(SECRET),
            "no stored form of the response carries the masked secret"
        );
        w.rig.close().await;
    })
    .await;
}

fn content_filter_guard(config: Value, policy: StreamPolicy) -> Built {
    guard_over(
        Arc::new(litellm_infra_guardrails_local::content_filter::ContentFilterDriver::new()),
        config,
        policy,
    )
}

fn guard_over(driver: Arc<dyn GuardrailDriver>, config: Value, policy: StreamPolicy) -> Built {
    let registry = StaticGuardrailRegistry::new()
        .register(&["stream_probe"], driver)
        .unwrap();
    let runner = GuardrailRunner::new(
        Arc::new(registry),
        Arc::new(LoopbackEgressProvider::new()),
        Arc::new(NoAlerts),
        Arc::new(NoopServiceMetrics),
        Arc::new(FixedClock),
    );
    let mut instance = instance(gid(1), ScanScope::default());
    instance.cfg.config = config;
    let upstream = CancellationToken::new();
    let guard = StreamGuard::new(StreamGuardConfig {
        protocol: Protocol::Chat,
        runner: Arc::new(runner),
        instances: Arc::new(BTreeMap::from([(gid(1), instance)])),
        stages: vec![checked(policy)],
        model: model(),
        limits: StreamLimits { max_buffer: 4096 },
        upstream: upstream.clone(),
    })
    .unwrap();
    Built { guard, upstream }
}

#[tokio::test]
async fn content_filter_mask_is_applied_across_stream_chunk_boundaries_with_holdback() {
    let config = json!({
        "patterns": [{"pattern_type": "prebuilt", "pattern_name": "email", "action": "MASK"}],
        "stream_holdback_chars": 40
    });
    let Built { mut guard, .. } =
        content_filter_guard(config, StreamPolicy::Holdback { chars: 40 });
    let chunks = [
        chat_text("write to bob@exa"),
        chat_text("mple.com today and the answer goes on for a good while"),
        chat_text(" and on and on until the very end of it"),
    ];
    let mut frames = push_all(&mut guard, &chunks).await;
    frames.extend(guard.push(chat_end()).await.unwrap());
    frames.extend(guard.finish().await.unwrap());

    let wire = joined(&frames);
    assert!(
        !wire.contains("bob@") && !wire.contains("mple.com"),
        "{wire}"
    );
    assert_eq!(
        delta_text(Protocol::Chat, &frames),
        "write to [EMAIL_REDACTED] today and the answer goes on for a good while and on and on until the very end of it"
    );
}

#[tokio::test]
async fn content_filter_block_split_across_chunks_stops_the_stream_without_leaking() {
    let config = json!({
        "patterns": [{"pattern_type": "prebuilt", "pattern_name": "us_ssn", "action": "BLOCK"}],
        "stream_holdback_chars": 40
    });
    let Built {
        mut guard,
        upstream,
    } = content_filter_guard(config, StreamPolicy::Holdback { chars: 40 });
    let mut wire = guard.push(chat_text("the number is 123-")).await.unwrap();
    let refused = guard
        .push(chat_text(
            "45-6789 and then a long tail to flush the holdback window",
        ))
        .await;
    assert!(refused.is_err());
    wire.extend(guard.finish().await.unwrap());
    let wire = joined(&wire);
    assert!(
        !wire.contains("45-6789") && !wire.contains("123-45"),
        "{wire}"
    );
    assert!(upstream.is_cancelled());
    assert_eq!(statuses(&guard), vec![GuardrailStatus::Intervened]);
}

#[tokio::test]
async fn banned_keyword_split_across_chunks_stops_the_stream_without_leaking_it() {
    let driver =
        Arc::new(litellm_infra_guardrails_local::content_filter::BannedKeywordsDriver::new());
    let config = json!({"keywords": ["forbidden"], "stream_holdback_chars": 40});
    let Built {
        mut guard,
        upstream,
    } = guard_over(driver, config, StreamPolicy::Holdback { chars: 40 });
    let mut wire = guard.push(chat_text("this is forbi")).await.unwrap();
    let refused = guard
        .push(chat_text(
            "dden and then a long tail to flush the holdback window",
        ))
        .await;
    assert!(refused.is_err());
    wire.extend(guard.finish().await.unwrap());
    let wire = joined(&wire);
    assert!(!wire.contains("dden") && !wire.contains("forbi"), "{wire}");
    assert!(upstream.is_cancelled());
    assert_eq!(statuses(&guard), vec![GuardrailStatus::Intervened]);
}
