use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_app::guardrails::plugin::{
    BLOCKED_CODE, GuardrailPlugin, GuardrailPluginSpec, GuardrailReport, REPORT_FIELD, plugin_id,
};
use litellm_app::guardrails::runner::{GuardrailInstance, GuardrailRunner, RequestModels};
use litellm_app::guardrails::view::{ChunkText, GuardrailView, view_for};
use litellm_app::plugins::{
    DuringScope, FailureMode, Hook, PluginBinding, PluginChain, PluginMode, PluginRejection,
    PreCallEffect,
};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::{DriverFailure, FailurePolicy, OnFail};
use litellm_domain::guardrails::input::{Direction, GuardrailInput, RequestFacts, ScanScope};
use litellm_domain::guardrails::mounts::{FrozenMember, MountSource};
use litellm_domain::guardrails::verdict::{
    AppliedEdits, BlockPresentation, BlockStatus, Blocked, EditError, GuardrailEdits, TextEdit,
    Verdict,
};
use litellm_domain::ids::{ApiKeyId, GuardrailId, ModelGroupId, OrgId, TeamId};
use litellm_domain::integrations::IntegrationScope;
use litellm_infra_guardrails_core::StaticGuardrailRegistry;
use litellm_ports::alerting::{AlertWriteError, OpsAlert, OpsAlertWriter};
use litellm_ports::clock::Clock;
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ModelCallError,
    ModelCallReply, ModelCallRequest, ModelCaller, ResolvedGuardrail, Unmetered,
};
use litellm_ports::integration::ConfigError;
use litellm_ports::plugin::{
    CallContextView, HookSet, Plugin, PluginOutcome, PluginResult, PrincipalSummary, RejectDetail,
    ResponseView, VendorCall,
};
use litellm_ports::provider::Protocol;
use litellm_ports::telemetry::NoopServiceMetrics;
use litellm_test_suite::fake_guardrail_vendor::LoopbackEgressProvider;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

const SECRET: &str = "secret-token";

fn gid(n: u64) -> GuardrailId {
    GuardrailId::new(Ulid::from_parts(n, u128::from(n)))
}

fn model() -> ModelGroupId {
    ModelGroupId::new(Ulid::from_parts(1, 1))
}

#[derive(Clone)]
enum Behavior {
    Allow,
    Block(BlockStatus),
    BlockAfter(Duration),
    Mask,
    Unreachable,
    Route(ModelGroupId),
    /// Allows the request and blocks the response.
    BlockResponse,
}

struct ProbeDriver {
    behavior: Behavior,
    calls: Arc<AtomicUsize>,
}

impl GuardrailDriver for ProbeDriver {
    fn name(&self) -> &'static str {
        "plugin_probe"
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
            self.calls.fetch_add(1, Ordering::SeqCst);
            let blocked = |status: BlockStatus| {
                Verdict::Block(Blocked {
                    guardrail: "plugin_probe".to_owned(),
                    reason: "policy".to_owned(),
                    categories: Vec::new(),
                    detection: None,
                    presentation: BlockPresentation::Error { status },
                })
            };
            match &self.behavior {
                Behavior::Allow => Ok(Verdict::Allow),
                Behavior::Block(status) => Ok(blocked(*status)),
                Behavior::BlockAfter(delay) => {
                    tokio::time::sleep(*delay).await;
                    Ok(blocked(BlockStatus::BadRequest))
                }
                Behavior::Unreachable => Err(DriverFailure::Unreachable),
                Behavior::Route(group) => Ok(Verdict::Route(*group)),
                Behavior::BlockResponse if cx.mode == Mode::PostCall => {
                    Ok(blocked(BlockStatus::BadRequest))
                }
                Behavior::BlockResponse => Ok(Verdict::Allow),
                Behavior::Mask => {
                    let texts: Vec<TextEdit> = cx
                        .input
                        .texts
                        .iter()
                        .filter(|t| t.text.contains(SECRET))
                        .map(|t| TextEdit {
                            path: t.path.clone(),
                            span: None,
                            replacement: t.text.replace(SECRET, "[REDACTED]"),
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

fn runner(behavior: Behavior) -> (Arc<GuardrailRunner>, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let driver: Arc<dyn GuardrailDriver> = Arc::new(ProbeDriver {
        behavior,
        calls: Arc::clone(&calls),
    });
    let registry = StaticGuardrailRegistry::new()
        .register(&["plugin_probe"], driver)
        .unwrap();
    let runner = GuardrailRunner::new(
        Arc::new(registry),
        Arc::new(LoopbackEgressProvider::new()),
        Arc::new(NoAlerts),
        Arc::new(NoopServiceMetrics),
        Arc::new(FixedClock),
    );
    (Arc::new(runner), calls)
}

fn spec(modes: &[Mode], failure: FailurePolicy, protocol: Protocol) -> GuardrailPluginSpec {
    GuardrailPluginSpec {
        name: "pii".to_owned(),
        member: FrozenMember {
            guardrail: gid(1),
            sources: vec![MountSource::Org],
            priority: 0,
            run_in_parallel: false,
            scan_raw_request: false,
        },
        instance: GuardrailInstance {
            cfg: ResolvedGuardrail {
                id: gid(1),
                driver: "plugin_probe".to_owned(),
                config: json!({}),
                secrets: BTreeMap::new(),
            },
            scope: IntegrationScope::Global,
            endpoint: None,
            credential: None,
            failure,
            scan: ScanScope::default(),
            models: RequestModels(Arc::new(NoModels)),
            request: RequestFacts::default(),
            vault: litellm_ports::guardrail::PiiVault::default(),
        },
        modes: modes.iter().copied().collect::<BTreeSet<_>>(),
        protocol,
        model: model(),
        streaming: false,
        pre_attached: false,
        metered: false,
    }
}

struct Built {
    plugin: Arc<GuardrailPlugin>,
    calls: Arc<AtomicUsize>,
}

fn build(behavior: Behavior, modes: &[Mode], failure: FailurePolicy) -> Built {
    let (runner, calls) = runner(behavior);
    let plugin = GuardrailPlugin::new(runner, spec(modes, failure, Protocol::Chat)).unwrap();
    Built {
        plugin: Arc::new(plugin),
        calls,
    }
}

fn chain_of(built: &Built, mode: PluginMode) -> PluginChain {
    PluginChain::new(vec![built.plugin.binding(mode)], false).unwrap()
}

fn context() -> CallContextView {
    CallContextView {
        principal: PrincipalSummary {
            key_id: ApiKeyId::new(Ulid::from_parts(1, 1)),
            team_id: Some(TeamId::new(Ulid::from_parts(1, 2))),
            org_id: Some(OrgId::new(Ulid::from_parts(1, 3))),
        },
        group: "gpt-group".to_owned(),
        model: "gpt-4o".to_owned(),
        tags: vec!["prod".to_owned()],
        request: json!({
            "model": "gpt-group",
            "messages": [{ "role": "user", "content": format!("my {SECRET} here") }],
        }),
    }
}

fn answer(text: &str) -> ResponseView {
    ResponseView {
        status: 200,
        body: json!({
            "choices": [{ "index": 0, "message": { "role": "assistant", "content": text } }],
        }),
    }
}

fn rejection(result: Result<(), PluginRejection>) -> (u16, String, Option<RejectDetail>) {
    match result {
        Err(PluginRejection::Rejected {
            status,
            code,
            detail,
            ..
        }) => (status, code, detail),
        other => panic!("expected a rejection, got {other:?}"),
    }
}

#[tokio::test]
async fn during_call_runs_once_per_request_across_attempts() {
    let built = build(
        Behavior::Allow,
        &[Mode::DuringCall],
        FailurePolicy::default(),
    );
    let chain = chain_of(&built, PluginMode::Blocking);
    let ctx = Arc::new(context());
    for _ in 0..3 {
        chain.during_call(Arc::clone(&ctx), CancellationToken::new());
        chain.await_during().await.unwrap();
    }
    assert_eq!(built.calls.load(Ordering::SeqCst), 1);
    assert_eq!(built.plugin.results().len(), 1);
}

#[tokio::test]
async fn blocking_during_reject_cancels_current_upstream_and_blocks_later_attempts() {
    let built = build(
        Behavior::BlockAfter(Duration::from_millis(150)),
        &[Mode::DuringCall],
        FailurePolicy::default(),
    );
    let chain = chain_of(&built, PluginMode::Blocking);
    let ctx = Arc::new(context());
    let first = CancellationToken::new();
    let second = CancellationToken::new();
    chain.during_call(Arc::clone(&ctx), first.clone());
    chain.during_call(Arc::clone(&ctx), second.clone());
    let (status, code, detail) = rejection(chain.await_during().await);
    assert_eq!((status, code.as_str()), (400, BLOCKED_CODE));
    assert!(matches!(detail, Some(RejectDetail::GuardrailBlocked(_))));
    assert!(
        second.is_cancelled(),
        "the attempt running at the verdict is cancelled"
    );

    let third = CancellationToken::new();
    chain.during_call(Arc::clone(&ctx), third.clone());
    assert!(third.is_cancelled(), "a later attempt is refused at once");
    rejection(chain.await_during().await);
    assert_eq!(built.calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn monitoring_during_never_blocks_output() {
    let built = build(
        Behavior::Block(BlockStatus::BadRequest),
        &[Mode::DuringCall],
        FailurePolicy::default(),
    );
    let chain = chain_of(&built, PluginMode::Monitoring);
    let upstream = CancellationToken::new();
    chain.during_call(Arc::new(context()), upstream.clone());
    chain.await_during().await.unwrap();
    assert!(!upstream.is_cancelled());
    assert_eq!(built.calls.load(Ordering::SeqCst), 1);
}

struct Counting(Arc<AtomicUsize>);

impl Plugin for Counting {
    fn id(&self) -> &str {
        "counting"
    }

    fn hooks(&self) -> HookSet {
        HookSet {
            during_call: true,
            ..HookSet::default()
        }
    }

    fn during_call<'a>(&'a self, _ctx: &'a CallContextView) -> BoxFuture<'a, PluginResult> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Ok(PluginOutcome::CONTINUE) })
    }
}

#[tokio::test]
async fn non_guardrail_plugins_keep_per_attempt_semantics() {
    let count = Arc::new(AtomicUsize::new(0));
    let binding = PluginBinding {
        plugin: Arc::new(Counting(Arc::clone(&count))),
        failure_mode: FailureMode::FailClosed,
        timeout: Duration::from_secs(5),
        mode: PluginMode::Blocking,
        requires_full_response: false,
        full_buffer_limit: None,
        during: DuringScope::default(),
    };
    assert_eq!(binding.during, DuringScope::PerAttempt);
    let chain = PluginChain::new(vec![binding], false).unwrap();
    let ctx = Arc::new(context());
    for _ in 0..2 {
        chain.during_call(Arc::clone(&ctx), CancellationToken::new());
        chain.await_during().await.unwrap();
    }
    assert_eq!(count.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn a_pre_call_block_carries_the_typed_detail() {
    let built = build(
        Behavior::Block(BlockStatus::Forbidden),
        &[Mode::PreCall],
        FailurePolicy::default(),
    );
    let chain = chain_of(&built, PluginMode::Blocking);
    let (status, code, detail) = rejection(chain.pre_call(&mut context()).await.map(|_| ()));
    assert_eq!((status, code.as_str()), (403, BLOCKED_CODE));
    let Some(RejectDetail::GuardrailBlocked(blocked)) = detail else {
        panic!("a block has a typed detail");
    };
    assert_eq!(blocked.guardrail.name, "pii");
    assert_eq!(blocked.guardrail.id, gid(1));
    assert_eq!(blocked.guardrail.mode, Mode::PreCall);
    assert_eq!(blocked.public_reason(), "policy");
}

#[tokio::test]
async fn a_pre_call_edit_is_written_back_to_the_inspected_position_only() {
    let built = build(Behavior::Mask, &[Mode::PreCall], FailurePolicy::default());
    let chain = chain_of(&built, PluginMode::Blocking);
    let mut ctx = context();
    let effect = chain.pre_call(&mut ctx).await.unwrap();
    assert_eq!(effect, PreCallEffect::RequestModified);
    assert_eq!(
        ctx.request["messages"][0]["content"],
        Value::String("my [REDACTED] here".to_owned())
    );
    assert_eq!(ctx.request["model"], "gpt-group");
    assert_eq!(ctx.request["messages"][0]["role"], "user");
}

#[tokio::test]
async fn an_unavailable_guardrail_refuses_when_closed_and_passes_when_open() {
    let closed = build(
        Behavior::Unreachable,
        &[Mode::PreCall],
        FailurePolicy::default(),
    );
    let chain = chain_of(&closed, PluginMode::Blocking);
    let (status, code, detail) = rejection(chain.pre_call(&mut context()).await.map(|_| ()));
    assert_eq!((status, code.as_str()), (503, "guardrail_unavailable"));
    assert!(matches!(
        detail,
        Some(RejectDetail::GuardrailUnavailable(ref unavailable)) if unavailable.guardrail == gid(1)
    ));

    let open = FailurePolicy::new(OnFail::Open, OnFail::Open, Duration::from_secs(2), 0).unwrap();
    let permissive = build(Behavior::Unreachable, &[Mode::PreCall], open);
    let chain = chain_of(&permissive, PluginMode::Blocking);
    assert_eq!(
        chain.pre_call(&mut context()).await.unwrap(),
        PreCallEffect::Unchanged
    );
}

#[tokio::test]
async fn post_call_checks_the_response_and_rewrites_or_refuses_it() {
    let masking = build(Behavior::Mask, &[Mode::PostCall], FailurePolicy::default());
    let chain = chain_of(&masking, PluginMode::Blocking);
    let out = chain
        .post_call(&context(), answer(&format!("the {SECRET} is out")))
        .await
        .unwrap();
    assert_eq!(
        out.body["choices"][0]["message"]["content"],
        Value::String("the [REDACTED] is out".to_owned())
    );

    let blocking = build(
        Behavior::Block(BlockStatus::Unprocessable),
        &[Mode::PostCall],
        FailurePolicy::default(),
    );
    let chain = chain_of(&blocking, PluginMode::Blocking);
    let (status, _, detail) = rejection(
        chain
            .post_call(&context(), answer("fine"))
            .await
            .map(|_| ()),
    );
    assert_eq!(status, 422);
    assert!(
        matches!(detail, Some(RejectDetail::GuardrailBlocked(b)) if b.guardrail.mode == Mode::PostCall)
    );
}

#[tokio::test]
async fn the_hooks_follow_the_instance_modes_and_a_route_verdict_is_kept_for_the_pipeline() {
    let target = ModelGroupId::new(Ulid::from_parts(9, 9));
    let built = build(
        Behavior::Route(target),
        &[Mode::PreCall],
        FailurePolicy::default(),
    );
    let hooks = built.plugin.hooks();
    assert!(hooks.pre_call && !hooks.during_call && !hooks.post_call && !hooks.on_stream_chunk);
    let chain = chain_of(&built, PluginMode::Blocking);
    assert_eq!(
        chain.pre_call(&mut context()).await.unwrap(),
        PreCallEffect::Unchanged
    );
    assert_eq!(built.plugin.route(), Some(target));
}

#[test]
fn a_protocol_without_a_view_is_refused_at_construction() {
    let (runner, _) = runner(Behavior::Allow);
    let refused = GuardrailPlugin::new(
        runner,
        spec(&[Mode::PreCall], FailurePolicy::default(), Protocol::A2a),
    );
    assert!(refused.is_err());
}

/// A chat view whose edits can never be written back.
struct RefusingView;

impl GuardrailView for RefusingView {
    fn extract(
        &self,
        body: &Value,
        dir: Direction,
        scope: &ScanScope,
        model: ModelGroupId,
    ) -> GuardrailInput {
        view_for(Protocol::Chat)
            .unwrap()
            .extract(body, dir, scope, model)
    }

    fn apply(&self, _body: &mut Value, _edits: &AppliedEdits) -> Result<(), EditError> {
        Err(EditError::ModelChange)
    }

    fn chunk_text(&self, chunk: &Bytes) -> Option<ChunkText> {
        view_for(Protocol::Chat).unwrap().chunk_text(chunk)
    }

    fn rewrite_chunk(&self, chunk: &Bytes, new_delta: &str) -> Result<Bytes, EditError> {
        view_for(Protocol::Chat)
            .unwrap()
            .rewrite_chunk(chunk, new_delta)
    }
}

fn build_unapplicable(modes: &[Mode]) -> Built {
    let open = FailurePolicy::new(OnFail::Open, OnFail::Open, Duration::from_secs(2), 0).unwrap();
    let (runner, calls) = runner(Behavior::Mask);
    let plugin = GuardrailPlugin::with_view(
        runner,
        spec(modes, open, Protocol::Chat),
        Box::new(RefusingView),
    );
    Built {
        plugin: Arc::new(plugin),
        calls,
    }
}

#[tokio::test]
async fn a_pre_call_edit_that_cannot_be_applied_rejects_even_when_the_guardrail_fails_open() {
    let built = build_unapplicable(&[Mode::PreCall]);
    let binding = built.plugin.binding(PluginMode::Blocking);
    assert_eq!(binding.failure_mode, FailureMode::FailOpen);
    let chain = PluginChain::new(vec![binding], false).unwrap();
    let original = context();
    let mut ctx = original.clone();
    let (status, code, detail) = rejection(chain.pre_call(&mut ctx).await.map(|_| ()));
    assert_eq!((status, code.as_str()), (503, "guardrail_unavailable"));
    assert!(matches!(
        detail,
        Some(RejectDetail::GuardrailUnavailable(ref unavailable)) if unavailable.guardrail == gid(1)
    ));
    assert_eq!(
        ctx, original,
        "the unredacted body is not handed on as a result"
    );
    assert_eq!(built.calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_post_call_edit_that_cannot_be_applied_refuses_the_response_even_when_fail_open() {
    let built = build_unapplicable(&[Mode::PostCall]);
    let chain = PluginChain::new(vec![built.plugin.binding(PluginMode::Blocking)], false).unwrap();
    let (status, _, detail) = rejection(
        chain
            .post_call(&context(), answer(&format!("the {SECRET} is out")))
            .await
            .map(|_| ()),
    );
    assert_eq!(status, 503);
    assert!(matches!(
        detail,
        Some(RejectDetail::GuardrailUnavailable(_))
    ));
}

pub(in crate::app) fn unapplicable_edit_binding() -> PluginBinding {
    build_unapplicable(&[Mode::PreCall])
        .plugin
        .binding(PluginMode::Blocking)
}

#[test]
fn the_binding_budget_covers_every_driver_attempt_and_on_unreachable_picks_the_failure_mode() {
    let open = FailurePolicy::new(OnFail::Open, OnFail::Open, Duration::from_secs(3), 2).unwrap();
    let built = build(Behavior::Allow, &[Mode::PreCall], open);
    let binding = built.plugin.binding(PluginMode::Blocking);
    assert_eq!(binding.failure_mode, FailureMode::FailOpen);
    for (unreachable, error) in [
        (OnFail::Open, OnFail::Closed),
        (OnFail::Closed, OnFail::Open),
    ] {
        let mixed = FailurePolicy::new(unreachable, error, Duration::from_secs(3), 0).unwrap();
        let built = build(Behavior::Allow, &[Mode::PreCall], mixed);
        assert_eq!(
            built.plugin.binding(PluginMode::Blocking).failure_mode,
            FailureMode::FailClosed
        );
    }
    assert!(binding.timeout > Duration::from_secs(9));
    assert_eq!(binding.during, DuringScope::PerRequest);
    let closed = build(Behavior::Allow, &[Mode::PreCall], FailurePolicy::default());
    assert_eq!(
        closed.plugin.binding(PluginMode::Blocking).failure_mode,
        FailureMode::FailClosed
    );
}

pub(in crate::app) fn post_call_block_binding() -> PluginBinding {
    let built = build(
        Behavior::Block(BlockStatus::BadRequest),
        &[Mode::PostCall],
        FailurePolicy::default(),
    );
    built.plugin.binding(PluginMode::Blocking)
}

#[tokio::test]
async fn a_metered_plugin_states_what_its_hooks_cost_and_a_free_one_states_nothing() {
    for (metered, behavior, expected) in [
        (true, Behavior::Allow, Some(VendorCall::Completed)),
        (true, Behavior::Unreachable, Some(VendorCall::Failed)),
        (false, Behavior::Allow, None),
    ] {
        let (runner, _calls) = runner(behavior);
        let mut spec = spec(
            &[Mode::DuringCall],
            FailurePolicy::default(),
            Protocol::Chat,
        );
        spec.metered = metered;
        let plugin = Arc::new(GuardrailPlugin::new(runner, spec).unwrap());
        let chain = PluginChain::new(vec![plugin.binding(PluginMode::Blocking)], false).unwrap();
        let _task = chain.during_call(Arc::new(context()), CancellationToken::new());
        drop(chain.await_during().await);
        let stated = chain
            .settlements()
            .get(&plugin_id(gid(1)), Hook::DuringCall);
        assert_eq!(stated.map(|settlement| settlement.vendor), expected);
    }
}

fn named(behavior: Behavior, modes: &[Mode], failure: FailurePolicy, name: &str) -> Built {
    let (runner, calls) = runner(behavior);
    let mut spec = spec(modes, failure, Protocol::Chat);
    spec.name = name.to_owned();
    Built {
        plugin: Arc::new(GuardrailPlugin::new(runner, spec).unwrap()),
        calls,
    }
}

#[tokio::test]
async fn the_guardrail_report_names_each_guardrail_that_ran_with_its_verdict_only() {
    let masking = named(
        Behavior::Mask,
        &[Mode::PreCall],
        FailurePolicy::default(),
        "pii",
    );
    let allowing = named(
        Behavior::Allow,
        &[Mode::PreCall, Mode::PostCall],
        FailurePolicy::default(),
        "tone",
    );
    let idle = named(
        Behavior::Allow,
        &[Mode::DuringCall],
        FailurePolicy::default(),
        "idle",
    );
    let report = GuardrailReport::new(vec![
        Arc::clone(&masking.plugin),
        Arc::clone(&allowing.plugin),
        Arc::clone(&idle.plugin),
    ]);
    let chain = PluginChain::new(
        vec![
            masking.plugin.binding(PluginMode::Blocking),
            allowing.plugin.binding(PluginMode::Blocking),
            idle.plugin.binding(PluginMode::Blocking),
            report.binding(),
        ],
        false,
    )
    .unwrap();
    let mut ctx = context();
    assert_eq!(
        chain.pre_call(&mut ctx).await.unwrap(),
        PreCallEffect::RequestModified
    );
    let out = chain.post_call(&ctx, answer("fine")).await.unwrap();
    assert_eq!(
        out.body[REPORT_FIELD],
        json!([
            { "guardrail": "pii", "verdict": "rewrite" },
            { "guardrail": "tone", "verdict": "pass" },
        ]),
        "a guardrail that did not run is left out"
    );
    assert_eq!(out.body["choices"][0]["message"]["content"], "fine");
    let shown = out.body[REPORT_FIELD].to_string();
    for detail in [SECRET, "[REDACTED]", "policy", "plugin_probe"] {
        assert!(!shown.contains(detail), "{shown}");
    }
}

/// Ruling 104 ①: a `Route` verdict changed where the request goes, so it is reported as `rewrite`.
#[tokio::test]
async fn a_route_verdict_is_reported_as_rewrite_not_pass() {
    let target = ModelGroupId::new(Ulid::from_parts(9, 9));
    let routing = named(
        Behavior::Route(target),
        &[Mode::PreCall],
        FailurePolicy::default(),
        "router",
    );
    let report = GuardrailReport::new(vec![Arc::clone(&routing.plugin)]);
    let chain = PluginChain::new(
        vec![
            routing.plugin.binding(PluginMode::Blocking),
            report.binding(),
        ],
        false,
    )
    .unwrap();
    let mut ctx = context();
    chain.pre_call(&mut ctx).await.unwrap();
    assert_eq!(routing.plugin.route(), Some(target));
    let out = chain.post_call(&ctx, answer("fine")).await.unwrap();
    assert_eq!(
        out.body[REPORT_FIELD],
        json!([{ "guardrail": "router", "verdict": "rewrite" }])
    );
}

/// Ruling 104 ②: a guardrail that ran in several modes is listed once, with the most severe
/// verdict of its checks (`block` > `rewrite` > `pass`), in whichever mode it came.
#[tokio::test]
async fn a_guardrail_checked_in_several_modes_is_listed_once_with_its_most_severe_verdict() {
    let masking = named(
        Behavior::Mask,
        &[Mode::PreCall, Mode::PostCall],
        FailurePolicy::default(),
        "pii",
    );
    let report = GuardrailReport::new(vec![Arc::clone(&masking.plugin)]);
    let chain = PluginChain::new(
        vec![
            masking.plugin.binding(PluginMode::Blocking),
            report.binding(),
        ],
        false,
    )
    .unwrap();
    let mut ctx = context();
    assert_eq!(
        chain.pre_call(&mut ctx).await.unwrap(),
        PreCallEffect::RequestModified
    );
    let out = chain.post_call(&ctx, answer("fine")).await.unwrap();
    assert_eq!(masking.calls.load(Ordering::SeqCst), 2, "both modes ran");
    assert_eq!(
        out.body[REPORT_FIELD],
        json!([{ "guardrail": "pii", "verdict": "rewrite" }]),
        "a rewritten request and a passed response are one rewrite entry"
    );

    let late = named(
        Behavior::BlockResponse,
        &[Mode::PreCall, Mode::PostCall],
        FailurePolicy::default(),
        "tone",
    );
    let chain = chain_of(&late, PluginMode::Blocking);
    let mut ctx = context();
    assert_eq!(
        chain.pre_call(&mut ctx).await.unwrap(),
        PreCallEffect::Unchanged
    );
    assert!(chain.post_call(&ctx, answer("fine")).await.is_err());
    assert_eq!(late.calls.load(Ordering::SeqCst), 2, "both modes ran");
    assert_eq!(
        GuardrailReport::new(vec![Arc::clone(&late.plugin)]).entries(),
        vec![json!({ "guardrail": "tone", "verdict": "block" })],
        "a passed request and a blocked response are one block entry"
    );
}

#[tokio::test]
async fn a_refusing_check_reports_block_and_a_failed_open_one_reports_pass() {
    let blocking = named(
        Behavior::Block(BlockStatus::Forbidden),
        &[Mode::PreCall],
        FailurePolicy::default(),
        "pii",
    );
    let chain = chain_of(&blocking, PluginMode::Blocking);
    assert!(chain.pre_call(&mut context()).await.is_err());
    assert_eq!(
        GuardrailReport::new(vec![Arc::clone(&blocking.plugin)]).entries(),
        vec![json!({ "guardrail": "pii", "verdict": "block" })]
    );

    let closed = named(
        Behavior::Unreachable,
        &[Mode::PreCall],
        FailurePolicy::default(),
        "vendor",
    );
    assert!(
        chain_of(&closed, PluginMode::Blocking)
            .pre_call(&mut context())
            .await
            .is_err()
    );
    assert_eq!(
        GuardrailReport::new(vec![Arc::clone(&closed.plugin)]).entries(),
        vec![json!({ "guardrail": "vendor", "verdict": "block" })],
        "a fail-closed refusal is a block"
    );

    let open = FailurePolicy::new(OnFail::Open, OnFail::Open, Duration::from_secs(2), 0).unwrap();
    let permissive = named(Behavior::Unreachable, &[Mode::PreCall], open, "vendor");
    chain_of(&permissive, PluginMode::Blocking)
        .pre_call(&mut context())
        .await
        .unwrap();
    assert_eq!(
        GuardrailReport::new(vec![Arc::clone(&permissive.plugin)]).entries(),
        vec![json!({ "guardrail": "vendor", "verdict": "pass" })],
        "a failure that let the request through is a pass"
    );
}
