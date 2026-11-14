//! `PluginChain` (plan Task 18): ordering, authorization freeze, failure modes, `during_call`
//! cancellation and stream chunk gating. The plugins here are test doubles driven by a script.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use futures_util::FutureExt;
use futures_util::future::BoxFuture;
use litellm_app::plugins::{
    FailureMode, Hook, PluginBinding, PluginChain, PluginChainError, PluginMode, PluginRejection,
    PreCallEffect,
};
use litellm_domain::ids::{ApiKeyId, OrgId, TeamId};
use litellm_domain::usage::GuardrailUnitName;
use litellm_ports::plugin::{
    CallContextView, ChunkView, HookSet, Plugin, PluginError, PluginOutcome, PluginResult,
    PluginSettlement, PrincipalSummary, ResponseView, VendorCall,
};
use litellm_test_suite::spans::set_thread_default;
use tokio_util::sync::CancellationToken;
use tracing_subscriber::fmt::MakeWriter;
use ulid::Ulid;

#[derive(Clone)]
enum Step {
    Continue,
    Reject,
    Fail,
    Sleep(Duration),
    SetModel(&'static str, PluginOutcome),
    AppendRequest(&'static str),
    RejectChunkContaining(&'static str),
    UpperChunk,
    Panic,
    RejectStatus(u16),
    SetMaxTokens(u64),
    Paid(PluginSettlement),
    PaidReject(PluginSettlement),
}

struct DropFlag(Arc<AtomicBool>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

struct ScriptedPlugin {
    id: &'static str,
    hooks: HookSet,
    step: Step,
    calls: Arc<Mutex<Vec<String>>>,
    dropped: Option<Arc<AtomicBool>>,
}

impl ScriptedPlugin {
    fn new(id: &'static str, hooks: HookSet, step: Step) -> ScriptedPlugin {
        ScriptedPlugin {
            id,
            hooks,
            step,
            calls: Arc::default(),
            dropped: None,
        }
    }

    fn logging(mut self, calls: &Arc<Mutex<Vec<String>>>) -> ScriptedPlugin {
        self.calls = Arc::clone(calls);
        self
    }

    fn drop_flag(mut self, flag: &Arc<AtomicBool>) -> ScriptedPlugin {
        self.dropped = Some(Arc::clone(flag));
        self
    }

    fn record(&self, hook: &str) {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(format!("{}:{hook}", self.id));
    }

    fn reject() -> PluginResult {
        Ok(PluginOutcome::reject(
            400,
            "blocked".to_owned(),
            "blocked by policy".to_owned(),
            None,
        ))
    }

    async fn run_generic(&self) -> PluginResult {
        let _guard = self.dropped.as_ref().map(|f| DropFlag(Arc::clone(f)));
        match &self.step {
            Step::Reject => Self::reject(),
            Step::Fail => Err(PluginError::Internal),
            Step::Paid(settlement) => Ok(PluginOutcome::CONTINUE.settled(Some(settlement.clone()))),
            Step::PaidReject(settlement) => {
                Self::reject().map(|rejected| rejected.settled(Some(settlement.clone())))
            }
            Step::RejectStatus(status) => Ok(PluginOutcome::reject(
                *status,
                "odd".to_owned(),
                "SECRET-MESSAGE".to_owned(),
                None,
            )),
            Step::Panic => panic!("plugin exploded with SECRET-PANIC"),
            Step::Sleep(d) => {
                tokio::time::sleep(*d).await;
                Ok(PluginOutcome::CONTINUE)
            }
            _ => Ok(PluginOutcome::CONTINUE),
        }
    }
}

impl Plugin for ScriptedPlugin {
    fn id(&self) -> &str {
        self.id
    }

    fn hooks(&self) -> HookSet {
        self.hooks
    }

    fn pre_call<'a>(&'a self, ctx: &'a mut CallContextView) -> BoxFuture<'a, PluginResult> {
        async move {
            self.record("pre");
            match &self.step {
                Step::SetModel(model, outcome) => {
                    ctx.model = (*model).to_owned();
                    Ok(outcome.clone())
                }
                Step::SetMaxTokens(n) => {
                    ctx.request["max_tokens"] = (*n).into();
                    Ok(PluginOutcome::MODIFY)
                }
                Step::AppendRequest(text) => {
                    let current = ctx.request["trace"].as_str().unwrap_or_default().to_owned();
                    ctx.request["trace"] = format!("{current}{text}").into();
                    Ok(PluginOutcome::MODIFY)
                }
                _ => self.run_generic().await,
            }
        }
        .boxed()
    }

    fn during_call<'a>(&'a self, _ctx: &'a CallContextView) -> BoxFuture<'a, PluginResult> {
        async move {
            self.record("during");
            self.run_generic().await
        }
        .boxed()
    }

    fn post_call<'a>(
        &'a self,
        _ctx: &'a CallContextView,
        out: &'a mut ResponseView,
    ) -> BoxFuture<'a, PluginResult> {
        async move {
            self.record("post");
            match &self.step {
                Step::AppendRequest(text) => {
                    out.body["trace"] = (*text).into();
                    Ok(PluginOutcome::MODIFY)
                }
                _ => self.run_generic().await,
            }
        }
        .boxed()
    }

    fn on_stream_chunk<'a>(
        &'a self,
        _ctx: &'a CallContextView,
        chunk: &'a mut ChunkView,
    ) -> BoxFuture<'a, PluginResult> {
        async move {
            self.record("chunk");
            match &self.step {
                Step::RejectChunkContaining(needle) => {
                    if String::from_utf8_lossy(&chunk.data).contains(needle) {
                        Self::reject()
                    } else {
                        Ok(PluginOutcome::CONTINUE)
                    }
                }
                Step::UpperChunk => {
                    chunk.data = Bytes::from(chunk.data.to_ascii_uppercase());
                    Ok(PluginOutcome::MODIFY)
                }
                _ => self.run_generic().await,
            }
        }
        .boxed()
    }
}

const PRE: HookSet = HookSet {
    pre_call: true,
    during_call: false,
    post_call: false,
    on_stream_chunk: false,
};
const DURING: HookSet = HookSet {
    pre_call: false,
    during_call: true,
    post_call: false,
    on_stream_chunk: false,
};
const POST: HookSet = HookSet {
    pre_call: false,
    during_call: false,
    post_call: true,
    on_stream_chunk: false,
};
const CHUNK: HookSet = HookSet {
    pre_call: false,
    during_call: false,
    post_call: false,
    on_stream_chunk: true,
};

fn binding(plugin: ScriptedPlugin, failure_mode: FailureMode, mode: PluginMode) -> PluginBinding {
    PluginBinding {
        plugin: Arc::new(plugin),
        failure_mode,
        timeout: Duration::from_millis(200),
        mode,
        requires_full_response: false,
        full_buffer_limit: None,
        during: Default::default(),
    }
}

fn closed(plugin: ScriptedPlugin) -> PluginBinding {
    binding(plugin, FailureMode::FailClosed, PluginMode::Blocking)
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
        request: serde_json::json!({ "messages": ["SECRET-PROMPT"] }),
    }
}

fn chain(bindings: Vec<PluginBinding>) -> PluginChain {
    PluginChain::new(bindings, false).unwrap()
}

#[tokio::test]
async fn ordered_execution() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let skipped = ScriptedPlugin::new("skipped", DURING, Step::Continue).logging(&calls);
    let chain = chain(vec![
        closed(ScriptedPlugin::new("a", PRE, Step::AppendRequest("a")).logging(&calls)),
        closed(skipped),
        closed(ScriptedPlugin::new("b", PRE, Step::AppendRequest("b")).logging(&calls)),
        closed(ScriptedPlugin::new("c", PRE, Step::Continue).logging(&calls)),
    ]);
    let mut ctx = context();

    let effect = chain.pre_call(&mut ctx).await.unwrap();
    assert_eq!(effect, PreCallEffect::RequestModified);

    assert_eq!(
        *calls.lock().unwrap_or_else(PoisonError::into_inner),
        ["a:pre", "b:pre", "c:pre"]
    );
    assert_eq!(ctx.request["trace"], "ab");
}

#[tokio::test]
async fn pre_call_cannot_widen_principal() {
    for outcome in [PluginOutcome::MODIFY, PluginOutcome::CONTINUE] {
        let chain = chain(vec![closed(ScriptedPlugin::new(
            "rewriter",
            PRE,
            Step::SetModel("gpt-5-pro", outcome),
        ))]);
        let mut ctx = context();

        let err = chain.pre_call(&mut ctx).await.unwrap_err();

        assert_eq!(
            err,
            PluginRejection::RequiresReauthorization {
                plugin_id: "rewriter".to_owned()
            }
        );
        assert_eq!(
            ctx.model, "gpt-4o",
            "a refused rewrite must not reach the call"
        );
    }
}

#[tokio::test]
async fn pre_call_reject_is_reported_with_plugin_verdict() {
    let chain = chain(vec![closed(ScriptedPlugin::new(
        "guard",
        PRE,
        Step::Reject,
    ))]);

    let err = chain.pre_call(&mut context()).await.unwrap_err();

    assert_eq!(
        err,
        PluginRejection::Rejected {
            plugin_id: "guard".to_owned(),
            status: 400,
            code: "blocked".to_owned(),
            message: "blocked by policy".to_owned(),
            detail: None,
        }
    );
}

#[tokio::test]
async fn timeout_counts_as_failure_mode() {
    let slow = || ScriptedPlugin::new("slow", PRE, Step::Sleep(Duration::from_secs(30)));

    let closed_chain = chain(vec![binding(
        slow(),
        FailureMode::FailClosed,
        PluginMode::Blocking,
    )]);
    let err = closed_chain.pre_call(&mut context()).await.unwrap_err();
    let PluginRejection::Rejected {
        plugin_id,
        status,
        message,
        ..
    } = err
    else {
        panic!("fail_closed timeout must reject");
    };
    assert_eq!((plugin_id.as_str(), status), ("slow", 504));
    assert!(
        !message.contains("30"),
        "no plugin detail in the error: {message}"
    );

    let open_chain = chain(vec![
        binding(slow(), FailureMode::FailOpen, PluginMode::Blocking),
        closed(ScriptedPlugin::new("after", PRE, Step::AppendRequest("x"))),
    ]);
    let mut ctx = context();
    open_chain.pre_call(&mut ctx).await.unwrap();
    assert_eq!(
        ctx.request["trace"], "x",
        "the chain continues past a fail_open timeout"
    );

    let failing = chain(vec![binding(
        ScriptedPlugin::new("broken", PRE, Step::Fail),
        FailureMode::FailClosed,
        PluginMode::Blocking,
    )]);
    assert!(matches!(
        failing.pre_call(&mut context()).await,
        Err(PluginRejection::Rejected { status: 503, .. })
    ));
}

#[tokio::test]
async fn during_blocking_reject_before_commit_cancels() {
    let chain = chain(vec![
        PluginBinding {
            timeout: Duration::from_secs(60),
            ..closed(ScriptedPlugin::new(
                "slow",
                DURING,
                Step::Sleep(Duration::from_secs(30)),
            ))
        },
        PluginBinding {
            timeout: Duration::from_secs(60),
            ..closed(ScriptedPlugin::new("guard", DURING, Step::Reject))
        },
    ]);
    let upstream = CancellationToken::new();

    let _abort = chain.during_call(Arc::new(context()), upstream.clone());

    tokio::time::timeout(Duration::from_secs(5), upstream.cancelled())
        .await
        .expect("a blocking reject must cancel the upstream request");
    let err = chain.await_during().await.unwrap_err();
    assert!(matches!(
        err,
        PluginRejection::Rejected { ref plugin_id, .. } if plugin_id == "guard"
    ));
}

#[tokio::test]
async fn during_monitoring_never_blocks() {
    let chain = chain(vec![
        binding(
            ScriptedPlugin::new("watch-reject", DURING, Step::Reject),
            FailureMode::FailClosed,
            PluginMode::Monitoring,
        ),
        binding(
            ScriptedPlugin::new("watch-fail", DURING, Step::Fail),
            FailureMode::FailClosed,
            PluginMode::Monitoring,
        ),
        binding(
            ScriptedPlugin::new("watch-slow", DURING, Step::Sleep(Duration::from_secs(30))),
            FailureMode::FailClosed,
            PluginMode::Monitoring,
        ),
    ]);
    let upstream = CancellationToken::new();

    let _abort = chain.during_call(Arc::new(context()), upstream.clone());

    chain.await_during().await.unwrap();
    assert!(!upstream.is_cancelled());
}

#[tokio::test]
async fn dropping_the_chain_stops_during_tasks() {
    let dropped = Arc::new(AtomicBool::new(false));
    let chain = chain(vec![PluginBinding {
        timeout: Duration::from_secs(60),
        ..closed(
            ScriptedPlugin::new("slow", DURING, Step::Sleep(Duration::from_secs(60)))
                .drop_flag(&dropped),
        )
    }]);
    let _abort = chain.during_call(Arc::new(context()), CancellationToken::new());
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!dropped.load(Ordering::SeqCst));

    drop(chain);

    tokio::time::timeout(Duration::from_secs(5), async {
        while !dropped.load(Ordering::SeqCst) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the in-flight plugin future must be dropped with the chain");
}

#[tokio::test]
async fn stream_chunk_reject_not_leaked() {
    let chain = chain(vec![
        closed(ScriptedPlugin::new("upper", CHUNK, Step::UpperChunk)),
        closed(ScriptedPlugin::new(
            "dlp",
            CHUNK,
            Step::RejectChunkContaining("SECRET"),
        )),
    ]);
    let ctx = context();
    let mut emitted = Vec::new();
    let mut verdict = None;

    for (index, text) in ["hello ", "the secret ", "world"].into_iter().enumerate() {
        let chunk = ChunkView {
            index: index as u64,
            data: Bytes::from(text),
        };
        match chain.on_chunk(&ctx, chunk).await {
            Ok(chunk) => emitted.push(chunk.data),
            Err(rejection) => {
                verdict = Some(rejection);
                break;
            }
        }
    }

    assert_eq!(emitted, [Bytes::from("HELLO ")]);
    assert!(matches!(
        verdict,
        Some(PluginRejection::Rejected { ref plugin_id, .. }) if plugin_id == "dlp"
    ));
}

#[tokio::test]
async fn post_call_rewrites_or_rejects_the_response() {
    let ctx = context();
    let response = || ResponseView {
        status: 200,
        body: serde_json::json!({}),
    };

    let rewriting = chain(vec![closed(ScriptedPlugin::new(
        "tagger",
        POST,
        Step::AppendRequest("seen"),
    ))]);
    let out = rewriting.post_call(&ctx, response()).await.unwrap();
    assert_eq!(out.body["trace"], "seen");

    let rejecting = chain(vec![closed(ScriptedPlugin::new("dlp", POST, Step::Reject))]);
    assert!(matches!(
        rejecting.post_call(&ctx, response()).await,
        Err(PluginRejection::Rejected { status: 400, .. })
    ));
}

#[tokio::test]
async fn requires_full_response_rejected_for_stream_without_buffer() {
    let full_response = |limit: Option<u64>| PluginBinding {
        requires_full_response: true,
        full_buffer_limit: limit,
        ..closed(ScriptedPlugin::new("dlp", POST, Step::Continue))
    };

    let err = PluginChain::new(vec![full_response(None)], true)
        .err()
        .expect("a stream without a buffer limit must be refused");
    assert_eq!(
        err,
        PluginChainError::FullBufferRequired {
            plugin_id: "dlp".to_owned()
        }
    );
    assert_eq!(
        PluginChain::new(vec![full_response(Some(0))], true).err(),
        Some(PluginChainError::FullBufferRequired {
            plugin_id: "dlp".to_owned()
        }),
        "a zero buffer is no buffer"
    );
    PluginChain::new(vec![full_response(Some(1 << 20))], true).unwrap();
    PluginChain::new(vec![full_response(None)], false).unwrap();
}

fn open(plugin: ScriptedPlugin, mode: PluginMode) -> PluginBinding {
    binding(plugin, FailureMode::FailOpen, mode)
}

fn response() -> ResponseView {
    ResponseView {
        status: 200,
        body: serde_json::json!({}),
    }
}

fn chunk() -> ChunkView {
    ChunkView {
        index: 0,
        data: Bytes::from("hello"),
    }
}

#[tokio::test]
async fn pre_call_request_change_is_reported_not_silently_committed() {
    let widening = chain(vec![closed(ScriptedPlugin::new(
        "budget",
        PRE,
        Step::SetMaxTokens(1_000_000),
    ))]);
    let mut ctx = context();
    assert_eq!(
        widening.pre_call(&mut ctx).await.unwrap(),
        PreCallEffect::RequestModified
    );
    assert_eq!(ctx.request["max_tokens"], 1_000_000);

    let quiet = chain(vec![closed(ScriptedPlugin::new(
        "noop",
        PRE,
        Step::Continue,
    ))]);
    assert_eq!(
        quiet.pre_call(&mut context()).await.unwrap(),
        PreCallEffect::Unchanged
    );
}

#[tokio::test]
async fn panicking_plugin_follows_its_failure_mode() {
    let fail_open = chain(vec![
        open(
            ScriptedPlugin::new("p", PRE, Step::Panic),
            PluginMode::Blocking,
        ),
        closed(ScriptedPlugin::new("after", PRE, Step::Continue)),
    ]);
    assert_eq!(
        fail_open.pre_call(&mut context()).await.unwrap(),
        PreCallEffect::Unchanged
    );

    let all_hooks = HookSet {
        pre_call: true,
        during_call: true,
        post_call: true,
        on_stream_chunk: true,
    };
    let fail_closed = || {
        chain(vec![closed(ScriptedPlugin::new(
            "p",
            all_hooks,
            Step::Panic,
        ))])
    };
    let ctx = context();
    assert!(matches!(
        fail_closed().pre_call(&mut context()).await,
        Err(PluginRejection::Rejected { status: 503, ref plugin_id, .. }) if plugin_id == "p"
    ));
    assert!(matches!(
        fail_closed().post_call(&ctx, response()).await,
        Err(PluginRejection::Rejected { status: 503, .. })
    ));
    assert!(matches!(
        fail_closed().on_chunk(&ctx, chunk()).await,
        Err(PluginRejection::Rejected { status: 503, .. })
    ));
    let open_all = chain(vec![open(
        ScriptedPlugin::new("p", all_hooks, Step::Panic),
        PluginMode::Blocking,
    )]);
    assert_eq!(open_all.on_chunk(&ctx, chunk()).await.unwrap(), chunk());
    assert_eq!(
        open_all.post_call(&ctx, response()).await.unwrap(),
        response()
    );
}

#[tokio::test]
async fn panicking_during_plugin_obeys_mode_and_failure_mode() {
    let monitoring = chain(vec![binding(
        ScriptedPlugin::new("watch", DURING, Step::Panic),
        FailureMode::FailClosed,
        PluginMode::Monitoring,
    )]);
    let upstream = CancellationToken::new();
    let _abort = monitoring.during_call(Arc::new(context()), upstream.clone());
    monitoring.await_during().await.unwrap();
    assert!(!upstream.is_cancelled());

    let blocking = chain(vec![closed(ScriptedPlugin::new(
        "guard",
        DURING,
        Step::Panic,
    ))]);
    let upstream = CancellationToken::new();
    let _abort = blocking.during_call(Arc::new(context()), upstream.clone());
    assert!(matches!(
        blocking.await_during().await,
        Err(PluginRejection::Rejected { status: 503, ref plugin_id, .. }) if plugin_id == "guard"
    ));
    assert!(upstream.is_cancelled());

    let fail_open = chain(vec![open(
        ScriptedPlugin::new("soft", DURING, Step::Panic),
        PluginMode::Blocking,
    )]);
    let upstream = CancellationToken::new();
    let _abort = fail_open.during_call(Arc::new(context()), upstream.clone());
    fail_open.await_during().await.unwrap();
    assert!(!upstream.is_cancelled());
}

#[tokio::test]
async fn fail_open_continues_on_during_post_and_chunk_failures() {
    let all_hooks = HookSet {
        pre_call: false,
        during_call: true,
        post_call: true,
        on_stream_chunk: true,
    };
    for step in [Step::Fail, Step::Sleep(Duration::from_secs(30))] {
        let chain = chain(vec![open(
            ScriptedPlugin::new("soft", all_hooks, step),
            PluginMode::Blocking,
        )]);
        let ctx = context();
        let upstream = CancellationToken::new();
        let _abort = chain.during_call(Arc::new(ctx.clone()), upstream.clone());
        chain.await_during().await.unwrap();
        assert!(!upstream.is_cancelled());
        assert_eq!(chain.post_call(&ctx, response()).await.unwrap(), response());
        assert_eq!(chain.on_chunk(&ctx, chunk()).await.unwrap(), chunk());
    }
}

#[tokio::test]
async fn fail_closed_timeout_rejects_post_call_and_chunk() {
    let slow = |hooks| {
        chain(vec![closed(ScriptedPlugin::new(
            "slow",
            hooks,
            Step::Sleep(Duration::from_secs(30)),
        ))])
    };
    let ctx = context();
    assert!(matches!(
        slow(POST).post_call(&ctx, response()).await,
        Err(PluginRejection::Rejected { status: 504, ref code, .. }) if code == "plugin_timeout"
    ));
    assert!(matches!(
        slow(CHUNK).on_chunk(&ctx, chunk()).await,
        Err(PluginRejection::Rejected { status: 504, .. })
    ));
}

#[tokio::test]
async fn out_of_range_reject_status_is_a_plugin_failure() {
    for status in [0, 200, 399, 600] {
        let closed_chain = chain(vec![closed(ScriptedPlugin::new(
            "odd",
            PRE,
            Step::RejectStatus(status),
        ))]);
        assert!(
            matches!(
                closed_chain.pre_call(&mut context()).await,
                Err(PluginRejection::Rejected { status: 500, ref code, .. })
                    if code == "plugin_invalid_status"
            ),
            "status {status}"
        );
        let open_chain = chain(vec![open(
            ScriptedPlugin::new("odd", PRE, Step::RejectStatus(status)),
            PluginMode::Blocking,
        )]);
        open_chain.pre_call(&mut context()).await.unwrap();
    }
    for status in [400, 451, 599] {
        let chain = chain(vec![closed(ScriptedPlugin::new(
            "odd",
            PRE,
            Step::RejectStatus(status),
        ))]);
        assert!(matches!(
            chain.pre_call(&mut context()).await,
            Err(PluginRejection::Rejected { status: s, .. }) if s == status
        ));
    }
}

#[tokio::test]
async fn aborted_during_check_rejects_with_the_real_plugin_id() {
    let chain = chain(vec![PluginBinding {
        timeout: Duration::from_secs(60),
        ..closed(ScriptedPlugin::new(
            "guard",
            DURING,
            Step::Sleep(Duration::from_secs(30)),
        ))
    }]);
    let abort = chain.during_call(Arc::new(context()), CancellationToken::new());

    abort.abort();

    assert!(matches!(
        chain.await_during().await,
        Err(PluginRejection::Rejected { ref plugin_id, .. }) if plugin_id == "guard"
    ));
}

#[tokio::test]
async fn rejection_debug_output_hides_the_plugin_message() {
    let chain = chain(vec![closed(ScriptedPlugin::new(
        "dlp",
        PRE,
        Step::RejectStatus(403),
    ))]);

    let rejection = chain.pre_call(&mut context()).await.unwrap_err();

    assert!(!format!("{rejection:?}").contains("SECRET-MESSAGE"));
    assert!(!format!("{rejection}").contains("SECRET-MESSAGE"));
}

#[derive(Clone, Default)]
struct LogBuf(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for LogBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for LogBuf {
    type Writer = LogBuf;

    fn make_writer(&'a self) -> LogBuf {
        self.clone()
    }
}

#[tokio::test]
async fn fail_open_warning_carries_only_plugin_hook_and_cause() {
    let logs = LogBuf::default();
    let _guard = set_thread_default(
        tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .finish(),
    );
    let post_and_chunk = HookSet {
        pre_call: false,
        during_call: false,
        post_call: true,
        on_stream_chunk: true,
    };
    let chain = chain(vec![
        open(
            ScriptedPlugin::new("slowpost", POST, Step::Sleep(Duration::from_secs(30))),
            PluginMode::Blocking,
        ),
        open(
            ScriptedPlugin::new("brokenchunk", post_and_chunk, Step::Panic),
            PluginMode::Blocking,
        ),
    ]);
    let ctx = context();

    chain.post_call(&ctx, response()).await.unwrap();
    chain.on_chunk(&ctx, chunk()).await.unwrap();

    let text = String::from_utf8(
        logs.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone(),
    )
    .unwrap();
    let warns: Vec<&str> = text.lines().filter(|l| l.contains("WARN")).collect();
    let has = |plugin: &str, hook: &str, cause: &str| {
        warns
            .iter()
            .any(|l| l.contains(plugin) && l.contains(hook) && l.contains(cause))
    };
    assert!(has("slowpost", "post_call", "timeout"), "{text}");
    assert!(has("brokenchunk", "post_call", "panic"), "{text}");
    assert!(has("brokenchunk", "on_stream_chunk", "panic"), "{text}");
    assert!(
        !text.contains("SECRET"),
        "no request or plugin text in logs: {text}"
    );
}

const BOTH: HookSet = HookSet {
    pre_call: false,
    during_call: true,
    post_call: true,
    on_stream_chunk: false,
};

fn spent(units: u64) -> PluginSettlement {
    PluginSettlement {
        units: std::collections::BTreeMap::from([(GuardrailUnitName::new("units"), units)]),
        vendor: VendorCall::Completed,
    }
}

#[tokio::test]
async fn a_paid_plugin_states_what_each_hook_cost_even_when_it_rejects() {
    let chain = chain(vec![closed(ScriptedPlugin::new(
        "paid",
        BOTH,
        Step::Paid(spent(3)),
    ))]);
    let upstream = CancellationToken::new();
    let _task = chain.during_call(Arc::new(context()), upstream);
    chain.await_during().await.unwrap();
    chain.post_call(&context(), response()).await.unwrap();
    assert_eq!(
        chain.settlements().get("paid", Hook::DuringCall),
        Some(spent(3))
    );
    assert_eq!(
        chain.settlements().get("paid", Hook::PostCall),
        Some(spent(3))
    );

    let rejecting = ScriptedPlugin::new("blocker", POST, Step::PaidReject(spent(2)));
    let chain = self::chain(vec![closed(rejecting)]);
    chain.post_call(&context(), response()).await.unwrap_err();
    assert_eq!(
        chain.settlements().get("blocker", Hook::PostCall),
        Some(spent(2)),
        "a check that refused the answer is still paid for"
    );
}

#[tokio::test]
async fn a_plugin_that_failed_or_timed_out_states_nothing() {
    for step in [Step::Fail, Step::Sleep(Duration::from_secs(5))] {
        let chain = chain(vec![binding(
            ScriptedPlugin::new("flaky", POST, step),
            FailureMode::FailOpen,
            PluginMode::Blocking,
        )]);
        chain.post_call(&context(), response()).await.unwrap();
        assert_eq!(chain.settlements().get("flaky", Hook::PostCall), None);
    }
}
