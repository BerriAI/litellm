//! `PluginChain` (plan Task 18): ordering, authorization freeze, failure modes, `during_call`
//! cancellation and stream chunk gating. The plugins here are test doubles driven by a script.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use futures_util::FutureExt;
use futures_util::future::BoxFuture;
use litellm_app::plugins::{
    FailureMode, PluginBinding, PluginChain, PluginChainError, PluginMode, PluginRejection,
};
use litellm_ports::plugin::{
    CallContextView, ChunkView, HookSet, Plugin, PluginError, PluginOutcome, PluginResult,
    PrincipalSummary, ResponseView,
};
use tokio_util::sync::CancellationToken;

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
        Ok(PluginOutcome::Reject {
            status: 400,
            code: "blocked".to_owned(),
            message: "blocked by policy".to_owned(),
        })
    }

    async fn run_generic(&self) -> PluginResult {
        let _guard = self.dropped.as_ref().map(|f| DropFlag(Arc::clone(f)));
        match &self.step {
            Step::Reject => Self::reject(),
            Step::Fail => Err(PluginError::Internal),
            Step::Sleep(d) => {
                tokio::time::sleep(*d).await;
                Ok(PluginOutcome::Continue)
            }
            _ => Ok(PluginOutcome::Continue),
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
                Step::AppendRequest(text) => {
                    let current = ctx.request["trace"].as_str().unwrap_or_default().to_owned();
                    ctx.request["trace"] = format!("{current}{text}").into();
                    Ok(PluginOutcome::Modified)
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
                    Ok(PluginOutcome::Modified)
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
                        Ok(PluginOutcome::Continue)
                    }
                }
                Step::UpperChunk => {
                    chunk.data = Bytes::from(chunk.data.to_ascii_uppercase());
                    Ok(PluginOutcome::Modified)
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
    }
}

fn closed(plugin: ScriptedPlugin) -> PluginBinding {
    binding(plugin, FailureMode::FailClosed, PluginMode::Blocking)
}

fn context() -> CallContextView {
    CallContextView {
        principal: PrincipalSummary {
            key_id: "key-1".to_owned(),
            team_id: Some("team-1".to_owned()),
            org_id: Some("org-1".to_owned()),
        },
        group: "gpt-group".to_owned(),
        model: "gpt-4o".to_owned(),
        tags: vec!["prod".to_owned()],
        request: serde_json::json!({ "messages": [] }),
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

    chain.pre_call(&mut ctx).await.unwrap();

    assert_eq!(
        *calls.lock().unwrap_or_else(PoisonError::into_inner),
        ["a:pre", "b:pre", "c:pre"]
    );
    assert_eq!(ctx.request["trace"], "ab");
}

#[tokio::test]
async fn pre_call_cannot_widen_principal() {
    for outcome in [PluginOutcome::Modified, PluginOutcome::Continue] {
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
        closed(ScriptedPlugin::new(
            "slow",
            DURING,
            Step::Sleep(Duration::from_secs(30)),
        )),
        PluginBinding {
            timeout: Duration::from_secs(60),
            ..closed(ScriptedPlugin::new("guard", DURING, Step::Reject))
        },
    ]);
    let upstream = CancellationToken::new();

    let _abort = chain
        .during_call(Arc::new(context()), upstream.clone())
        .await;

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

    let _abort = chain
        .during_call(Arc::new(context()), upstream.clone())
        .await;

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
    let _abort = chain
        .during_call(Arc::new(context()), CancellationToken::new())
        .await;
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
    PluginChain::new(vec![full_response(Some(1 << 20))], true).unwrap();
    PluginChain::new(vec![full_response(None)], false).unwrap();
}
