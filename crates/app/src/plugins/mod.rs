//! Pipeline plugin chain (design §8.6, §6.6).
//!
//! The chain owns every decision about a plugin's verdict: it enforces the per-plugin timeout,
//! folds failures through the plugin's `failure_mode`, compares the context before and after
//! `pre_call` instead of trusting the plugin's self-report, and hands out only values the whole
//! chain accepted. Neither errors nor logs carry plugin detail or request content.

pub mod assemble;
pub mod rerun;
pub mod runtime;

use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::stream::FuturesUnordered;
use futures_util::{FutureExt, StreamExt};
use litellm_ports::plugin::{
    CallContextView, ChunkView, Plugin, PluginAction, PluginOutcome, PluginResult,
    PluginSettlement, PrincipalSummary, RejectDetail, ResponseView,
};
use tokio::sync::watch;
use tokio::task::AbortHandle;
use tokio_util::sync::CancellationToken;

/// The summary of `principal` a plugin sees: the key, team and organization authorization
/// depends on.
pub fn principal_summary(principal: &crate::auth::Principal) -> PrincipalSummary {
    PrincipalSummary {
        key_id: principal
            .key
            .unwrap_or_else(|| litellm_domain::ids::ApiKeyId::new(ulid::Ulid::nil())),
        team_id: Some(principal.team),
        org_id: Some(principal.org),
    }
}

/// How a plugin's own failure or timeout is folded into a verdict (§6.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureMode {
    FailOpen,
    FailClosed,
}

/// Whether a `during_call` verdict may hold up the response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PluginMode {
    Monitoring,
    Blocking,
}

/// Whether a `during_call` check is started again by every attempt of a request or once for the
/// whole request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DuringScope {
    #[default]
    PerAttempt,
    PerRequest,
}

/// One configured plugin in the chain.
#[derive(Clone)]
pub struct PluginBinding {
    pub plugin: Arc<dyn Plugin>,
    pub failure_mode: FailureMode,
    pub timeout: Duration,
    pub mode: PluginMode,
    pub requires_full_response: bool,
    pub full_buffer_limit: Option<u64>,
    pub during: DuringScope,
}

/// What a successful `pre_call` did to the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreCallEffect {
    Unchanged,
    RequestModified,
}

/// Why the chain stopped the call.
#[derive(Clone, PartialEq, thiserror::Error)]
pub enum PluginRejection {
    #[error("plugin `{plugin_id}` rejected the call")]
    Rejected {
        plugin_id: String,
        status: u16,
        code: String,
        message: String,
        detail: Option<RejectDetail>,
    },
    #[error("plugin `{plugin_id}` changed fields that require a new authorization")]
    RequiresReauthorization { plugin_id: String },
}

impl fmt::Debug for PluginRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PluginRejection::Rejected {
                plugin_id,
                status,
                code,
                ..
            } => f
                .debug_struct("Rejected")
                .field("plugin_id", plugin_id)
                .field("status", status)
                .field("code", code)
                .finish_non_exhaustive(),
            PluginRejection::RequiresReauthorization { plugin_id } => f
                .debug_struct("RequiresReauthorization")
                .field("plugin_id", plugin_id)
                .finish(),
        }
    }
}

/// Chain configuration that cannot be served.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PluginChainError {
    #[error(
        "plugin `{plugin_id}` needs the full response but no buffer limit is configured for streaming"
    )]
    FullBufferRequired { plugin_id: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Hook {
    PreCall,
    DuringCall,
    PostCall,
    StreamChunk,
}

impl Hook {
    fn name(self) -> &'static str {
        match self {
            Hook::PreCall => "pre_call",
            Hook::DuringCall => "during_call",
            Hook::PostCall => "post_call",
            Hook::StreamChunk => "on_stream_chunk",
        }
    }
}

impl PluginBinding {
    fn subscribes(&self, hook: Hook) -> bool {
        let hooks = self.plugin.hooks();
        match hook {
            Hook::PreCall => hooks.pre_call,
            Hook::DuringCall => hooks.during_call,
            Hook::PostCall => hooks.post_call,
            Hook::StreamChunk => hooks.on_stream_chunk,
        }
    }

    /// Runs one hook call under the binding's timeout, catching panics. `Ok(true)` means the
    /// plugin completed and its changes may be applied, `Ok(false)` means a fail-open failure
    /// to skip it. A panic, a timeout, a `PluginError` and a `Reject` status outside 400..=599
    /// all count as the plugin's failure and follow its `failure_mode`.
    async fn settle<F>(
        &self,
        hook: Hook,
        log: &SettlementLog,
        call: impl FnOnce() -> F,
    ) -> Result<bool, PluginRejection>
    where
        F: Future<Output = PluginResult>,
    {
        let guarded = AssertUnwindSafe(async { call().await }).catch_unwind();
        let failure = match tokio::time::timeout(self.timeout, guarded).await {
            Ok(Ok(Ok(PluginOutcome { action, settlement }))) => {
                if let Some(settlement) = settlement {
                    log.put(self.plugin.id(), hook, settlement);
                }
                match action {
                    PluginAction::Continue | PluginAction::Modify => return Ok(true),
                    PluginAction::Reject {
                        status,
                        code,
                        message,
                        detail,
                    } if (400..=599).contains(&status) => {
                        return Err(PluginRejection::Rejected {
                            plugin_id: self.plugin.id().to_owned(),
                            status,
                            code,
                            message,
                            detail,
                        });
                    }
                    PluginAction::Reject { .. } => Failure::InvalidStatus,
                }
            }
            Ok(Ok(Err(_))) => Failure::Error,
            Ok(Err(_)) => Failure::Panic,
            Err(_) => Failure::Timeout,
        };
        match self.failure_mode {
            FailureMode::FailOpen => {
                tracing::warn!(
                    plugin = self.plugin.id(),
                    hook = hook.name(),
                    cause = failure.cause(),
                    "plugin failed, continuing (fail_open)"
                );
                Ok(false)
            }
            FailureMode::FailClosed => Err(failure.rejection(self.plugin.id())),
        }
    }
}

#[derive(Clone, Copy)]
enum Failure {
    Error,
    Panic,
    Timeout,
    InvalidStatus,
}

impl Failure {
    fn cause(self) -> &'static str {
        match self {
            Failure::Error => "error",
            Failure::Panic => "panic",
            Failure::Timeout => "timeout",
            Failure::InvalidStatus => "invalid_status",
        }
    }

    fn rejection(self, plugin_id: &str) -> PluginRejection {
        let (status, code, message) = match self {
            Failure::Error | Failure::Panic => (503, "plugin_unavailable", "plugin unavailable"),
            Failure::Timeout => (504, "plugin_timeout", "plugin did not respond in time"),
            Failure::InvalidStatus => (
                500,
                "plugin_invalid_status",
                "plugin returned an invalid verdict",
            ),
        };
        PluginRejection::Rejected {
            plugin_id: plugin_id.to_owned(),
            status,
            code: code.to_owned(),
            message: message.to_owned(),
            detail: None,
        }
    }
}

type DuringResult = Result<(), PluginRejection>;

struct DuringRun {
    abort: AbortHandle,
    result: watch::Receiver<Option<DuringResult>>,
    blocking_plugins: Vec<String>,
    upstream: Option<Arc<Mutex<CancellationToken>>>,
}

/// What the paid plugins of a call stated about the cost of their hooks, by plugin and hook. A
/// hook that ran again replaces its earlier statement.
#[derive(Clone, Default)]
pub struct SettlementLog(Arc<Mutex<BTreeMap<(String, Hook), PluginSettlement>>>);

impl SettlementLog {
    pub(crate) fn put(&self, plugin: &str, hook: Hook, settlement: PluginSettlement) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert((plugin.to_owned(), hook), settlement);
    }

    pub fn get(&self, plugin: &str, hook: Hook) -> Option<PluginSettlement> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&(plugin.to_owned(), hook))
            .cloned()
    }
}

/// Ordered plugins for one call.
pub struct PluginChain {
    bindings: Vec<PluginBinding>,
    during: Mutex<Option<DuringRun>>,
    per_request: Mutex<Option<DuringRun>>,
    settlements: SettlementLog,
}

impl PluginChain {
    /// Fails when a plugin that needs the full response is combined with a stream and no
    /// usable `full_buffer_limit` (`None` or zero, §8.6).
    pub fn new(
        bindings: Vec<PluginBinding>,
        streaming: bool,
    ) -> Result<PluginChain, PluginChainError> {
        if streaming
            && let Some(binding) = bindings.iter().find(|b| {
                b.requires_full_response && b.full_buffer_limit.is_none_or(|limit| limit == 0)
            })
        {
            return Err(PluginChainError::FullBufferRequired {
                plugin_id: binding.plugin.id().to_owned(),
            });
        }
        Ok(PluginChain {
            bindings,
            during: Mutex::new(None),
            per_request: Mutex::new(None),
            settlements: SettlementLog::default(),
        })
    }

    /// What the paid plugins stated about their hooks so far.
    pub fn settlements(&self) -> &SettlementLog {
        &self.settlements
    }

    pub fn is_empty(&self) -> bool {
        self.bindings.is_empty()
    }

    /// Whether a plugin that can reject the call subscribes to `hook`.
    pub fn has_blocking(&self, hook: Hook) -> bool {
        self.subscribed(hook)
            .any(|binding| binding.mode == PluginMode::Blocking)
    }

    fn subscribed(&self, hook: Hook) -> impl Iterator<Item = &PluginBinding> {
        self.bindings.iter().filter(move |b| b.subscribes(hook))
    }

    /// Runs `pre_call` in order on a working copy per plugin. A change to the principal, group,
    /// model or tags is refused whatever the plugin reports. A change to the request (history,
    /// parameters) is kept but reported as [`PreCallEffect::RequestModified`], so the caller
    /// recomputes the admission bound before the call continues.
    pub async fn pre_call(
        &self,
        ctx: &mut CallContextView,
    ) -> Result<PreCallEffect, PluginRejection> {
        let mut effect = PreCallEffect::Unchanged;
        for binding in self.subscribed(Hook::PreCall) {
            let mut working = ctx.clone();
            let slot = &mut working;
            let applied = binding
                .settle(Hook::PreCall, &self.settlements, move || {
                    binding.plugin.pre_call(slot)
                })
                .await?;
            if !applied {
                continue;
            }
            if ctx.authorization_differs(&working) {
                return Err(PluginRejection::RequiresReauthorization {
                    plugin_id: binding.plugin.id().to_owned(),
                });
            }
            if ctx.request != working.request {
                effect = PreCallEffect::RequestModified;
            }
            *ctx = working;
        }
        Ok(effect)
    }

    /// Starts every `during_call` check concurrently with the upstream request. A blocking
    /// plugin's rejection cancels `upstream`; monitoring verdicts are only logged. The tasks
    /// stop with the chain, and the returned handle can stop them earlier. Calling this again
    /// aborts the checks started by the previous call, except those of a `PerRequest` binding:
    /// they start once, keep their verdict across attempts, and a blocking rejection cancels the
    /// upstream of the attempt running then and of every later attempt.
    pub fn during_call(
        &self,
        ctx: Arc<CallContextView>,
        upstream: CancellationToken,
    ) -> AbortHandle {
        let (per_request, per_attempt): (Vec<PluginBinding>, Vec<PluginBinding>) = self
            .subscribed(Hook::DuringCall)
            .cloned()
            .partition(|b| b.during == DuringScope::PerRequest);
        self.join_per_request(per_request, &ctx, &upstream);
        let blocking_plugins = blocking_ids(&per_attempt);
        let (sender, result) = watch::channel(None);
        let cancel = upstream.clone();
        let log = self.settlements.clone();
        let task = tokio::spawn(async move {
            let verdict = run_during(per_attempt, ctx, log, move || cancel.cancel()).await;
            sender.send_replace(Some(verdict));
        });
        let abort = task.abort_handle();
        let run = DuringRun {
            abort: abort.clone(),
            result,
            blocking_plugins,
            upstream: None,
        };
        let previous = self
            .during
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .replace(run);
        if let Some(previous) = previous {
            previous.abort.abort();
        }
        abort
    }

    /// Starts the `PerRequest` checks on the first call. Later calls point the running checks at
    /// the new attempt's upstream, and cancel it at once when the checks already rejected.
    fn join_per_request(
        &self,
        bindings: Vec<PluginBinding>,
        ctx: &Arc<CallContextView>,
        upstream: &CancellationToken,
    ) {
        if bindings.is_empty() {
            return;
        }
        let mut slot = self
            .per_request
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(run) = slot.as_ref() {
            if let Some(current) = &run.upstream {
                *current.lock().unwrap_or_else(PoisonError::into_inner) = upstream.clone();
            }
            let settled = run.result.borrow().clone();
            if matches!(settled, Some(Err(_))) {
                upstream.cancel();
            }
            return;
        }
        let current = Arc::new(Mutex::new(upstream.clone()));
        let blocking_plugins = blocking_ids(&bindings);
        let (sender, result) = watch::channel(None);
        let cancel_target = Arc::clone(&current);
        let ctx = Arc::clone(ctx);
        let log = self.settlements.clone();
        let task = tokio::spawn(async move {
            let verdict = run_during(bindings, ctx, log, move || {
                cancel_target
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .cancel();
            })
            .await;
            sender.send_replace(Some(verdict));
        });
        *slot = Some(DuringRun {
            abort: task.abort_handle(),
            result,
            blocking_plugins,
            upstream: Some(current),
        });
    }

    /// Waits for the checks started by [`PluginChain::during_call`]; the first blocking
    /// rejection ends the wait. Without a started check it succeeds. Checks that were aborted
    /// before finishing reject with the blocking plugins' ids, since their verdict is unknown.
    pub async fn await_during(&self) -> Result<(), PluginRejection> {
        let started = |slot: &Mutex<Option<DuringRun>>| {
            slot.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .as_ref()
                .map(|run| (run.result.clone(), run.blocking_plugins.clone()))
        };
        futures_util::future::try_join(
            wait_run(started(&self.during)),
            wait_run(started(&self.per_request)),
        )
        .await
        .map(|((), ())| ())
    }

    /// Runs `post_call` on the complete response. The response is only returned when every
    /// plugin accepted it.
    pub async fn post_call(
        &self,
        ctx: &CallContextView,
        mut out: ResponseView,
    ) -> Result<ResponseView, PluginRejection> {
        for binding in self.subscribed(Hook::PostCall) {
            let mut working = out.clone();
            let applied = binding
                .settle(Hook::PostCall, &self.settlements, || {
                    binding.plugin.post_call(ctx, &mut working)
                })
                .await?;
            if applied {
                out = working;
            }
        }
        Ok(out)
    }

    /// Runs `on_stream_chunk`. The chunk is consumed, so a rejected chunk cannot reach the
    /// client.
    pub async fn on_chunk(
        &self,
        ctx: &CallContextView,
        mut chunk: ChunkView,
    ) -> Result<ChunkView, PluginRejection> {
        for binding in self.subscribed(Hook::StreamChunk) {
            let mut working = chunk.clone();
            let applied = binding
                .settle(Hook::StreamChunk, &self.settlements, || {
                    binding.plugin.on_stream_chunk(ctx, &mut working)
                })
                .await?;
            if applied {
                chunk = working;
            }
        }
        Ok(chunk)
    }
}

impl Drop for PluginChain {
    fn drop(&mut self) {
        for slot in [&mut self.during, &mut self.per_request] {
            let slot = slot.get_mut().unwrap_or_else(PoisonError::into_inner);
            if let Some(run) = slot.as_ref() {
                run.abort.abort();
            }
        }
    }
}

fn blocking_ids(bindings: &[PluginBinding]) -> Vec<String> {
    bindings
        .iter()
        .filter(|b| b.mode == PluginMode::Blocking)
        .map(|b| b.plugin.id().to_owned())
        .collect()
}

async fn wait_run(
    started: Option<(watch::Receiver<Option<DuringResult>>, Vec<String>)>,
) -> DuringResult {
    let Some((mut result, blocking_plugins)) = started else {
        return Ok(());
    };
    match result.wait_for(Option::is_some).await {
        Ok(settled) => (*settled).clone().unwrap_or(Ok(())),
        Err(_) if blocking_plugins.is_empty() => Ok(()),
        Err(_) => Err(PluginRejection::Rejected {
            plugin_id: blocking_plugins.join(","),
            status: 500,
            code: "plugin_aborted".to_owned(),
            message: "plugin check did not complete".to_owned(),
            detail: None,
        }),
    }
}

async fn run_during(
    bindings: Vec<PluginBinding>,
    ctx: Arc<CallContextView>,
    log: SettlementLog,
    cancel_upstream: impl Fn() + Send + Sync,
) -> Result<(), PluginRejection> {
    let mut checks: FuturesUnordered<_> = bindings
        .iter()
        .map(|binding| async {
            let verdict = binding
                .settle(Hook::DuringCall, &log, || binding.plugin.during_call(&ctx))
                .await;
            match (binding.mode, verdict) {
                (PluginMode::Blocking, Err(rejection)) => {
                    cancel_upstream();
                    Err(rejection)
                }
                (PluginMode::Monitoring, Err(_)) => {
                    tracing::warn!(
                        plugin = binding.plugin.id(),
                        "monitoring plugin verdict ignored"
                    );
                    Ok(())
                }
                (_, Ok(_)) => Ok(()),
            }
        })
        .collect();
    while let Some(verdict) = checks.next().await {
        verdict?;
    }
    Ok(())
}
