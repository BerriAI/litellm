//! Pipeline plugin chain (design §8.6, §6.6).
//!
//! The chain owns every decision about a plugin's verdict: it enforces the per-plugin timeout,
//! folds failures through the plugin's `failure_mode`, compares the context before and after
//! `pre_call` instead of trusting the plugin's self-report, and hands out only values the whole
//! chain accepted. Neither errors nor logs carry plugin detail or request content.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use futures_util::StreamExt;
use futures_util::stream::FuturesUnordered;
use litellm_ports::plugin::{
    CallContextView, ChunkView, Plugin, PluginOutcome, PluginResult, ResponseView,
};
use tokio::sync::Mutex;
use tokio::task::{AbortHandle, JoinHandle};
use tokio_util::sync::CancellationToken;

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

/// One configured plugin in the chain.
#[derive(Clone)]
pub struct PluginBinding {
    pub plugin: Arc<dyn Plugin>,
    pub failure_mode: FailureMode,
    pub timeout: Duration,
    pub mode: PluginMode,
    pub requires_full_response: bool,
    pub full_buffer_limit: Option<u64>,
}

/// Why the chain stopped the call.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PluginRejection {
    #[error("plugin `{plugin_id}` rejected the call")]
    Rejected {
        plugin_id: String,
        status: u16,
        code: String,
        message: String,
    },
    #[error("plugin `{plugin_id}` changed fields that require a new authorization")]
    RequiresReauthorization { plugin_id: String },
}

/// Chain configuration that cannot be served.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PluginChainError {
    #[error(
        "plugin `{plugin_id}` needs the full response but no buffer limit is configured for streaming"
    )]
    FullBufferRequired { plugin_id: String },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Hook {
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

    fn rejection(&self, status: u16, code: &str, message: &str) -> PluginRejection {
        PluginRejection::Rejected {
            plugin_id: self.plugin.id().to_owned(),
            status,
            code: code.to_owned(),
            message: message.to_owned(),
        }
    }

    /// Runs one hook call under the binding's timeout. `Ok(true)` means the plugin completed
    /// and its changes may be applied, `Ok(false)` means a fail-open failure to skip it.
    async fn settle(
        &self,
        hook: Hook,
        call: impl Future<Output = PluginResult>,
    ) -> Result<bool, PluginRejection> {
        let (status, code, message, cause) = match tokio::time::timeout(self.timeout, call).await {
            Ok(Ok(PluginOutcome::Continue | PluginOutcome::Modified)) => return Ok(true),
            Ok(Ok(PluginOutcome::Reject {
                status,
                code,
                message,
            })) => {
                return Err(PluginRejection::Rejected {
                    plugin_id: self.plugin.id().to_owned(),
                    status,
                    code,
                    message,
                });
            }
            Ok(Err(_)) => (503, "plugin_unavailable", "plugin unavailable", "error"),
            Err(_) => (
                504,
                "plugin_timeout",
                "plugin did not respond in time",
                "timeout",
            ),
        };
        match self.failure_mode {
            FailureMode::FailOpen => {
                tracing::warn!(
                    plugin = self.plugin.id(),
                    hook = hook.name(),
                    cause,
                    "plugin failed, continuing (fail_open)"
                );
                Ok(false)
            }
            FailureMode::FailClosed => Err(self.rejection(status, code, message)),
        }
    }
}

enum DuringState {
    Idle,
    Running(JoinHandle<Result<(), PluginRejection>>),
    Settled(Result<(), PluginRejection>),
}

/// Ordered plugins for one call.
pub struct PluginChain {
    bindings: Vec<PluginBinding>,
    during: Mutex<DuringState>,
}

impl PluginChain {
    /// Fails when a plugin that needs the full response is combined with a stream and no
    /// `full_buffer_limit` (§8.6).
    pub fn new(
        bindings: Vec<PluginBinding>,
        streaming: bool,
    ) -> Result<PluginChain, PluginChainError> {
        if streaming
            && let Some(binding) = bindings
                .iter()
                .find(|b| b.requires_full_response && b.full_buffer_limit.is_none())
        {
            return Err(PluginChainError::FullBufferRequired {
                plugin_id: binding.plugin.id().to_owned(),
            });
        }
        Ok(PluginChain {
            bindings,
            during: Mutex::new(DuringState::Idle),
        })
    }

    fn subscribed(&self, hook: Hook) -> impl Iterator<Item = &PluginBinding> {
        self.bindings.iter().filter(move |b| b.subscribes(hook))
    }

    /// Runs `pre_call` in order on a working copy per plugin. A change to the principal, group,
    /// model or tags is refused whatever the plugin reports; other changes carry on.
    pub async fn pre_call(&self, ctx: &mut CallContextView) -> Result<(), PluginRejection> {
        for binding in self.subscribed(Hook::PreCall) {
            let mut working = ctx.clone();
            let applied = binding
                .settle(Hook::PreCall, binding.plugin.pre_call(&mut working))
                .await?;
            if !applied {
                continue;
            }
            if ctx.authorization_differs(&working) {
                return Err(PluginRejection::RequiresReauthorization {
                    plugin_id: binding.plugin.id().to_owned(),
                });
            }
            *ctx = working;
        }
        Ok(())
    }

    /// Starts every `during_call` check concurrently with the upstream request. A blocking
    /// plugin's rejection cancels `upstream`; monitoring verdicts are only logged. The tasks
    /// stop with the chain, and the returned handle can stop them earlier.
    pub async fn during_call(
        &self,
        ctx: Arc<CallContextView>,
        upstream: CancellationToken,
    ) -> AbortHandle {
        let bindings: Vec<PluginBinding> = self.subscribed(Hook::DuringCall).cloned().collect();
        let handle = tokio::spawn(run_during(bindings, ctx, upstream));
        let abort = handle.abort_handle();
        let mut state = self.during.lock().await;
        if let DuringState::Running(previous) = &*state {
            previous.abort();
        }
        *state = DuringState::Running(handle);
        abort
    }

    /// Waits for the checks started by [`PluginChain::during_call`]; the first blocking
    /// rejection ends the wait. Without a started check it succeeds.
    pub async fn await_during(&self) -> Result<(), PluginRejection> {
        let mut state = self.during.lock().await;
        if let DuringState::Running(handle) = &mut *state {
            let result = handle.await.unwrap_or_else(|_| {
                Err(PluginRejection::Rejected {
                    plugin_id: Hook::DuringCall.name().to_owned(),
                    status: 500,
                    code: "plugin_task_failed".to_owned(),
                    message: "plugin check did not complete".to_owned(),
                })
            });
            *state = DuringState::Settled(result);
        }
        match &*state {
            DuringState::Settled(result) => result.clone(),
            DuringState::Idle | DuringState::Running(_) => Ok(()),
        }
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
                .settle(Hook::PostCall, binding.plugin.post_call(ctx, &mut working))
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
                .settle(
                    Hook::StreamChunk,
                    binding.plugin.on_stream_chunk(ctx, &mut working),
                )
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
        if let DuringState::Running(handle) = self.during.get_mut() {
            handle.abort();
        }
    }
}

async fn run_during(
    bindings: Vec<PluginBinding>,
    ctx: Arc<CallContextView>,
    upstream: CancellationToken,
) -> Result<(), PluginRejection> {
    let mut checks: FuturesUnordered<_> = bindings
        .iter()
        .map(|binding| async {
            let verdict = binding
                .settle(Hook::DuringCall, binding.plugin.during_call(&ctx))
                .await;
            match (binding.mode, verdict) {
                (PluginMode::Blocking, Err(rejection)) => {
                    upstream.cancel();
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
