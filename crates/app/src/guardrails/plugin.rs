//! One mounted guardrail as a pipeline plugin (§8.6, D9). The plugin extracts the protocol view of
//! the request or response, runs the guardrail for the hook's mode, writes accepted edits back and
//! turns a block or a fail-closed refusal into a typed rejection the pipeline maps to its error.
//! `on_stream_chunk` is not subscribed: streams go through [`super::stream::StreamGuard`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::block::{GuardrailBlocked, GuardrailRef};
use litellm_domain::guardrails::failure::{DriverFailure, GuardrailUnavailable, OnFail};
use litellm_domain::guardrails::input::{Direction, ScanScope};
use litellm_domain::guardrails::mounts::{FrozenGuardrailSet, FrozenMember};
use litellm_domain::guardrails::verdict::{AppliedEdits, BlockPresentation, Verdict};
use litellm_domain::ids::{GuardrailId, ModelGroupId};
use litellm_ports::plugin::{
    CallContextView, HookSet, Plugin, PluginOutcome, PluginResult, RejectDetail, ResponseView,
    UnavailableDetail,
};
use litellm_ports::provider::Protocol;
use std::sync::Arc;

use super::runner::{GuardrailInstance, GuardrailResult, GuardrailRunner, RunCtx, RunOutcome};
use super::view::{GuardrailProtocolUnsupported, GuardrailView, require_view};
use crate::plugins::{DuringScope, FailureMode, PluginBinding, PluginMode};

pub const BLOCKED_CODE: &str = "guardrail_blocked";
pub const UNAVAILABLE_CODE: &str = "guardrail_unavailable";
const BACKSTOP: Duration = Duration::from_secs(1);

/// What one plugin is built from. The binder resolves all of it before the request is frozen.
pub struct GuardrailPluginSpec {
    pub name: String,
    pub member: FrozenMember,
    pub instance: GuardrailInstance,
    pub modes: BTreeSet<Mode>,
    pub protocol: Protocol,
    pub model: ModelGroupId,
    pub streaming: bool,
}

pub struct GuardrailPlugin {
    id: String,
    name: String,
    runner: Arc<GuardrailRunner>,
    set: FrozenGuardrailSet,
    guardrail: GuardrailId,
    instances: BTreeMap<GuardrailId, GuardrailInstance>,
    modes: BTreeSet<Mode>,
    scan: ScanScope,
    view: Box<dyn GuardrailView>,
    model: ModelGroupId,
    streaming: bool,
    results: Mutex<Vec<GuardrailResult>>,
    route: Mutex<Option<ModelGroupId>>,
}

/// The refusal for a guardrail that cannot give a verdict. It is a verdict, not a plugin failure,
/// so the binding's failure mode never turns it into a pass.
fn unavailable(
    guardrail: GuardrailId,
    cause: GuardrailUnavailable,
    retry_after: Option<Duration>,
) -> PluginOutcome {
    PluginOutcome::Reject {
        status: 503,
        code: UNAVAILABLE_CODE.to_owned(),
        message: "a guardrail is unavailable".to_owned(),
        detail: Some(RejectDetail::GuardrailUnavailable(Box::new(
            UnavailableDetail {
                guardrail,
                cause,
                retry_after,
            },
        ))),
    }
}

impl GuardrailPlugin {
    pub fn new(
        runner: Arc<GuardrailRunner>,
        spec: GuardrailPluginSpec,
    ) -> Result<GuardrailPlugin, GuardrailProtocolUnsupported> {
        let view = require_view(spec.protocol)?;
        Ok(GuardrailPlugin::with_view(runner, spec, view))
    }

    /// The plugin over a view the caller supplies.
    pub fn with_view(
        runner: Arc<GuardrailRunner>,
        spec: GuardrailPluginSpec,
        view: Box<dyn GuardrailView>,
    ) -> GuardrailPlugin {
        let guardrail = spec.member.guardrail;
        let scan = spec.instance.scan.clone();
        GuardrailPlugin {
            id: format!("guardrail:{guardrail}"),
            name: spec.name,
            runner,
            set: FrozenGuardrailSet::single(spec.member),
            guardrail,
            instances: BTreeMap::from([(guardrail, spec.instance)]),
            modes: spec.modes,
            scan,
            view,
            model: spec.model,
            streaming: spec.streaming,
            results: Mutex::new(Vec::new()),
            route: Mutex::new(None),
        }
    }

    /// The binding the chain runs this plugin under: a failure of the plugin itself is fail-open
    /// only when the instance is open for both `on_unreachable` and `on_error`, and the hook
    /// budget covers every driver attempt.
    pub fn binding(self: &Arc<Self>, mode: PluginMode) -> PluginBinding {
        let (failure_mode, timeout) = self.instances.get(&self.guardrail).map_or(
            (FailureMode::FailClosed, BACKSTOP),
            |instance| {
                let policy = &instance.failure;
                let failure = match (policy.on_unreachable(), policy.on_error()) {
                    (OnFail::Open, OnFail::Open) => FailureMode::FailOpen,
                    _ => FailureMode::FailClosed,
                };
                let attempts = u32::from(policy.num_retries()) + 1;
                (
                    failure,
                    policy.timeout().saturating_mul(attempts) + BACKSTOP,
                )
            },
        );
        PluginBinding {
            plugin: Arc::clone(self) as Arc<dyn Plugin>,
            failure_mode,
            timeout,
            mode,
            requires_full_response: false,
            full_buffer_limit: None,
            during: DuringScope::PerRequest,
        }
    }

    /// One result per run so far, for the usage event.
    pub fn results(&self) -> Vec<GuardrailResult> {
        self.results
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The model group a `Route` verdict asked for, for the pipeline to apply (D8).
    pub fn route(&self) -> Option<ModelGroupId> {
        *self.route.lock().unwrap_or_else(PoisonError::into_inner)
    }

    async fn run(&self, mode: Mode, dir: Direction, body: &serde_json::Value) -> RunOutcome {
        let input = self.view.extract(body, dir, &self.scan, self.model);
        let outcome = self
            .runner
            .run(
                &self.set,
                mode,
                &input,
                &RunCtx {
                    instances: &self.instances,
                    streaming: self.streaming,
                },
            )
            .await;
        self.results
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(outcome.results.iter().cloned());
        outcome
    }

    fn verdict(&self, mode: Mode, outcome: &RunOutcome) -> Option<PluginOutcome> {
        match &outcome.verdict {
            Err(refusal) => Some(unavailable(
                refusal.guardrail,
                refusal.error,
                refusal.retry_after,
            )),
            Ok(Verdict::Block(blocked)) => {
                let status = match blocked.presentation {
                    BlockPresentation::Error { status } => status.code(),
                    BlockPresentation::ContentFilter => 400,
                };
                let blocked = GuardrailBlocked::new(
                    GuardrailRef {
                        id: self.guardrail,
                        name: self.name.clone(),
                        mode,
                    },
                    blocked.clone(),
                );
                Some(PluginOutcome::Reject {
                    status,
                    code: BLOCKED_CODE.to_owned(),
                    message: blocked.public_reason(),
                    detail: Some(RejectDetail::GuardrailBlocked(Box::new(blocked))),
                })
            }
            Ok(Verdict::Route(group)) => {
                *self.route.lock().unwrap_or_else(PoisonError::into_inner) = Some(*group);
                None
            }
            Ok(Verdict::Allow | Verdict::Modify(_) | Verdict::Flag(_)) => None,
        }
    }

    fn write_back(
        &self,
        body: &mut serde_json::Value,
        edits: Option<&AppliedEdits>,
    ) -> PluginResult {
        let Some(edits) = edits else {
            return Ok(PluginOutcome::Continue);
        };
        if self.view.apply(body, edits).is_err() {
            tracing::error!(guardrail = %self.guardrail, "guardrail edit could not be applied");
            return Ok(unavailable(
                self.guardrail,
                GuardrailUnavailable {
                    cause: DriverFailure::ForcedClosed,
                },
                None,
            ));
        }
        Ok(PluginOutcome::Modify)
    }
}

impl Plugin for GuardrailPlugin {
    fn id(&self) -> &str {
        &self.id
    }

    fn hooks(&self) -> HookSet {
        HookSet {
            pre_call: self.modes.contains(&Mode::PreCall),
            during_call: self.modes.contains(&Mode::DuringCall),
            post_call: self.modes.contains(&Mode::PostCall),
            on_stream_chunk: false,
        }
    }

    fn pre_call<'a>(&'a self, ctx: &'a mut CallContextView) -> BoxFuture<'a, PluginResult> {
        Box::pin(async move {
            let outcome = self
                .run(Mode::PreCall, Direction::Request, &ctx.request)
                .await;
            if let Some(reject) = self.verdict(Mode::PreCall, &outcome) {
                return Ok(reject);
            }
            self.write_back(&mut ctx.request, outcome.edits.as_ref())
        })
    }

    fn during_call<'a>(&'a self, ctx: &'a CallContextView) -> BoxFuture<'a, PluginResult> {
        Box::pin(async move {
            let outcome = self
                .run(Mode::DuringCall, Direction::Request, &ctx.request)
                .await;
            Ok(self
                .verdict(Mode::DuringCall, &outcome)
                .unwrap_or(PluginOutcome::Continue))
        })
    }

    fn post_call<'a>(
        &'a self,
        _ctx: &'a CallContextView,
        out: &'a mut ResponseView,
    ) -> BoxFuture<'a, PluginResult> {
        Box::pin(async move {
            let outcome = self
                .run(Mode::PostCall, Direction::Response, &out.body)
                .await;
            if let Some(reject) = self.verdict(Mode::PostCall, &outcome) {
                return Ok(reject);
            }
            self.write_back(&mut out.body, outcome.edits.as_ref())
        })
    }
}
