//! One mounted guardrail as a pipeline plugin (§8.6, D9). The plugin extracts the protocol view of
//! the request or response, runs the guardrail for the hook's mode, writes accepted edits back and
//! turns a block or a fail-closed refusal into a typed rejection the pipeline maps to its error.
//! `on_stream_chunk` is not subscribed: streams go through [`super::stream::StreamGuard`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::block::{GuardrailBlocked, GuardrailRef};
use litellm_domain::guardrails::failure::{DriverFailure, GuardrailUnavailable, OnFail};
use litellm_domain::guardrails::input::{Direction, GuardrailInput, ScanScope};
use litellm_domain::guardrails::mounts::{FrozenGuardrailSet, FrozenMember};
use litellm_domain::guardrails::retrieve::{RetrieveTool, content_hash};
use litellm_domain::guardrails::verdict::{AppliedEdits, BlockPresentation, Verdict};
use litellm_domain::ids::{GuardrailId, ModelGroupId};
use litellm_domain::request_log::record::GuardrailDecision;
use litellm_ports::plugin::{
    CallContextView, HookSet, Plugin, PluginAction, PluginOutcome, PluginResult, PluginSettlement,
    RejectDetail, ResponseView, UnavailableDetail, VendorCall,
};
use litellm_ports::provider::Protocol;
use std::sync::Arc;

use super::retrieval::Retrieval;
use super::runner::{GuardrailInstance, GuardrailResult, GuardrailRunner, RunCtx, RunOutcome};
use super::stage::{rewritten, window_input};
use super::view::{AddedTool, GuardrailProtocolUnsupported, GuardrailView, require_view};
use crate::inference::AttachedReject;
use crate::plugins::{DuringScope, FailureMode, PluginBinding, PluginMode};
use crate::request_log::RequestLogContext;

/// The id the chain knows the plugin of `guardrail` by.
pub fn plugin_id(guardrail: GuardrailId) -> String {
    format!("guardrail:{guardrail}")
}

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
    /// The `pre_call` check is an attached operation the pipeline runs after admission
    /// ([`GuardrailPlugin::check_pre`]), so the plugin chain does not run it.
    pub pre_attached: bool,
    /// The driver costs money, so every hook states what it cost (`PluginOutcome::settlement`).
    pub metered: bool,
}

/// What the `pre_call` check of a guardrail ended with, for the attached operation that ran it.
#[derive(Debug, Clone, PartialEq)]
pub struct PreCheck {
    pub reject: Option<AttachedReject>,
    pub rewrite: Option<serde_json::Value>,
    pub settlement: PluginSettlement,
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
    pre_attached: bool,
    metered: bool,
    retrieval: Option<Retrieval>,
    /// The request is the gateway's own rerun of one whose retrieve tool call was answered.
    continuation: AtomicBool,
    results: Mutex<Vec<(Mode, GuardrailResult)>>,
    route: Mutex<Option<ModelGroupId>>,
}

/// The refusal for a guardrail that cannot give a verdict. It is a verdict, not a plugin failure,
/// so the binding's failure mode never turns it into a pass.
fn unavailable(
    guardrail: GuardrailId,
    cause: GuardrailUnavailable,
    retry_after: Option<Duration>,
) -> PluginOutcome {
    PluginOutcome::reject(
        503,
        UNAVAILABLE_CODE.to_owned(),
        "a guardrail is unavailable".to_owned(),
        Some(RejectDetail::GuardrailUnavailable(Box::new(
            UnavailableDetail {
                guardrail,
                cause,
                retry_after,
            },
        ))),
    )
}

fn attached_reject(outcome: PluginOutcome) -> Option<AttachedReject> {
    match outcome.action {
        PluginAction::Reject {
            detail: Some(RejectDetail::GuardrailBlocked(blocked)),
            ..
        } => Some(AttachedReject::Blocked(blocked)),
        PluginAction::Reject {
            detail: Some(RejectDetail::GuardrailUnavailable(detail)),
            ..
        } => Some(AttachedReject::Unavailable {
            cause: detail.cause,
            retry_after: detail.retry_after,
        }),
        PluginAction::Reject {
            detail: Some(RejectDetail::PipelineBlocked(_)) | None,
            ..
        } => Some(AttachedReject::Unavailable {
            cause: GuardrailUnavailable {
                cause: DriverFailure::ForcedClosed,
            },
            retry_after: None,
        }),
        PluginAction::Continue | PluginAction::Modify => None,
    }
}

/// What the checks of `results` cost: the units they reported and how far the vendor got.
pub fn settlement_of(results: &[GuardrailResult]) -> PluginSettlement {
    PluginSettlement {
        units: results.iter().flat_map(|result| result.units.clone()).fold(
            BTreeMap::new(),
            |mut total, (unit, count)| {
                let sum = total.entry(unit).or_insert(0u64);
                *sum = sum.saturating_add(count);
                total
            },
        ),
        vendor: results
            .iter()
            .map(|result| result.vendor)
            .max()
            .unwrap_or(VendorCall::NotCalled),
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
            id: plugin_id(guardrail),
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
            pre_attached: spec.pre_attached,
            metered: spec.metered,
            retrieval: None,
            continuation: AtomicBool::new(false),
            results: Mutex::new(Vec::new()),
            route: Mutex::new(None),
        }
    }

    /// The plugin with the retrieve tool its driver asks for served by the gateway.
    pub fn with_retrieval(mut self, retrieval: Retrieval) -> GuardrailPlugin {
        self.retrieval = Some(retrieval);
        self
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
        // A plugin that serves the tool holds the response for the reruns, and a response that
        // still asks for a tool only the gateway can answer must never reach the client.
        let (failure_mode, timeout) = match &self.retrieval {
            Some(retrieval) => (FailureMode::FailClosed, timeout.max(retrieval.timeout())),
            None => (failure_mode, timeout),
        };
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
        self.recorded()
            .into_iter()
            .map(|(_, result)| result)
            .collect()
    }

    /// One result per run so far with the mode it ran in.
    pub fn recorded(&self) -> Vec<(Mode, GuardrailResult)> {
        self.results
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The model group a `Route` verdict asked for, for the pipeline to apply (D8).
    pub fn route(&self) -> Option<ModelGroupId> {
        *self.route.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn guardrail(&self) -> GuardrailId {
        self.guardrail
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn set(&self) -> &FrozenGuardrailSet {
        &self.set
    }

    pub fn runs(&self, mode: Mode) -> bool {
        self.modes.contains(&mode)
    }

    /// Whether the guardrail checks the response of a stream: it is mounted for `post_call` and
    /// its `stream_scope` covers streams.
    pub fn checks_stream(&self) -> bool {
        self.modes.contains(&Mode::PostCall) && self.scan.stream_scope.applies(true)
    }

    pub fn instance(&self) -> Option<&GuardrailInstance> {
        self.instances.get(&self.guardrail)
    }

    /// The characters and images the `pre_call` check of `request` inspects, at most
    /// `max_input_chars` characters when the instance caps its input.
    pub fn inspected_size(&self, request: &serde_json::Value) -> (u64, u64) {
        let input = self
            .view
            .extract(request, Direction::Request, &self.scan, self.model);
        let chars: usize = input
            .texts
            .iter()
            .map(|text| text.text.chars().count())
            .sum();
        (
            self.capped_chars(u64::try_from(chars).unwrap_or(u64::MAX)),
            u64::try_from(input.images.len()).unwrap_or(u64::MAX),
        )
    }

    /// `chars` characters, at most `max_input_chars` when the instance caps its input.
    pub fn capped_chars(&self, chars: u64) -> u64 {
        self.scan.max_input_chars.map_or(chars, |max| {
            chars.min(u64::try_from(max).unwrap_or(u64::MAX))
        })
    }

    /// Runs the `pre_call` check on `request`. A `Route` verdict cannot be honoured once the
    /// request is admitted to a model group, so it refuses the request.
    pub async fn check_pre(&self, request: &serde_json::Value) -> PreCheck {
        if self.continues_retrieval(request) {
            return PreCheck {
                reject: None,
                rewrite: None,
                settlement: settlement_of(&[]),
            };
        }
        let outcome = self.run(Mode::PreCall, Direction::Request, request).await;
        let settlement = settlement_of(&outcome.results);
        let routed = matches!(outcome.verdict, Ok(Verdict::Route(_)));
        let mut rewrite = None;
        let mut refusal = self.verdict(Mode::PreCall, &outcome);
        if routed {
            refusal = Some(unavailable(
                self.guardrail,
                GuardrailUnavailable {
                    cause: DriverFailure::ForcedClosed,
                },
                None,
            ));
        }
        if refusal.is_none() && outcome.edits.is_some() {
            let mut body = request.clone();
            match self.rewrite(&mut body, &outcome).await {
                Ok(PluginOutcome {
                    action: PluginAction::Modify,
                    ..
                }) => rewrite = Some(body),
                Ok(
                    rejected @ PluginOutcome {
                        action: PluginAction::Reject { .. },
                        ..
                    },
                ) => refusal = Some(rejected),
                Ok(PluginOutcome {
                    action: PluginAction::Continue,
                    ..
                })
                | Err(_) => {}
            }
        }
        PreCheck {
            reject: refusal.and_then(attached_reject),
            rewrite,
            settlement,
        }
    }

    async fn run(&self, mode: Mode, dir: Direction, body: &serde_json::Value) -> RunOutcome {
        let input = self.view.extract(body, dir, &self.scan, self.model);
        self.run_input(mode, &input).await
    }

    /// Runs the check of `mode` on a text that has no protocol body around it (response text a
    /// stream holds whole, or the text of a pipeline dry run), rewriting `text` in place when the
    /// check edits it. The check sees the window the stream guard gives its own checks.
    pub async fn text_in(&self, mode: Mode, text: &mut String) -> PluginResult {
        let input = window_input(text, self.model, None);
        let outcome = self.run_input(mode, &input).await;
        let stated = self.stated(&outcome);
        if let Some(reject) = self.verdict(mode, &outcome) {
            return Ok(reject.settled(stated));
        }
        Ok(match rewritten(outcome.edits) {
            Some(edited) => {
                *text = edited;
                PluginOutcome::MODIFY.settled(stated)
            }
            None => PluginOutcome::CONTINUE.settled(stated),
        })
    }

    async fn run_input(&self, mode: Mode, input: &GuardrailInput) -> RunOutcome {
        let outcome = self
            .runner
            .run(
                &self.set,
                mode,
                input,
                &RunCtx {
                    instances: &self.instances,
                    streaming: self.streaming,
                },
            )
            .await;
        self.note_decision(&outcome);
        self.results
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(outcome.results.iter().cloned().map(|result| (mode, result)));
        outcome
    }

    /// Tells the request log what this run decided. A run that edited the text is a mask; the log
    /// keeps bodies only in the version the edit produced (see `write_back`).
    fn note_decision(&self, outcome: &RunOutcome) {
        let decision = match (&outcome.verdict, &outcome.edits) {
            (Err(_) | Ok(Verdict::Block(_)), _) => "block",
            (_, Some(_)) => "mask",
            (Ok(Verdict::Flag(_)), None) => "flag",
            (Ok(_), None) => "allow",
        };
        let took: Duration = outcome.results.iter().map(|result| result.took).sum();
        let entry = GuardrailDecision {
            guardrail_id: self.guardrail,
            decision,
            duration_ms: u32::try_from(took.as_millis()).unwrap_or(u32::MAX),
        };
        RequestLogContext::with_current(|log| log.add_guardrails(vec![entry]));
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
                Some(PluginOutcome::reject(
                    status,
                    BLOCKED_CODE.to_owned(),
                    blocked.public_reason(),
                    Some(RejectDetail::GuardrailBlocked(Box::new(blocked))),
                ))
            }
            Ok(Verdict::Route(group)) => {
                *self.route.lock().unwrap_or_else(PoisonError::into_inner) = Some(*group);
                None
            }
            Ok(Verdict::Allow | Verdict::Modify(_) | Verdict::Flag(_)) => None,
        }
    }

    /// Whether `request` is the gateway's own continuation of one whose texts this guardrail
    /// already shortened: it offers the retrieve tool of the instance, with the retrieved
    /// originals in it, which the guardrail must not shorten again.
    /// A rerun answers nothing itself: the loop of the outermost call is the only one that
    /// iterates, so the reruns of one request never exceed `retrieval_max_reruns` in total.
    fn continues_retrieval(&self, request: &serde_json::Value) -> bool {
        let continues = self
            .retrieval
            .as_ref()
            .is_some_and(|retrieval| retrieval.continues(request));
        if continues {
            self.continuation.store(true, Ordering::SeqCst);
        }
        continues
    }

    /// Writes the accepted edits into `body`. When the driver asked for its retrieve tool the
    /// originals are kept and the tool is offered first; when that cannot be done the request
    /// goes out as it came, because a marker that names a tool the model does not have misleads it.
    async fn rewrite(&self, body: &mut serde_json::Value, outcome: &RunOutcome) -> PluginResult {
        let Some(edits) = outcome.edits.as_ref() else {
            return Ok(PluginOutcome::CONTINUE);
        };
        if let Some(asked) = outcome.retrieval
            && !self.offer_retrieval(body, asked, edits).await
        {
            return Ok(PluginOutcome::CONTINUE);
        }
        self.write_back(body, Some(edits))
    }

    /// Keeps the originals of the texts `edits` replace and adds the retrieve tool for them to
    /// `body`; `false` when the gateway cannot serve the tool for this request.
    async fn offer_retrieval(
        &self,
        body: &mut serde_json::Value,
        asked: RetrieveTool,
        edits: &AppliedEdits,
    ) -> bool {
        let Some(retrieval) = self.retrieval.as_ref().filter(|r| r.tool() == asked) else {
            tracing::warn!(
                guardrail = %self.guardrail,
                tool = asked.name(),
                "a retrieve tool was asked for where the gateway cannot serve it"
            );
            return false;
        };
        let input = self
            .view
            .extract(body, Direction::Request, &self.scan, self.model);
        let originals: BTreeMap<String, String> = edits
            .texts
            .iter()
            .filter_map(|edit| input.texts.iter().find(|text| text.path == edit.path))
            .map(|text| (content_hash(&text.text), text.text.clone()))
            .collect();
        let Some(call) = retrieval.keep(&originals).await else {
            tracing::warn!(guardrail = %self.guardrail, "the originals could not be kept");
            return false;
        };
        let description = asked.description(&call);
        let tool = AddedTool {
            name: asked.name(),
            description: &description,
            parameters: asked.parameters(),
        };
        if self.view.append_tool(body, &tool).is_err() {
            tracing::warn!(
                guardrail = %self.guardrail,
                tool = asked.name(),
                "the request cannot take the retrieve tool"
            );
            return false;
        }
        retrieval.note_added(&self.name);
        true
    }

    fn write_back(
        &self,
        body: &mut serde_json::Value,
        edits: Option<&AppliedEdits>,
    ) -> PluginResult {
        let Some(edits) = edits else {
            return Ok(PluginOutcome::CONTINUE);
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
        RequestLogContext::with_current(|log| log.note_guardrail_edit());
        Ok(PluginOutcome::MODIFY)
    }

    /// What `outcome` cost, stated by a plugin whose driver costs money.
    fn stated(&self, outcome: &RunOutcome) -> Option<PluginSettlement> {
        self.metered.then(|| settlement_of(&outcome.results))
    }
}

impl Plugin for GuardrailPlugin {
    fn id(&self) -> &str {
        &self.id
    }

    fn hooks(&self) -> HookSet {
        HookSet {
            pre_call: self.modes.contains(&Mode::PreCall) && !self.pre_attached,
            during_call: self.modes.contains(&Mode::DuringCall),
            post_call: self.modes.contains(&Mode::PostCall) || self.retrieval.is_some(),
            on_stream_chunk: false,
        }
    }

    fn pre_call<'a>(&'a self, ctx: &'a mut CallContextView) -> BoxFuture<'a, PluginResult> {
        Box::pin(async move {
            if self.continues_retrieval(&ctx.request) {
                return Ok(
                    PluginOutcome::CONTINUE.settled(self.metered.then(|| settlement_of(&[])))
                );
            }
            let outcome = self
                .run(Mode::PreCall, Direction::Request, &ctx.request)
                .await;
            let stated = self.stated(&outcome);
            if let Some(reject) = self.verdict(Mode::PreCall, &outcome) {
                return Ok(reject.settled(stated));
            }
            self.rewrite(&mut ctx.request, &outcome)
                .await
                .map(|done| done.settled(stated))
        })
    }

    fn during_call<'a>(&'a self, ctx: &'a CallContextView) -> BoxFuture<'a, PluginResult> {
        Box::pin(async move {
            let outcome = self
                .run(Mode::DuringCall, Direction::Request, &ctx.request)
                .await;
            let stated = self.stated(&outcome);
            Ok(self
                .verdict(Mode::DuringCall, &outcome)
                .unwrap_or(PluginOutcome::CONTINUE)
                .settled(stated))
        })
    }

    fn post_call<'a>(
        &'a self,
        ctx: &'a CallContextView,
        out: &'a mut ResponseView,
    ) -> BoxFuture<'a, PluginResult> {
        Box::pin(async move {
            // A driver that adds a tool supports `pre_call` only, so the plugin that serves its
            // tool has no response check to run.
            if let Some(retrieval) = &self.retrieval {
                if self.continuation.load(Ordering::SeqCst) {
                    return Ok(PluginOutcome::CONTINUE);
                }
                return Ok(retrieval.answer(ctx, out).await);
            }
            let outcome = self
                .run(Mode::PostCall, Direction::Response, &out.body)
                .await;
            let stated = self.stated(&outcome);
            if let Some(reject) = self.verdict(Mode::PostCall, &outcome) {
                return Ok(reject.settled(stated));
            }
            self.write_back(&mut out.body, outcome.edits.as_ref())
                .map(|done| done.settled(stated))
        })
    }
}

/// The response field `litellm.include_guardrail_response` adds (A.3.13.5, the Python field name).
pub const REPORT_FIELD: &str = "guardrail_information";
const REPORT_PLUGIN_ID: &str = "guardrail_report";

/// `litellm.include_guardrail_response` (A.3.13.5): the last `post_call` plugin of a request that
/// asked for it adds to the complete response the name of every guardrail that ran on the request
/// and its verdict, the most severe of its checks (`pass`, `rewrite`, `block`). It carries nothing
/// a check found: no detected content, spans, entities, scores or vendor answer.
pub struct GuardrailReport {
    plugins: Vec<Arc<GuardrailPlugin>>,
}

impl GuardrailReport {
    pub fn new(plugins: Vec<Arc<GuardrailPlugin>>) -> GuardrailReport {
        GuardrailReport { plugins }
    }

    /// One entry per guardrail in set order; a guardrail none of whose checks ran is left out.
    pub fn entries(&self) -> Vec<serde_json::Value> {
        self.plugins
            .iter()
            .filter_map(|plugin| {
                let verdict = plugin
                    .recorded()
                    .into_iter()
                    .filter_map(|(_, result)| result.verdict)
                    .max()?;
                Some(serde_json::json!({
                    "guardrail": plugin.name(),
                    "verdict": verdict.as_str(),
                }))
            })
            .collect()
    }

    /// The binding that runs the report after every guardrail and pipeline of the request.
    pub fn binding(self) -> PluginBinding {
        PluginBinding {
            plugin: Arc::new(self) as Arc<dyn Plugin>,
            failure_mode: FailureMode::FailClosed,
            timeout: BACKSTOP,
            mode: PluginMode::Monitoring,
            requires_full_response: false,
            full_buffer_limit: None,
            during: DuringScope::PerRequest,
        }
    }
}

impl Plugin for GuardrailReport {
    fn id(&self) -> &str {
        REPORT_PLUGIN_ID
    }

    fn hooks(&self) -> HookSet {
        HookSet {
            post_call: true,
            ..HookSet::default()
        }
    }

    fn post_call<'a>(
        &'a self,
        _ctx: &'a CallContextView,
        out: &'a mut ResponseView,
    ) -> BoxFuture<'a, PluginResult> {
        Box::pin(async move {
            let entries = self.entries();
            let Some(body) = out.body.as_object_mut() else {
                return Ok(PluginOutcome::CONTINUE);
            };
            body.insert(REPORT_FIELD.to_owned(), serde_json::Value::Array(entries));
            Ok(PluginOutcome::MODIFY)
        })
    }
}
