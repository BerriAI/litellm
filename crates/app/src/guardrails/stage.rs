//! The text stages of a stream guard (design §8.20.2, streaming check policies). One stage
//! turns the text of each chunk into the text that may be sent, holding back at most a bounded
//! amount. A stage never sees a chunk, only the text of one choice, candidate or output.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::sync::Arc;

use futures_util::FutureExt;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::{DriverFailure, GuardrailStatus, GuardrailUnavailable};
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, Message, OnOversize, Role, TextPath, TextRef,
};
use litellm_domain::guardrails::mounts::FrozenGuardrailSet;
use litellm_domain::guardrails::verdict::{
    AppliedEdits, BlockPresentation, BlockStatus, Blocked, Verdict,
};
use litellm_domain::ids::{GuardrailId, ModelGroupId};
use litellm_ports::guardrail::PiiVault;
use litellm_ports::plugin::{PluginAction, PluginOutcome, RejectDetail};
use tokio::task::JoinHandle;

use super::runner::{
    GuardrailInstance, GuardrailRefusal, GuardrailResult, GuardrailRunner, RunCtx,
};
use crate::policy::pipeline::PipelinePlugin;

pub const LATE_EDIT_REASON: &str =
    "the guardrail asked to change output that had already been sent";
pub const TOOL_EDIT_REASON: &str =
    "the guardrail asked to change tool call arguments, which a stream cannot rewrite";

const WINDOW_PATH: &str = "/stream";

/// Why a guard stopped the stream.
#[derive(Debug, Clone, PartialEq)]
pub enum AbortCause {
    Blocked(Box<Blocked>),
    Unavailable(Box<GuardrailRefusal>),
}

pub(super) fn refused(reason: &'static str) -> AbortCause {
    AbortCause::Blocked(Box::new(Blocked {
        guardrail: "stream".to_owned(),
        reason: reason.to_owned(),
        categories: Vec::new(),
        detection: None,
        presentation: BlockPresentation::Error {
            status: BlockStatus::BadRequest,
        },
    }))
}

/// Where a chunk ends something: a content block, or the whole message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Edge {
    Block,
    End,
}

fn rank(status: GuardrailStatus) -> u8 {
    match status {
        GuardrailStatus::NotRun => 0,
        GuardrailStatus::Success => 1,
        GuardrailStatus::FailedOpen => 2,
        GuardrailStatus::Flagged => 3,
        GuardrailStatus::Intervened => 4,
        GuardrailStatus::FailedClosed => 5,
    }
}

/// One result per guardrail for the whole stream: the most severe status any check reached, and
/// the units of every check, the ones that stopped the stream included.
#[derive(Default)]
pub(super) struct Results {
    by_guardrail: BTreeMap<GuardrailId, GuardrailResult>,
    stopper: Option<GuardrailId>,
}

impl Results {
    pub(super) fn merge(&mut self, results: Vec<GuardrailResult>) {
        self.stopper = results
            .iter()
            .rev()
            .find(|result| {
                matches!(
                    result.status,
                    GuardrailStatus::Intervened | GuardrailStatus::FailedClosed
                )
            })
            .map(|result| result.guardrail);
        for result in results {
            match self.by_guardrail.entry(result.guardrail) {
                Entry::Vacant(slot) => {
                    slot.insert(result);
                }
                Entry::Occupied(mut slot) => {
                    let kept = slot.get_mut();
                    kept.took = kept.took.saturating_add(result.took);
                    for (unit, count) in result.units {
                        let total = kept.units.entry(unit).or_default();
                        *total = total.saturating_add(count);
                    }
                    kept.vendor = kept.vendor.max(result.vendor);
                    if rank(result.status) > rank(kept.status) {
                        kept.status = result.status;
                    }
                    if kept.detection.is_none() {
                        kept.detection = result.detection;
                    }
                }
            }
        }
    }

    /// Names the guardrail that stopped the stream when a stage other than a guardrail check did.
    pub(super) fn stopped_by(&mut self, guardrail: Option<GuardrailId>) {
        self.stopper = guardrail;
    }

    pub(super) fn all(&self) -> Vec<GuardrailResult> {
        self.by_guardrail.values().cloned().collect()
    }

    /// The guardrail that intervened or failed closed in the check merged last, which is the one
    /// that stopped the stream when a check did.
    pub(super) fn stopper(&self) -> Option<GuardrailId> {
        self.stopper
    }
}

pub(super) struct Checked {
    pub(super) results: Vec<GuardrailResult>,
    pub(super) verdict: Result<Option<AppliedEdits>, AbortCause>,
}

/// Runs the guardrails of one stage in `post_call` mode over text the stage hands it.
#[derive(Clone)]
pub(super) struct Checker {
    pub(super) runner: Arc<GuardrailRunner>,
    pub(super) instances: Arc<BTreeMap<GuardrailId, GuardrailInstance>>,
    pub(super) set: Arc<FrozenGuardrailSet>,
    pub(super) model: ModelGroupId,
    pub(super) first: GuardrailId,
    pub(super) overflow: OnOversize,
}

impl Checker {
    pub(super) async fn run(&self, input: &GuardrailInput) -> Checked {
        let ctx = RunCtx {
            instances: &self.instances,
            streaming: true,
        };
        let outcome = self
            .runner
            .run(&self.set, Mode::PostCall, input, &ctx)
            .await;
        let verdict = match outcome.verdict {
            Err(refusal) => Err(AbortCause::Unavailable(Box::new(refusal))),
            Ok(Verdict::Block(blocked)) => Err(AbortCause::Blocked(Box::new(blocked))),
            Ok(Verdict::Allow | Verdict::Modify(_) | Verdict::Flag(_) | Verdict::Route(_)) => {
                Ok(outcome.edits)
            }
        };
        Checked {
            results: outcome.results,
            verdict,
        }
    }

    pub(super) async fn check_text(&self, text: &str, holdback: Option<u32>) -> Checked {
        self.run(&window_input(text, self.model, holdback)).await
    }

    pub(super) fn forced_closed(&self) -> AbortCause {
        AbortCause::Unavailable(Box::new(GuardrailRefusal {
            guardrail: self.first,
            error: GuardrailUnavailable {
                cause: DriverFailure::ForcedClosed,
            },
            retry_after: None,
        }))
    }
}

pub(super) fn window_input(
    text: &str,
    model: ModelGroupId,
    holdback: Option<u32>,
) -> GuardrailInput {
    GuardrailInput {
        direction: Direction::Response,
        texts: vec![TextRef {
            path: TextPath::new(WINDOW_PATH),
            text: text.to_owned(),
        }],
        images: Vec::new(),
        unscannable: Vec::new(),
        tools: Vec::new(),
        tool_calls: Vec::new(),
        structured_messages: Some(vec![Message {
            role: Role::Assistant,
            text: text.to_owned(),
        }]),
        mcp: None,
        model,
        stream_holdback_chars: holdback,
    }
}

/// The text a check rewrote, if it rewrote the window.
pub(super) fn rewritten(edits: Option<AppliedEdits>) -> Option<String> {
    edits?
        .texts
        .into_iter()
        .find(|t| t.path.as_str() == WINDOW_PATH)
        .map(|t| t.text)
}

fn chars(text: &str) -> usize {
    text.chars().count()
}

fn split_chars(text: &str, at: usize) -> (&str, &str) {
    let byte = text
        .char_indices()
        .nth(at)
        .map_or(text.len(), |(byte, _)| byte);
    text.split_at_checked(byte).unwrap_or((text, ""))
}

fn trim_front(text: &mut String, cap: usize) {
    let drop = chars(text).saturating_sub(cap);
    if drop == 0 {
        return;
    }
    let byte = text.char_indices().nth(drop).map_or(text.len(), |(b, _)| b);
    text.drain(..byte);
}

fn prefix(text: &str, cap: usize) -> &str {
    split_chars(text, cap).0
}

struct InFlight(JoinHandle<Checked>);

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.abort();
    }
}

pub(super) enum Plan {
    Sampled {
        checker: Checker,
        every: u32,
        cap: usize,
    },
    Buffer {
        checker: Checker,
        cap: usize,
    },
    Holdback {
        checker: Checker,
        keep: usize,
    },
    Incremental {
        checker: Checker,
    },
    EndOnly {
        checker: Checker,
        cap: usize,
    },
    Full {
        checker: Checker,
        cap: usize,
    },
    Restore {
        keep: usize,
        vault: PiiVault,
    },
    Pipeline {
        plugin: Arc<PipelinePlugin>,
        cap: usize,
    },
}

impl Plan {
    pub(super) fn checker(&self) -> Option<&Checker> {
        match self {
            Plan::Sampled { checker, .. }
            | Plan::Buffer { checker, .. }
            | Plan::Holdback { checker, .. }
            | Plan::Incremental { checker }
            | Plan::EndOnly { checker, .. }
            | Plan::Full { checker, .. } => Some(checker),
            Plan::Restore { .. } | Plan::Pipeline { .. } => None,
        }
    }

    pub(super) fn stage(&self) -> Stage {
        match self {
            Plan::Sampled {
                checker,
                every,
                cap,
            } => Stage::Sampled(Sampled {
                checker: checker.clone(),
                every: *every,
                cap: *cap,
                window: String::new(),
                since_launch: 0,
                dirty: false,
                inflight: None,
            }),
            Plan::Buffer { checker, cap } => Stage::Buffer(Buffer {
                checker: checker.clone(),
                cap: *cap,
                context: String::new(),
            }),
            Plan::Holdback { checker, keep } => Stage::Holdback(Holdback {
                checker: checker.clone(),
                keep: *keep,
                tail: String::new(),
            }),
            Plan::Incremental { checker } => Stage::Incremental(checker.clone()),
            Plan::EndOnly { checker, cap } => Stage::EndOnly(EndOnly {
                checker: checker.clone(),
                cap: *cap,
                window: String::new(),
                mode: Collect::Whole,
            }),
            Plan::Full { checker, cap } => Stage::Full(Full {
                checker: checker.clone(),
                cap: *cap,
                held: String::new(),
                released: false,
            }),
            Plan::Restore { keep, vault } => Stage::Restore(Restore {
                keep: *keep,
                vault: vault.clone(),
                tail: String::new(),
            }),
            Plan::Pipeline { plugin, cap } => Stage::Pipeline(PipelineFull {
                plugin: Arc::clone(plugin),
                cap: *cap,
                held: String::new(),
            }),
        }
    }
}

pub(super) enum Stage {
    Sampled(Sampled),
    Buffer(Buffer),
    Holdback(Holdback),
    Incremental(Checker),
    EndOnly(EndOnly),
    Full(Full),
    Restore(Restore),
    Pipeline(PipelineFull),
}

impl Stage {
    /// The text that may be sent for `delta`. At an `edge` everything a stage held comes out.
    pub(super) async fn push(
        &mut self,
        delta: &str,
        edge: Option<Edge>,
        results: &mut Results,
    ) -> Result<String, AbortCause> {
        match self {
            Stage::Sampled(stage) => stage.push(delta, edge, results).await,
            Stage::Buffer(stage) => stage.push(delta, results).await,
            Stage::Holdback(stage) => stage.push(delta, edge, results).await,
            Stage::Incremental(checker) => incremental(checker, delta, results).await,
            Stage::EndOnly(stage) => stage.push(delta, edge, results).await,
            Stage::Full(stage) => stage.push(delta, edge, results).await,
            Stage::Restore(stage) => Ok(stage.push(delta, edge.is_some())),
            Stage::Pipeline(stage) => stage.push(delta, edge, results).await,
        }
    }
}

async fn incremental(
    checker: &Checker,
    delta: &str,
    results: &mut Results,
) -> Result<String, AbortCause> {
    if delta.is_empty() {
        return Ok(String::new());
    }
    let checked = checker.check_text(delta, None).await;
    results.merge(checked.results);
    Ok(rewritten(checked.verdict?).unwrap_or_else(|| delta.to_owned()))
}

/// Sends text at once and checks the text so far every `every` chunks, without holding the
/// stream while a check runs. The window of text so far is capped; what slid out of it has
/// been checked by an earlier sample.
pub(super) struct Sampled {
    checker: Checker,
    every: u32,
    cap: usize,
    window: String,
    since_launch: u32,
    dirty: bool,
    inflight: Option<InFlight>,
}

impl Sampled {
    async fn push(
        &mut self,
        delta: &str,
        edge: Option<Edge>,
        results: &mut Results,
    ) -> Result<String, AbortCause> {
        self.poll(results)?;
        if !delta.is_empty() {
            self.window.push_str(delta);
            self.dirty = true;
            if chars(&self.window) > self.cap {
                self.conclude(results).await?;
            }
            trim_front(&mut self.window, self.cap);
            self.since_launch = self.since_launch.saturating_add(1);
        }
        if edge == Some(Edge::End) {
            self.conclude(results).await?;
        } else if self.dirty && self.since_launch >= self.every && self.inflight.is_none() {
            self.launch();
        }
        Ok(delta.to_owned())
    }

    fn launch(&mut self) {
        let checker = self.checker.clone();
        let window = self.window.clone();
        self.inflight = Some(InFlight(tokio::spawn(async move {
            checker.check_text(&window, None).await
        })));
        self.since_launch = 0;
        self.dirty = false;
    }

    fn poll(&mut self, results: &mut Results) -> Result<(), AbortCause> {
        let Some(flight) = self.inflight.as_mut() else {
            return Ok(());
        };
        let Some(joined) = (&mut flight.0).now_or_never() else {
            return Ok(());
        };
        self.inflight = None;
        self.settle(joined, results)
    }

    fn settle(
        &self,
        joined: Result<Checked, tokio::task::JoinError>,
        results: &mut Results,
    ) -> Result<(), AbortCause> {
        let checked = joined.map_err(|_| self.checker.forced_closed())?;
        results.merge(checked.results);
        match rewritten(checked.verdict?) {
            Some(_) => Err(refused(LATE_EDIT_REASON)),
            None => Ok(()),
        }
    }

    async fn conclude(&mut self, results: &mut Results) -> Result<(), AbortCause> {
        if let Some(mut flight) = self.inflight.take() {
            let joined = (&mut flight.0).await;
            self.settle(joined, results)?;
        }
        if !self.dirty {
            return Ok(());
        }
        self.dirty = false;
        let checked = self.checker.check_text(&self.window, None).await;
        results.merge(checked.results);
        match rewritten(checked.verdict?) {
            Some(_) => Err(refused(LATE_EDIT_REASON)),
            None => Ok(()),
        }
    }
}

/// Holds each chunk until the text so far, which includes what was already sent, has been
/// checked. A rewrite may only change the new text.
pub(super) struct Buffer {
    checker: Checker,
    cap: usize,
    context: String,
}

impl Buffer {
    async fn push(&mut self, delta: &str, results: &mut Results) -> Result<String, AbortCause> {
        if delta.is_empty() {
            return Ok(String::new());
        }
        let window = [self.context.as_str(), delta].concat();
        let checked = self.checker.check_text(&window, None).await;
        results.merge(checked.results);
        let checked_text = rewritten(checked.verdict?).unwrap_or(window);
        let Some(new) = checked_text.strip_prefix(self.context.as_str()) else {
            return Err(refused(LATE_EDIT_REASON));
        };
        let new = new.to_owned();
        self.context = checked_text;
        trim_front(&mut self.context, self.cap);
        Ok(new)
    }
}

/// Always keeps the last `keep` characters back, so a rewrite can reach across chunks.
pub(super) struct Holdback {
    checker: Checker,
    keep: usize,
    tail: String,
}

impl Holdback {
    async fn push(
        &mut self,
        delta: &str,
        edge: Option<Edge>,
        results: &mut Results,
    ) -> Result<String, AbortCause> {
        if delta.is_empty() {
            return Ok(if edge.is_some() {
                std::mem::take(&mut self.tail)
            } else {
                String::new()
            });
        }
        let window = [self.tail.as_str(), delta].concat();
        let keep = u32::try_from(self.keep).unwrap_or(u32::MAX);
        let checked = self.checker.check_text(&window, Some(keep)).await;
        results.merge(checked.results);
        let new = rewritten(checked.verdict?).unwrap_or(window);
        let hold = if edge.is_some() { 0 } else { self.keep };
        let (out, tail) = split_chars(&new, chars(&new).saturating_sub(hold));
        let out = out.to_owned();
        self.tail = tail.to_owned();
        Ok(out)
    }
}

enum Collect {
    Whole,
    Prefix,
    Off,
}

/// Sends everything and checks the whole text once, when the message ends. It can flag the
/// result or end the stream with an error, never take back what was sent.
pub(super) struct EndOnly {
    checker: Checker,
    cap: usize,
    window: String,
    mode: Collect,
}

impl EndOnly {
    async fn push(
        &mut self,
        delta: &str,
        edge: Option<Edge>,
        results: &mut Results,
    ) -> Result<String, AbortCause> {
        self.collect(delta)?;
        if edge == Some(Edge::End) && !self.window.is_empty() {
            let mut checked = self.checker.check_text(&self.window, None).await;
            if matches!(checked.verdict, Ok(Some(_))) {
                for result in &mut checked.results {
                    if result.status == GuardrailStatus::Intervened {
                        result.status = GuardrailStatus::Flagged;
                    }
                }
            }
            results.merge(checked.results);
            checked.verdict?;
        }
        Ok(delta.to_owned())
    }

    fn collect(&mut self, delta: &str) -> Result<(), AbortCause> {
        if matches!(self.mode, Collect::Whole) {
            self.window.push_str(delta);
            if chars(&self.window) > self.cap {
                self.overflow()?;
            }
        }
        Ok(())
    }

    fn overflow(&mut self) -> Result<(), AbortCause> {
        match self.checker.overflow {
            OnOversize::FailClosed => return Err(self.checker.forced_closed()),
            OnOversize::EvaluatePrefix => {
                self.window = prefix(&self.window, self.cap).to_owned();
                self.mode = Collect::Prefix;
            }
            OnOversize::Skip => {
                self.window.clear();
                self.mode = Collect::Off;
            }
        }
        Ok(())
    }
}

/// Holds the whole message and sends it once the complete text has been checked.
pub(super) struct Full {
    checker: Checker,
    cap: usize,
    held: String,
    released: bool,
}

impl Full {
    async fn push(
        &mut self,
        delta: &str,
        edge: Option<Edge>,
        results: &mut Results,
    ) -> Result<String, AbortCause> {
        if self.released {
            return Ok(delta.to_owned());
        }
        self.held.push_str(delta);
        if self.held.is_empty() {
            return Ok(String::new());
        }
        let overflowed = chars(&self.held) > self.cap;
        if overflowed && self.checker.overflow == OnOversize::FailClosed {
            return Err(self.checker.forced_closed());
        }
        if !overflowed && edge != Some(Edge::End) {
            return Ok(String::new());
        }
        self.released = overflowed;
        let held = std::mem::take(&mut self.held);
        if overflowed && self.checker.overflow == OnOversize::Skip {
            return Ok(held);
        }
        let (head, rest) = split_chars(&held, self.cap);
        let checked = self.checker.check_text(head, None).await;
        results.merge(checked.results);
        let head = rewritten(checked.verdict?).unwrap_or_else(|| head.to_owned());
        Ok([head.as_str(), rest].concat())
    }
}

/// Holds the whole message and runs a policy's `post_call` pipeline over the complete text, so
/// nothing reaches the client before the pipeline's verdict. A pipeline cannot run on a part of the
/// text, so a message over the buffer limit ends the stream whatever the guardrails' oversize
/// policy says.
pub(super) struct PipelineFull {
    plugin: Arc<PipelinePlugin>,
    cap: usize,
    held: String,
}

impl PipelineFull {
    async fn push(
        &mut self,
        delta: &str,
        edge: Option<Edge>,
        results: &mut Results,
    ) -> Result<String, AbortCause> {
        self.held.push_str(delta);
        if self.held.is_empty() {
            return Ok(String::new());
        }
        if chars(&self.held) > self.cap {
            return Err(self.forced_closed());
        }
        if edge != Some(Edge::End) {
            return Ok(String::new());
        }
        let held = std::mem::take(&mut self.held);
        match self.plugin.check_text(&held).await {
            Ok(text) => Ok(text),
            Err(refusal) => {
                let (cause, stopper) = self.abort_of(refusal);
                results.stopped_by(stopper);
                Err(cause)
            }
        }
    }

    fn forced_closed(&self) -> AbortCause {
        AbortCause::Unavailable(Box::new(GuardrailRefusal {
            guardrail: self.plugin.first_guardrail(),
            error: GuardrailUnavailable {
                cause: DriverFailure::ForcedClosed,
            },
            retry_after: None,
        }))
    }

    /// The cause a pipeline's refusal ends the stream with, and the guardrail whose block it
    /// was. A refusal no guardrail gave is the pipeline's own block.
    fn abort_of(&self, refusal: PluginOutcome) -> (AbortCause, Option<GuardrailId>) {
        match refusal.action {
            PluginAction::Reject {
                detail: Some(RejectDetail::GuardrailBlocked(blocked)),
                ..
            } => {
                let blocked = *blocked;
                let stopper = blocked.guardrail.id;
                let cause = AbortCause::Blocked(Box::new(Blocked {
                    guardrail: blocked.guardrail.name,
                    reason: blocked.reason,
                    categories: blocked.categories,
                    detection: blocked.detection,
                    presentation: blocked.presentation,
                }));
                (cause, Some(stopper))
            }
            PluginAction::Reject {
                detail: Some(RejectDetail::GuardrailUnavailable(unavailable)),
                ..
            } => (
                AbortCause::Unavailable(Box::new(GuardrailRefusal {
                    guardrail: unavailable.guardrail,
                    error: unavailable.cause,
                    retry_after: unavailable.retry_after,
                })),
                None,
            ),
            PluginAction::Reject { message, .. } => (
                AbortCause::Blocked(Box::new(Blocked {
                    guardrail: self.plugin.policy().to_owned(),
                    reason: message,
                    categories: Vec::new(),
                    detection: None,
                    presentation: BlockPresentation::Error {
                        status: BlockStatus::BadRequest,
                    },
                })),
                None,
            ),
            PluginAction::Continue | PluginAction::Modify => (self.forced_closed(), None),
        }
    }
}

/// Puts back what a request was masked with, across chunk boundaries.
pub(super) struct Restore {
    keep: usize,
    vault: PiiVault,
    tail: String,
}

impl Restore {
    fn push(&mut self, delta: &str, flush: bool) -> String {
        let window = [self.tail.as_str(), delta].concat();
        let spans = self.vault.spans(&window);
        let mut cut = if flush || self.vault.is_empty() {
            window.len()
        } else {
            window
                .char_indices()
                .nth(chars(&window).saturating_sub(self.keep))
                .map_or(window.len(), |(byte, _)| byte)
        };
        if let Some(inside) = spans.iter().find(|s| s.start < cut && cut < s.end) {
            cut = inside.start;
        }
        let mut out = String::with_capacity(cut);
        let mut at = 0;
        for span in spans.iter().filter(|s| s.end <= cut) {
            out.push_str(window.get(at..span.start).unwrap_or_default());
            out.push_str(&span.original);
            at = span.end;
        }
        out.push_str(window.get(at..cut).unwrap_or_default());
        self.tail = window.get(cut..).unwrap_or_default().to_owned();
        out
    }
}
