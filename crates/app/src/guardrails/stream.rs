//! Streaming checks (design §8.20.2 streaming policies, §8.6 `on_stream_chunk`, §11). A
//! [`StreamGuard`] sits between the chunks the upstream produced and the frames the client
//! gets. Text goes through one stage per configured policy, per choice, so a rewrite or a mask
//! can reach across chunk boundaries. Tool-call arguments are never exposed chunk by chunk,
//! so the guard holds the stream from the first fragment on and checks the assembled call
//! before anything of it is sent. Every chunk it cannot classify is refused.
//!
//! Everything held is bounded by [`StreamLimits::max_buffer`]; going past it follows the
//! instance's `on_oversize` policy and defaults to refusing the stream.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use bytes::Bytes;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::input::{Direction, OnOversize, ScanScope};
use litellm_domain::guardrails::mounts::{FrozenGuardrailSet, MountSource};
use litellm_domain::guardrails::stream::{StreamPolicy, StreamPolicyError};
use litellm_domain::ids::{GuardrailId, ModelGroupId};
use litellm_ports::guardrail::{MAX_TOKEN_CHARS, PiiVault};
use litellm_ports::plugin::PluginSettlement;
use litellm_ports::provider::Protocol;
use tokio_util::sync::CancellationToken;

use super::chunk::{
    ChunkClass, ToolFragment, aggregate_body, classify_chunk, replace_aggregate_body,
};
use super::plugin::settlement_of;
use super::runner::{GuardrailInstance, GuardrailResult, GuardrailRunner};
pub use super::stage::{AbortCause, LATE_EDIT_REASON, TOOL_EDIT_REASON};
use super::stage::{Checker, Edge, Plan, Results, Stage, refused};
use super::verdicts::VerdictRecorder;
use super::view::{
    AssembledToolCall, ChunkText, GuardrailProtocolUnsupported, GuardrailView, require_view,
    tool_calls_input,
};
use crate::policy::pipeline::PipelinePlugin;

/// The most choices, candidates or outputs one stream may carry text for.
pub const MAX_LANES: usize = 64;

pub const UNKNOWN_CHUNK_REASON: &str =
    "the response stream carries content this guardrail cannot scan";
const CANNOT_CARRY_REASON: &str = "a stream chunk could not carry the checked text";
const LANES_REASON: &str = "the response stream carries more choices than a guardrail can follow";
/// Why a stream that carries a tool call ends under a `post_call` pipeline: the pipeline reads text
/// only, so it cannot check the call and the call must not pass unchecked.
pub const PIPELINE_TOOL_REASON: &str =
    "the response stream carries a tool call, which a post_call policy pipeline cannot inspect";

/// One strategy for a group of guardrails mounted on the stream.
pub enum StageSpec {
    Checked {
        set: FrozenGuardrailSet,
        policy: StreamPolicy,
        requires_full_response: bool,
        full_buffer_limit: Option<usize>,
    },
    /// Puts back the text the request was masked with, holding back `holdback_chars` so a token
    /// split across chunks is still found. The request's checks fill the vault before the first
    /// chunk, and no token is longer than [`MAX_TOKEN_CHARS`].
    Reversible {
        holdback_chars: u32,
        vault: PiiVault,
    },
    /// Holds the whole message, up to the buffer limit, and runs a policy's `post_call` pipeline
    /// over it before any of it is sent.
    Pipeline { plugin: Arc<PipelinePlugin> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamLimits {
    /// Characters of text and bytes of chunks the guard may hold, per buffer.
    pub max_buffer: usize,
}

pub struct StreamGuardConfig {
    pub protocol: Protocol,
    pub runner: Arc<GuardrailRunner>,
    pub instances: Arc<BTreeMap<GuardrailId, GuardrailInstance>>,
    pub stages: Vec<StageSpec>,
    pub model: ModelGroupId,
    pub limits: StreamLimits,
    pub upstream: CancellationToken,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StreamGuardError {
    #[error(transparent)]
    Protocol(#[from] GuardrailProtocolUnsupported),
    #[error(transparent)]
    Policy(#[from] StreamPolicyError),
    #[error("a stream stage has no guardrail")]
    EmptyStage,
    #[error("the stream buffer limit must be positive")]
    ZeroBuffer,
    #[error("a guardrail needs the full response, which a stream only gets with a buffer limit")]
    FullBufferRequired,
    #[error("holdback of {holdback} characters is above the buffer limit of {limit}")]
    HoldbackAboveLimit { holdback: usize, limit: usize },
    #[error("holdback of {holdback} characters cannot cover a token of {longest} characters")]
    HoldbackShorterThanToken { holdback: usize, longest: usize },
    #[error("a reversible policy is a vault stage, not a stage of guardrail checks")]
    ReversibleNeedsVault,
}

impl StreamGuardError {
    pub const STATUS: u16 = 400;
}

/// A guardrail stopped the stream. `emitted` says whether any frame had already been handed to
/// the caller: when not, the call can still fail with a real HTTP status, otherwise the stream
/// can only end with the protocol's error event and settle as aborted by a plugin.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("the stream was stopped by a guardrail")]
pub struct StreamAbort {
    pub cause: AbortCause,
    pub emitted: bool,
    /// The guardrail whose check stopped the stream; `None` when the stream itself could not be
    /// carried or scanned.
    pub guardrail: Option<GuardrailId>,
}

struct Lane {
    stages: Vec<Stage>,
    template: Option<Bytes>,
}

#[derive(Default)]
struct Pending {
    id: Option<String>,
    name: Option<String>,
    arguments: String,
    whole: bool,
}

/// What a stream sent after its first tool-call fragment, until the calls are checked.
#[derive(Default)]
struct Hold {
    queued: Vec<Bytes>,
    bytes: usize,
    calls: BTreeMap<String, Pending>,
}

impl Hold {
    fn absorb(&mut self, fragments: Vec<ToolFragment>) {
        for fragment in fragments {
            let key = if fragment.whole {
                format!("{}#{}", fragment.key, self.calls.len())
            } else {
                fragment.key
            };
            let call = self.calls.entry(key).or_default();
            call.whole = fragment.whole;
            if fragment.id.is_some() {
                call.id = fragment.id;
            }
            if fragment.name.is_some() {
                call.name = fragment.name;
            }
            call.arguments.push_str(&fragment.text);
        }
    }

    /// The keys of calls assembled from fragments, which later fragments may continue.
    fn open_keys(&self) -> impl Iterator<Item = &String> {
        self.calls
            .iter()
            .filter(|(_, call)| !call.whole)
            .map(|(key, _)| key)
    }

    fn queue(&mut self, chunk: Bytes) {
        self.bytes = self.bytes.saturating_add(chunk.len());
        self.queued.push(chunk);
    }

    fn assembled(&self) -> Vec<AssembledToolCall> {
        self.calls
            .iter()
            .map(|(key, call)| AssembledToolCall {
                key: key.clone(),
                id: call.id.clone(),
                name: call.name.clone().unwrap_or_default(),
                arguments: call.arguments.clone(),
            })
            .collect()
    }
}

pub struct StreamGuard {
    protocol: Protocol,
    view: Box<dyn GuardrailView>,
    plans: Vec<Plan>,
    checkers: Vec<Checker>,
    lanes: BTreeMap<u32, Lane>,
    pipeline: bool,
    hold: Option<Hold>,
    degraded: BTreeSet<String>,
    results: Results,
    limits: StreamLimits,
    overflow: OnOversize,
    skip_unknown: bool,
    model: ModelGroupId,
    upstream: CancellationToken,
    emitted: bool,
    ended: bool,
    recording: Option<StreamRecording>,
}

/// Where a stream guard writes what its checks ended with, once the stream is over (a finished,
/// stopped or abandoned stream alike): the request's verdict recorder and the sources each checked
/// guardrail was mounted from.
#[derive(Clone)]
pub struct StreamRecording {
    pub recorder: VerdictRecorder,
    pub sources: BTreeMap<GuardrailId, Vec<MountSource>>,
}

impl Drop for StreamGuard {
    fn drop(&mut self) {
        let Some(recording) = &self.recording else {
            return;
        };
        let verdicts = self
            .results
            .all()
            .iter()
            .map(|result| {
                let sources = recording
                    .sources
                    .get(&result.guardrail)
                    .cloned()
                    .unwrap_or_default();
                recording.recorder.verdict(Mode::PostCall, result, sources)
            })
            .collect();
        recording.recorder.spawn(verdicts);
    }
}

struct Env {
    runner: Arc<GuardrailRunner>,
    instances: Arc<BTreeMap<GuardrailId, GuardrailInstance>>,
    model: ModelGroupId,
    limits: StreamLimits,
}

fn severity(policy: OnOversize) -> u8 {
    match policy {
        OnOversize::FailClosed => 2,
        OnOversize::EvaluatePrefix => 1,
        OnOversize::Skip => 0,
    }
}

impl Env {
    fn checker(&self, set: FrozenGuardrailSet) -> Result<Checker, StreamGuardError> {
        let first = set
            .members()
            .first()
            .map(|member| member.guardrail)
            .ok_or(StreamGuardError::EmptyStage)?;
        let overflow = set
            .members()
            .iter()
            .map(|member| {
                self.instances
                    .get(&member.guardrail)
                    .map_or(OnOversize::FailClosed, |i| i.scan.on_oversize)
            })
            .max_by_key(|policy| severity(*policy))
            .unwrap_or(OnOversize::FailClosed);
        Ok(Checker {
            runner: Arc::clone(&self.runner),
            instances: Arc::clone(&self.instances),
            set: Arc::new(set),
            model: self.model,
            first,
            overflow,
        })
    }

    fn holdback(&self, chars: u32) -> Result<usize, StreamGuardError> {
        let keep = usize::try_from(chars).unwrap_or(usize::MAX);
        if keep > self.limits.max_buffer {
            return Err(StreamGuardError::HoldbackAboveLimit {
                holdback: keep,
                limit: self.limits.max_buffer,
            });
        }
        Ok(keep)
    }

    fn plan(&self, spec: StageSpec) -> Result<Plan, StreamGuardError> {
        match spec {
            StageSpec::Reversible {
                holdback_chars,
                vault,
            } => {
                StreamPolicy::Reversible { holdback_chars }.validate()?;
                let keep = self.holdback(holdback_chars)?;
                if keep < MAX_TOKEN_CHARS {
                    return Err(StreamGuardError::HoldbackShorterThanToken {
                        holdback: keep,
                        longest: MAX_TOKEN_CHARS,
                    });
                }
                Ok(Plan::Restore { keep, vault })
            }
            StageSpec::Pipeline { plugin } => Ok(Plan::Pipeline {
                plugin,
                cap: self.limits.max_buffer,
            }),
            StageSpec::Checked {
                set,
                policy,
                requires_full_response,
                full_buffer_limit,
            } => {
                let policy = policy.validate()?;
                let checker = self.checker(set)?;
                if requires_full_response {
                    let cap = full_buffer_limit
                        .filter(|limit| *limit > 0)
                        .ok_or(StreamGuardError::FullBufferRequired)?;
                    return Ok(Plan::Full { checker, cap });
                }
                let cap = self.limits.max_buffer;
                match policy {
                    StreamPolicy::Sampled { every } => Ok(Plan::Sampled {
                        checker,
                        every,
                        cap,
                    }),
                    StreamPolicy::BufferUntilModerated => Ok(Plan::Buffer { checker, cap }),
                    StreamPolicy::Holdback { chars } => Ok(Plan::Holdback {
                        checker,
                        keep: self.holdback(chars)?,
                    }),
                    StreamPolicy::EndOfStreamOnly => Ok(Plan::EndOnly { checker, cap }),
                    StreamPolicy::IncrementalDiff => Ok(Plan::Incremental { checker }),
                    StreamPolicy::Reversible { .. } => Err(StreamGuardError::ReversibleNeedsVault),
                }
            }
        }
    }
}

impl StreamGuard {
    pub fn new(config: StreamGuardConfig) -> Result<StreamGuard, StreamGuardError> {
        let view = require_view(config.protocol)?;
        if config.limits.max_buffer == 0 {
            return Err(StreamGuardError::ZeroBuffer);
        }
        let env = Env {
            runner: config.runner,
            instances: config.instances,
            model: config.model,
            limits: config.limits,
        };
        let plans = config
            .stages
            .into_iter()
            .map(|spec| env.plan(spec))
            .collect::<Result<Vec<Plan>, StreamGuardError>>()?;
        let pipeline = plans
            .iter()
            .any(|plan| matches!(plan, Plan::Pipeline { .. }));
        let checkers: Vec<Checker> = plans.iter().filter_map(Plan::checker).cloned().collect();
        let overflow = checkers
            .iter()
            .map(|checker| checker.overflow)
            .max_by_key(|policy| severity(*policy))
            .unwrap_or(OnOversize::FailClosed);
        let skip_unknown = checkers.iter().all(|checker| {
            checker.set.members().iter().all(|member| {
                env.instances
                    .get(&member.guardrail)
                    .is_some_and(|i| i.scan.skip_unscannable_attachments)
            })
        });
        Ok(StreamGuard {
            protocol: config.protocol,
            view,
            plans,
            checkers,
            lanes: BTreeMap::new(),
            pipeline,
            hold: None,
            degraded: BTreeSet::new(),
            results: Results::default(),
            limits: config.limits,
            overflow,
            skip_unknown,
            model: config.model,
            upstream: config.upstream,
            emitted: false,
            ended: false,
            recording: None,
        })
    }

    /// Records the results of the stream's checks as verdicts when the guard is dropped.
    pub fn with_recording(mut self, recording: StreamRecording) -> StreamGuard {
        self.recording = Some(recording);
        self
    }

    /// The most severe result each guardrail reached over the whole stream.
    pub fn results(&self) -> Vec<GuardrailResult> {
        self.results.all()
    }

    /// What the checks of each guardrail cost so far, whether the stream finished or a guardrail
    /// or the client stopped it: the units of every check that ended, for the settlement of a
    /// streamed check. A guardrail that was never checked has no entry.
    pub fn settlements(&self) -> Vec<(GuardrailId, PluginSettlement)> {
        self.results
            .all()
            .iter()
            .map(|result| {
                (
                    result.guardrail,
                    settlement_of(std::slice::from_ref(result)),
                )
            })
            .collect()
    }

    /// The frames that may be sent for one chunk, none while text or a tool call is held.
    pub async fn push(&mut self, chunk: Bytes) -> Result<Vec<Bytes>, StreamAbort> {
        if self.ended {
            return Ok(Vec::new());
        }
        let outcome = self.step(chunk).await;
        self.settle(outcome)
    }

    /// The upstream finished: sends what is still held. A check that fails here stops the final
    /// success event.
    pub async fn finish(&mut self) -> Result<Vec<Bytes>, StreamAbort> {
        if self.ended {
            return Ok(Vec::new());
        }
        let outcome = self.close().await;
        let settled = self.settle(outcome);
        self.ended = true;
        settled
    }

    fn settle(
        &mut self,
        outcome: Result<Vec<Bytes>, AbortCause>,
    ) -> Result<Vec<Bytes>, StreamAbort> {
        match outcome {
            Ok(frames) => {
                self.emitted |= !frames.is_empty();
                Ok(frames)
            }
            Err(cause) => {
                self.ended = true;
                self.upstream.cancel();
                tracing::warn!(emitted = self.emitted, "a guardrail stopped the stream");
                let guardrail = match &cause {
                    AbortCause::Unavailable(refusal) => Some(refusal.guardrail),
                    AbortCause::Blocked(_) => self.results.stopper(),
                };
                Err(StreamAbort {
                    cause,
                    emitted: self.emitted,
                    guardrail,
                })
            }
        }
    }

    async fn close(&mut self) -> Result<Vec<Bytes>, AbortCause> {
        let mut frames = self.release(true).await?;
        frames.extend(self.flush_lanes(None, Edge::End).await?);
        Ok(frames)
    }

    async fn step(&mut self, chunk: Bytes) -> Result<Vec<Bytes>, AbortCause> {
        let class = classify_chunk(self.protocol, &chunk);
        if self.pipeline && matches!(class, ChunkClass::Tool { .. }) {
            return Err(refused(PIPELINE_TOOL_REASON));
        }
        let starts_hold = !self.checkers.is_empty()
            && matches!(&class, ChunkClass::Tool { fragments, .. }
                if fragments.iter().any(|f| f.whole || !self.degraded.contains(&f.key)));
        if self.hold.is_none() && !starts_hold {
            return self.dispatch(chunk, class).await;
        }
        self.holding(chunk, class).await
    }

    async fn dispatch(
        &mut self,
        chunk: Bytes,
        class: ChunkClass,
    ) -> Result<Vec<Bytes>, AbortCause> {
        match class {
            ChunkClass::Unknown => self.unknown(chunk),
            ChunkClass::Inert => Ok(vec![chunk]),
            ChunkClass::Text(text) => self.text(chunk, &text).await,
            ChunkClass::Tool {
                text: Some(text), ..
            } => self.text(chunk, &text).await,
            ChunkClass::Tool { text: None, .. } => Ok(vec![chunk]),
            ChunkClass::BlockEnd => {
                let mut frames = self.flush_lanes(None, Edge::Block).await?;
                frames.push(chunk);
                Ok(frames)
            }
            ChunkClass::Aggregate { finished } => self.aggregate(chunk, finished).await,
        }
    }

    fn unknown(&self, chunk: Bytes) -> Result<Vec<Bytes>, AbortCause> {
        if !self.skip_unknown {
            return Err(refused(UNKNOWN_CHUNK_REASON));
        }
        tracing::warn!("a stream chunk was sent without being scanned");
        Ok(vec![chunk])
    }

    async fn holding(&mut self, chunk: Bytes, class: ChunkClass) -> Result<Vec<Bytes>, AbortCause> {
        match class {
            ChunkClass::Unknown if !self.skip_unknown => Err(refused(UNKNOWN_CHUNK_REASON)),
            ChunkClass::Text(text) if text.finished => self.release_before(chunk).await,
            ChunkClass::Aggregate { finished: true } => self.release_before(chunk).await,
            ChunkClass::Tool { fragments, text } => {
                let finished = text.is_some_and(|t| t.finished);
                self.hold
                    .get_or_insert_with(Hold::default)
                    .absorb(fragments);
                self.enqueue(chunk, finished).await
            }
            ChunkClass::Unknown
            | ChunkClass::Text(_)
            | ChunkClass::Inert
            | ChunkClass::BlockEnd
            | ChunkClass::Aggregate { finished: false } => self.enqueue(chunk, false).await,
        }
    }

    async fn release_before(&mut self, chunk: Bytes) -> Result<Vec<Bytes>, AbortCause> {
        let mut frames = self.release(true).await?;
        let class = classify_chunk(self.protocol, &chunk);
        frames.extend(self.dispatch(chunk, class).await?);
        Ok(frames)
    }

    async fn enqueue(&mut self, chunk: Bytes, finished: bool) -> Result<Vec<Bytes>, AbortCause> {
        let hold = self.hold.get_or_insert_with(Hold::default);
        hold.queue(chunk);
        if hold.bytes > self.limits.max_buffer {
            return self.overflow_hold().await;
        }
        if finished {
            return self.release(true).await;
        }
        Ok(Vec::new())
    }

    /// A call that passed the buffer limit stays unchecked to its end, and only that call: the
    /// next call of the stream is held and checked as usual.
    fn degrade(&mut self) {
        if let Some(hold) = &self.hold {
            self.degraded.extend(hold.open_keys().cloned());
        }
    }

    async fn overflow_hold(&mut self) -> Result<Vec<Bytes>, AbortCause> {
        match self.overflow {
            OnOversize::FailClosed => Err(self
                .checkers
                .first()
                .map_or_else(|| refused(CANNOT_CARRY_REASON), Checker::forced_closed)),
            OnOversize::EvaluatePrefix => {
                tracing::warn!(
                    "held tool call arguments passed the buffer limit, checking what was assembled"
                );
                self.degrade();
                self.release(true).await
            }
            OnOversize::Skip => {
                tracing::warn!(
                    "held tool call arguments passed the buffer limit, sending them unchecked"
                );
                self.degrade();
                self.release(false).await
            }
        }
    }

    async fn release(&mut self, check: bool) -> Result<Vec<Bytes>, AbortCause> {
        let Some(hold) = self.hold.take() else {
            return Ok(Vec::new());
        };
        if check {
            self.check_tools(&hold.assembled()).await?;
        }
        let mut frames = Vec::new();
        for chunk in hold.queued {
            let class = classify_chunk(self.protocol, &chunk);
            frames.extend(self.dispatch(chunk, class).await?);
        }
        Ok(frames)
    }

    async fn check_tools(&mut self, calls: &[AssembledToolCall]) -> Result<(), AbortCause> {
        if calls.is_empty() {
            return Ok(());
        }
        let input = tool_calls_input(calls, self.model);
        for checker in self.checkers.clone() {
            let checked = checker.run(&input).await;
            self.results.merge(checked.results);
            if checked.verdict?.is_some() {
                return Err(refused(TOOL_EDIT_REASON));
            }
        }
        Ok(())
    }

    async fn text(&mut self, chunk: Bytes, text: &ChunkText) -> Result<Vec<Bytes>, AbortCause> {
        let edge = text.finished.then_some(Edge::End);
        if text.finished {
            self.degraded.clear();
        }
        let mut frames = if text.finished {
            self.flush_lanes(Some(text.index), Edge::End).await?
        } else {
            Vec::new()
        };
        let out = self.through(text.index, &text.delta, edge).await?;
        if !text.delta.is_empty()
            && !text.finished
            && let Some(lane) = self.lanes.get_mut(&text.index)
        {
            lane.template = Some(chunk.clone());
        }
        frames.extend(self.carry(chunk, text, out)?);
        Ok(frames)
    }

    fn carry(&self, chunk: Bytes, text: &ChunkText, out: String) -> Result<Vec<Bytes>, AbortCause> {
        if out == text.delta {
            return Ok(vec![chunk]);
        }
        if text.delta.is_empty() {
            return Ok(vec![self.carrier(text.index, &out)?, chunk]);
        }
        // A pipeline holds the whole text until its verdict: no frame of the held text goes out
        // before it, not even an empty one, so a refusal at the verdict can still be a status. The
        // text is released later through the lane's template.
        if self.pipeline && out.is_empty() && !text.finished {
            return Ok(Vec::new());
        }
        let rewritten = self
            .view
            .rewrite_chunk(&chunk, &out)
            .map_err(|_| refused(CANNOT_CARRY_REASON))?;
        Ok(vec![rewritten])
    }

    async fn through(
        &mut self,
        index: u32,
        delta: &str,
        edge: Option<Edge>,
    ) -> Result<String, AbortCause> {
        let known = self.lanes.contains_key(&index);
        if !known && delta.is_empty() {
            return Ok(String::new());
        }
        if !known && self.lanes.len() >= MAX_LANES {
            return Err(refused(LANES_REASON));
        }
        let plans = &self.plans;
        let lane = self.lanes.entry(index).or_insert_with(|| Lane {
            stages: plans.iter().map(Plan::stage).collect(),
            template: None,
        });
        let mut text = delta.to_owned();
        for stage in &mut lane.stages {
            text = stage.push(&text, edge, &mut self.results).await?;
        }
        Ok(text)
    }

    async fn flush_lanes(
        &mut self,
        except: Option<u32>,
        edge: Edge,
    ) -> Result<Vec<Bytes>, AbortCause> {
        let indexes: Vec<u32> = self
            .lanes
            .keys()
            .copied()
            .filter(|index| Some(*index) != except)
            .collect();
        let mut frames = Vec::new();
        for index in indexes {
            let out = self.through(index, "", Some(edge)).await?;
            if !out.is_empty() {
                frames.push(self.carrier(index, &out)?);
            }
        }
        Ok(frames)
    }

    fn carrier(&self, index: u32, text: &str) -> Result<Bytes, AbortCause> {
        let template = self
            .lanes
            .get(&index)
            .and_then(|lane| lane.template.as_ref())
            .ok_or_else(|| refused(CANNOT_CARRY_REASON))?;
        self.view
            .rewrite_chunk(template, text)
            .map_err(|_| refused(CANNOT_CARRY_REASON))
    }

    async fn aggregate(&mut self, chunk: Bytes, finished: bool) -> Result<Vec<Bytes>, AbortCause> {
        let edge = if finished { Edge::End } else { Edge::Block };
        if finished {
            self.degraded.clear();
        }
        let mut frames = self.flush_lanes(None, edge).await?;
        frames.push(self.check_aggregate(chunk).await?);
        Ok(frames)
    }

    /// Checks the output a Responses event repeats and writes any rewrite back into it.
    async fn check_aggregate(&mut self, chunk: Bytes) -> Result<Bytes, AbortCause> {
        let Some(mut body) = aggregate_body(&chunk) else {
            return Ok(chunk);
        };
        let original = body.clone();
        if self.pipeline {
            let input = self.view.extract(
                &body,
                Direction::Response,
                &ScanScope::default(),
                self.model,
            );
            if !input.tool_calls.is_empty() {
                return Err(refused(PIPELINE_TOOL_REASON));
            }
        }
        for checker in self.checkers.clone() {
            let input = self.view.extract(
                &body,
                Direction::Response,
                &ScanScope::default(),
                self.model,
            );
            if !input.unscannable.is_empty() && !self.skip_unknown {
                return Err(refused(UNKNOWN_CHUNK_REASON));
            }
            if input.texts.is_empty() && input.tool_calls.is_empty() {
                continue;
            }
            let checked = checker.run(&input).await;
            self.results.merge(checked.results);
            if let Some(edits) = checked.verdict? {
                self.view
                    .apply(&mut body, &edits)
                    .map_err(|_| refused(CANNOT_CARRY_REASON))?;
            }
        }
        if body == original {
            return Ok(chunk);
        }
        replace_aggregate_body(&chunk, &body).map_err(|_| refused(CANNOT_CARRY_REASON))
    }
}
