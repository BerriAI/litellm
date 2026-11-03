//! `/v1/embeddings` (design §7.2, §8.18.3): the batches an input list divides into, their merge
//! and the encoding conversion, the endpoint, and the fan-out of a call whose inputs outnumber
//! what a deployment takes at once. A fanned-out call is admitted in one transaction with a root
//! operation (part 0, no upstream call) and one operation per part; every part is called and
//! settled on its own, and one failed part fails the whole request while the parts that
//! succeeded stay billed.

use std::num::NonZeroU32;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures_util::{StreamExt, stream};
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::models::ResolvedModel;
use litellm_domain::billing::{CallEnd, Slot};
use litellm_domain::controls::MockControls;
use litellm_domain::ids::{ModelGroupId, RequestId};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::commit::EventKind;
use litellm_domain::router::policy::DeploymentParams;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_ports::billing::{OperationKey, SettleItem};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, CallResult, Capabilities, DeploymentView, FrozenBody, Outcome, Protocol, ProviderId,
    ProviderPorts, UpstreamError,
};
use litellm_protocol::Extra;
use litellm_protocol::embeddings::{
    Embedding, EncodingFormat, Input, Request, Response, Usage as WireUsage, Vector,
};
use serde_json::json;
use tokio_util::sync::CancellationToken;

use super::attempt::{AttemptEnd, Opened, Prepared, Served, Stop, Success};
use super::pipeline::{CallPipeline, Frozen, deployment_url, frozen_request, plugin_error};
use super::settle::{Admitted, failed, settle_with_retries, tokens_of};
use super::{CallEndpoint, InferenceConfig};
use crate::admission::{CallPlan, PlannedOp};
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::router::{AttemptFailure, InFlight, group_deployments};

/// The inputs of a request, each text or token array counting as one.
fn input_count(input: &Input) -> usize {
    match input {
        Input::Text(_) | Input::Tokens(_) => 1,
        Input::Texts(texts) => texts.len(),
        Input::TokenArrays(arrays) => arrays.len(),
    }
}

/// The inputs `range` selects; a single text or token array is never divided.
fn slice(input: &Input, range: Range<usize>) -> Input {
    let (start, len) = (range.start, range.len());
    match input {
        Input::Text(_) | Input::Tokens(_) => input.clone(),
        Input::Texts(texts) => Input::Texts(texts.iter().skip(start).take(len).cloned().collect()),
        Input::TokenArrays(arrays) => {
            Input::TokenArrays(arrays.iter().skip(start).take(len).cloned().collect())
        }
    }
}

/// The ranges `inputs` inputs divide into when a call takes `max_batch` at most. A batch size of
/// zero is read as one.
pub fn split(inputs: usize, max_batch: u32) -> Vec<Range<usize>> {
    let size = usize::try_from(max_batch).unwrap_or(usize::MAX).max(1);
    (0..inputs)
        .step_by(size)
        .map(|start| start..start.saturating_add(size).min(inputs))
        .collect()
}

/// The most inputs one call to a deployment takes: the adapter's `max_batch`, which the
/// deployment's `embeddings_max_batch` may only lower (D45).
pub fn effective_batch(caps: &Capabilities, params: &DeploymentParams) -> Option<NonZeroU32> {
    let adapter = caps
        .max_batch
        .map(|batch| NonZeroU32::new(batch).unwrap_or(NonZeroU32::MIN));
    match (adapter, params.embeddings_max_batch) {
        (Some(adapter), Some(deployment)) => Some(adapter.min(deployment)),
        (adapter, deployment) => adapter.or(deployment),
    }
}

fn sum(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.saturating_add(b)),
        (a, b) => a.or(b),
    }
}

/// The embeddings of one part with their indexes moved to where the part's inputs stand in the
/// request; `None` when the part answers a different number of inputs than it was asked.
fn renumbered(range: &Range<usize>, data: Vec<Embedding>) -> Option<Vec<Embedding>> {
    if data.len() != range.len() {
        return None;
    }
    data.into_iter()
        .zip(range.clone())
        .map(|(embedding, position)| {
            Some(Embedding {
                index: u32::try_from(position).ok()?,
                ..embedding
            })
        })
        .collect()
}

/// The response of the whole request from its parts: the embeddings in input order, the usage
/// summed. `None` when the ranges do not cover the inputs without a gap or an overlap, or a part
/// answers another number of inputs than its range holds.
pub fn merge(parts: Vec<(Range<usize>, Response)>) -> Option<Response> {
    let mut parts = parts;
    parts.sort_by_key(|(range, _)| range.start);
    let contiguous = parts.iter().try_fold(0usize, |end, (range, _)| {
        (range.start == end).then_some(range.end)
    })?;
    let (_, first) = parts.first()?;
    let (object, model, extra) = (
        first.object.clone(),
        first.model.clone(),
        first.extra.clone(),
    );
    let usage = parts
        .iter()
        .fold((None, None), |(prompt, total), (_, part)| {
            (
                sum(prompt, part.usage.prompt_tokens),
                sum(total, part.usage.total_tokens),
            )
        });
    let data: Vec<Embedding> = parts
        .into_iter()
        .map(|(range, part)| renumbered(&range, part.data))
        .collect::<Option<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    (data.len() == contiguous).then_some(Response {
        object,
        data,
        model,
        usage: WireUsage {
            prompt_tokens: usage.0,
            total_tokens: usage.1,
            extra: Extra::new(),
        },
        extra,
    })
}

fn decode_floats(text: &str) -> Option<Vec<f64>> {
    let bytes = STANDARD.decode(text).ok()?;
    let (words, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return None;
    }
    words
        .iter()
        .map(|word| {
            let float = f32::from_le_bytes(*word);
            float
                .is_finite()
                .then(|| float.to_string().parse::<f64>().ok())
                .flatten()
        })
        .collect()
}

fn encode_floats(floats: &[f64]) -> String {
    let bytes: Vec<u8> = floats
        .iter()
        .flat_map(|float| (*float as f32).to_le_bytes())
        .collect();
    STANDARD.encode(bytes)
}

fn convert_vector(vector: Vector, want: EncodingFormat) -> Option<Vector> {
    match (vector, want) {
        (vector @ Vector::Floats(_), EncodingFormat::Float)
        | (vector @ Vector::Base64(_), EncodingFormat::Base64) => Some(vector),
        (Vector::Floats(floats), EncodingFormat::Base64) => {
            Some(Vector::Base64(encode_floats(&floats)))
        }
        (Vector::Base64(text), EncodingFormat::Float) => decode_floats(&text).map(Vector::Floats),
    }
}

/// The response with every embedding in the encoding the client asked for (design §7.2: the app
/// converts between `base64` and `float`). `None` when a vector cannot be read.
pub fn convert_encoding(response: Response, want: EncodingFormat) -> Option<Response> {
    let data = response
        .data
        .into_iter()
        .map(|embedding| {
            let Embedding {
                object,
                index,
                embedding,
                extra,
            } = embedding;
            convert_vector(embedding, want).map(|embedding| Embedding {
                object,
                index,
                embedding,
                extra,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    Some(Response { data, ..response })
}

fn malformed() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Server,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: true,
    }
}

/// The chunk of a call that never streams.
#[derive(serde::Serialize)]
pub enum Never {}

pub struct EmbeddingsEndpoint;

impl CallEndpoint for EmbeddingsEndpoint {
    type Req = Request;
    type Resp = Response;
    type Chunk = Never;
    const PROTOCOL: Protocol = Protocol::Embeddings;
    const DONE: Option<&'static [u8]> = None;
    const BATCHED: bool = true;
    const GENERATES: bool = false;

    fn model(req: &Request) -> &str {
        &req.model
    }

    fn max_tokens(_: &Request) -> Option<u64> {
        None
    }

    fn n(_: &Request) -> u32 {
        1
    }

    fn stream(_: &Request) -> bool {
        false
    }

    fn output_cap_param(_: &Request) -> &'static str {
        "max_tokens"
    }

    fn set_output_cap(_: &mut Request, _: u64, _: &str) {}

    fn frozen_body(req: &Request) -> FrozenBody {
        FrozenBody::Embeddings(req.clone())
    }

    fn identities(req: &Request) -> RequestIdentities {
        RequestIdentities {
            header: None,
            body_user: req.user.clone(),
            anthropic_user_id: None,
            safety_identifier: None,
        }
    }

    fn prefix_messages(req: &Request) -> Vec<Vec<u8>> {
        serde_json::to_vec(&req.input).into_iter().collect()
    }

    fn estimate_text(req: &Request) -> String {
        serde_json::to_string(&req.input).unwrap_or_default()
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, Request>,
    ) -> Option<CallResult<'a, Response, Never>> {
        let want = call
            .request
            .encoding_format
            .unwrap_or(EncodingFormat::Float);
        ports
            .embeddings
            .as_ref()
            .map(|port| -> CallResult<'a, _, _> {
                let embedded = port.embed(call);
                Box::pin(async move {
                    let (response, usage) = embedded.await?;
                    let response = convert_encoding(response, want).ok_or_else(malformed)?;
                    Ok(Outcome::Complete(response, usage))
                })
            })
    }

    fn kind(chunk: &Never) -> EventKind {
        match *chunk {}
    }

    fn event_name(chunk: &Never) -> Option<String> {
        match *chunk {}
    }

    fn generated_text(chunk: &Never, _: &mut String) {
        match *chunk {}
    }

    fn observed_input(chunk: &Never) -> Option<u64> {
        match *chunk {}
    }

    fn requested_usage(_: &Request) -> bool {
        false
    }

    fn inject_usage(_: &mut Request) {}

    fn strip_usage(chunk: Never) -> Option<Never> {
        match chunk {}
    }

    fn check(req: &Request, cfg: &InferenceConfig) -> Result<(), String> {
        let inputs = input_count(&req.input);
        if inputs == 0 {
            return Err("the request has no input".to_owned());
        }
        let limit = usize::try_from(cfg.embeddings_max_inputs).unwrap_or(usize::MAX);
        if inputs > limit {
            return Err(format!(
                "the request has more than {} inputs",
                cfg.embeddings_max_inputs
            ));
        }
        Ok(())
    }

    fn capacity(caps: &Capabilities, params: &DeploymentParams) -> Option<NonZeroU32> {
        effective_batch(caps, params)
    }

    fn parts(req: &Request, capacity: Option<NonZeroU32>) -> Vec<Range<usize>> {
        capacity
            .map(|capacity| split(input_count(&req.input), capacity.get()))
            .unwrap_or_default()
    }

    fn part(req: &Request, range: Range<usize>) -> Request {
        Request {
            input: slice(&req.input, range),
            ..req.clone()
        }
    }

    fn merge(parts: Vec<(Range<usize>, Response)>) -> Option<Response> {
        merge(parts)
    }

    /// One zero vector whatever the request holds: the mock control does not see the request.
    fn mock_response(
        model: &str,
        _: &MockControls,
        _: &str,
        _: u64,
    ) -> Result<Response, serde_json::Error> {
        serde_json::from_value(json!({
            "object": "list",
            "data": [{ "object": "embedding", "index": 0, "embedding": [0.0] }],
            "model": model,
            "usage": { "prompt_tokens": 0, "total_tokens": 0 },
        }))
    }

    fn mock_chunks(
        _: &str,
        _: &MockControls,
        _: &str,
        _: u64,
    ) -> Result<Vec<Never>, serde_json::Error> {
        Ok(Vec::new())
    }
}

/// The usage of a fanned-out call: what its parts used, summed. An embeddings call bills input
/// tokens and counts as one request.
fn total_usage<'a>(usages: impl Iterator<Item = &'a Usage>) -> Usage {
    usages.fold(Usage::default(), |total, usage| Usage {
        input_uncached: total.input_uncached.saturating_add(usage.input_uncached),
        requests: total.requests.saturating_add(usage.requests),
        usage_source: match (total.usage_source, usage.usage_source) {
            (UsageSource::Upstream, UsageSource::Upstream) => UsageSource::Upstream,
            _ => UsageSource::Estimated,
        },
        ..total
    })
}

/// How one part of a fanned-out call ended.
enum PartEnd<R> {
    Done(R, Usage),
    Failed(UpstreamError),
    /// Never called: an earlier part failed or the client was gone.
    Skipped,
}

/// A routed and admitted attempt that runs as parts.
pub(super) struct Routed<'a, E: CallEndpoint> {
    pub(super) target: &'a ResolvedModel,
    pub(super) deployment: DeploymentRow,
    pub(super) probe: bool,
    pub(super) prepared: Prepared<E>,
    pub(super) ticket: crate::admission::Ticket,
    pub(super) attempt: u16,
    pub(super) path: &'a [ModelGroupId],
    pub(super) fallback: bool,
    pub(super) stop: Stop<'a>,
}

/// The keys of an attempt's operations: the root (part 0) and one for each of `parts` parts.
fn keys_of(request_id: RequestId, attempt: u16, parts: usize) -> (OperationKey, Vec<OperationKey>) {
    let key = |part_index| OperationKey {
        request_id,
        attempt_index: attempt,
        part_index,
        slot: Slot::PRIMARY,
    };
    let count = u32::try_from(parts).unwrap_or(u32::MAX);
    (key(0), (1..=count).map(key).collect())
}

/// The admitted operations of an attempt: the root and the parts in order.
fn admitted_of(
    ticket: &crate::admission::Ticket,
    root: &OperationKey,
    parts: &[OperationKey],
) -> Result<(Admitted, Vec<Admitted>), AppError> {
    Ok((
        Admitted::of(ticket, root)?,
        parts
            .iter()
            .map(|key| Admitted::of(ticket, key))
            .collect::<Result<Vec<_>, _>>()?,
    ))
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    fn capacity_of(&self, row: &DeploymentRow, captured: Option<&str>) -> Option<NonZeroU32> {
        let ports = self.svc.providers.get(&ProviderId(row.provider.clone()))?;
        let base = deployment_url(row)?;
        let caps = ports.provider().capabilities(&DeploymentView {
            row,
            captured_model: captured,
            base_url: &base,
            provider_params: &row.params.provider,
        });
        caps.native
            .contains(E::PROTOCOL)
            .then(|| E::capacity(&caps, &row.params))
            .flatten()
    }

    /// The parts `f` is called in on `target`: its inputs divided by the smallest batch any of
    /// the group's deployments takes, so that every deployment can serve every part. Empty when
    /// one call serves the request.
    pub(super) fn parts_for(&self, f: &Frozen<E>, target: &ResolvedModel) -> Vec<Range<usize>> {
        if !E::BATCHED {
            return Vec::new();
        }
        let capacity = group_deployments(&f.snapshot, &f.principal, target.group)
            .iter()
            .filter_map(|row| self.capacity_of(row, target.captured.as_deref()))
            .min();
        let parts = E::parts(&f.req, capacity);
        if parts.len() > 1 { parts } else { Vec::new() }
    }

    /// `plan` with one operation per part (design §8.7 fan-out) when the call divides: the
    /// call's own operation becomes a root without cost and each part carries the bound of its
    /// inputs over `deployment`, or over the group's deployments before one is routed.
    pub(super) async fn with_parts(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        deployment: Option<&DeploymentRow>,
        plan: CallPlan,
    ) -> Result<CallPlan, AppError> {
        let ranges = self.parts_for(f, target);
        if ranges.is_empty() {
            return Ok(plan);
        }
        let root = plan
            .ops
            .first()
            .cloned()
            .ok_or(AppError::Internal("the call has no operation"))?;
        let rows = deployment.map_or_else(
            || group_deployments(&f.snapshot, &f.principal, target.group),
            |row| vec![row.clone()],
        );
        let requests: Vec<E::Req> = ranges
            .iter()
            .map(|range| E::part(&f.req, range.clone()))
            .collect();
        let counts = self
            .count_each(requests.iter().map(E::estimate_text).collect())
            .await;
        let mut ops = vec![PlannedOp {
            bound: super::pipeline::zero_bound(f.price),
            ..root.clone()
        }];
        let mut unboundable = None;
        for ((index, request), tokens) in (1u32..).zip(&requests).zip(counts) {
            let value = serde_json::to_value(request)
                .map_err(|_| AppError::Internal("request encoding"))?;
            let frozen = frozen_request::<E>(request, &value, tokens);
            let bound = self.bound_over(
                &f.snapshot,
                &frozen,
                f.price,
                &rows,
                target.captured.as_deref(),
            );
            unboundable = unboundable.or(bound.unboundable);
            ops.push(PlannedOp {
                key: OperationKey {
                    part_index: index,
                    ..root.key
                },
                bound: bound.bound,
                ..root.clone()
            });
        }
        Ok(CallPlan {
            ops,
            unboundable,
            ..plan
        })
    }

    async fn call_part(
        &self,
        f: &Frozen<E>,
        routed: &Routed<'_, E>,
        range: Range<usize>,
        cancel: &CancellationToken,
        halted: &AtomicBool,
    ) -> PartEnd<E::Resp> {
        if halted.load(Ordering::SeqCst) || routed.stop.token.is_cancelled() {
            return PartEnd::Skipped;
        }
        let request = E::part(&routed.prepared.request, range);
        let outcome = self
            .call_upstream(
                f,
                routed.target,
                &routed.prepared,
                request,
                routed.attempt,
                cancel,
            )
            .await;
        match outcome {
            Ok(Opened::Complete(response, usage)) => PartEnd::Done(response, usage),
            Ok(Opened::Stream(_)) => {
                halted.store(true, Ordering::SeqCst);
                PartEnd::Failed(super::attempt::internal_failure())
            }
            Err(error) => {
                halted.store(true, Ordering::SeqCst);
                PartEnd::Failed(error)
            }
        }
    }

    /// The settlement item of an operation that ended without a usage of its own.
    fn zero_item(
        &self,
        f: &Frozen<E>,
        routed: &Routed<'_, E>,
        admitted: Admitted,
        end: CallEnd,
    ) -> Result<SettleItem, AppError> {
        let pricing = self.pricing(
            f,
            admitted.event_at,
            &routed.deployment,
            routed.target.captured.as_deref(),
        );
        let detail = super::settle::llm_detail(
            f.requested.group,
            routed.target.group,
            routed.deployment.id,
            &routed.deployment.provider,
            routed.target.captured.as_deref(),
            Usage::default(),
        );
        let mut item =
            crate::billing::settle_item_for_end(admitted.op, end, detail, &pricing.view())
                .map_err(|_| AppError::Internal("the part cannot be settled"))?;
        item.meta = self.event_meta(
            f,
            &routed.deployment,
            routed.target.group,
            admitted.key.attempt_index,
            routed.fallback,
        );
        Ok(item)
    }

    /// The items of every operation of the attempt: the root and each part by how it ended.
    fn part_items(
        &self,
        f: &Frozen<E>,
        routed: &Routed<'_, E>,
        root: Admitted,
        parts: &[Admitted],
        ends: &[PartEnd<E::Resp>],
        halted_by_plugin: bool,
    ) -> Result<Vec<SettleItem>, AppError> {
        let proven_zero = self.proven_zero(&routed.deployment, routed.target.captured.as_deref());
        let root_item = self.zero_item(f, routed, root, CallEnd::NotInvoked)?;
        let part_items = parts.iter().zip(ends).map(|(admitted, end)| match end {
            PartEnd::Done(_, usage) => self.completion_item(
                f,
                *admitted,
                &routed.deployment,
                routed.target.group,
                usage,
                routed.fallback,
            ),
            PartEnd::Failed(_) if halted_by_plugin => {
                self.zero_item(f, routed, *admitted, CallEnd::NoEvidence)
            }
            PartEnd::Failed(error) => {
                self.zero_item(f, routed, *admitted, failed(error, &proven_zero))
            }
            PartEnd::Skipped => self.zero_item(f, routed, *admitted, CallEnd::NotInvoked),
        });
        std::iter::once(Ok(root_item)).chain(part_items).collect()
    }

    /// Settles every operation of the attempt as unknown, for an attempt whose items cannot be
    /// built: nothing proves what the upstream did.
    async fn settle_unknown(
        &self,
        f: &Frozen<E>,
        routed: Routed<'_, E>,
        root: Admitted,
        parts: &[Admitted],
    ) {
        let items: Result<Vec<SettleItem>, AppError> = std::iter::once(&root)
            .chain(parts)
            .map(|admitted| self.zero_item(f, &routed, *admitted, CallEnd::NoEvidence))
            .collect();
        let settled = match items {
            Ok(items) => settle_with_retries(&*self.svc.admission, routed.ticket, items, 0).await,
            Err(error) => {
                self.svc.admission.abandon(routed.ticket).await;
                Err(error)
            }
        };
        if let Err(error) = settled {
            tracing::error!(event = "attempt_settlement_failed", %error);
        }
    }

    /// Writes the settlement of an attempt; a write that cannot be confirmed is logged and left
    /// to lease recovery, since the failure handling of the call must go on.
    async fn settle_parts(
        &self,
        ticket: crate::admission::Ticket,
        items: Vec<SettleItem>,
        tokens: u64,
    ) {
        if let Err(error) = settle_with_retries(&*self.svc.admission, ticket, items, tokens).await {
            tracing::error!(event = "attempt_settlement_failed", %error);
        }
    }

    /// Runs an attempt as the parts of `ranges`: every operation is dispatched in one step, the
    /// parts are called a few at a time, and none is started once one has failed. A complete
    /// attempt is returned open, as a plain one is; a failed one is settled here. It may be
    /// tried again on another deployment only when no part of it succeeded, since a part that
    /// did would be billed twice.
    pub(super) async fn run_parts(
        &self,
        f: &Frozen<E>,
        ranges: Vec<Range<usize>>,
        routed: Routed<'_, E>,
        in_flight: InFlight,
    ) -> Result<AttemptEnd<E>, AppError> {
        let svc = &*self.svc;
        let (root_key, part_keys) = keys_of(f.request_id, routed.attempt, ranges.len());
        let keys: Vec<OperationKey> = std::iter::once(root_key)
            .chain(part_keys.iter().copied())
            .collect();
        let (root, parts) = match admitted_of(&routed.ticket, &root_key, &part_keys) {
            Ok(admitted) => admitted,
            Err(error) => {
                svc.admission.abandon(routed.ticket).await;
                return Err(error);
            }
        };
        let mut routed = routed;
        if let Err(error) = svc.admission.dispatch(&mut routed.ticket, &keys).await {
            svc.admission.abandon(routed.ticket).await;
            return Err(error.into());
        }
        let started = Instant::now();
        let cancel = self.start_upstream(f, routed.stop);
        let halted = AtomicBool::new(false);
        let ends: Vec<PartEnd<E::Resp>> = stream::iter(
            ranges
                .iter()
                .cloned()
                .map(|range| self.call_part(f, &routed, range, &cancel, &halted)),
        )
        .buffered(svc.cfg.part_concurrency.get())
        .collect()
        .await;
        let plugin_halted = cancel.is_cancelled();
        let first_error = ends.iter().find_map(|end| match end {
            PartEnd::Failed(error) => Some(error.clone()),
            PartEnd::Done(..) | PartEnd::Skipped => None,
        });
        let usage = total_usage(ends.iter().filter_map(|end| match end {
            PartEnd::Done(_, usage) => Some(usage),
            PartEnd::Failed(_) | PartEnd::Skipped => None,
        }));
        let tokens = tokens_of(&usage);
        let any_done = ends.iter().any(|end| matches!(end, PartEnd::Done(..)));
        self.report_attempt(
            f,
            routed.target,
            Some(in_flight),
            routed.probe,
            started.elapsed(),
            tokens,
            first_error.as_ref().map(|error| AttemptFailure {
                status: error.status,
                class: error.class,
            }),
        );
        let items = match self.part_items(f, &routed, root, &parts, &ends, plugin_halted) {
            Ok(items) => items,
            Err(error) => {
                self.settle_unknown(f, routed, root, &parts).await;
                return Err(error);
            }
        };
        let Routed {
            target,
            deployment,
            prepared,
            ticket,
            path,
            fallback,
            ..
        } = routed;
        let Some(error) = first_error else {
            if !ends.iter().all(|end| matches!(end, PartEnd::Done(..))) {
                self.settle_parts(ticket, items, tokens).await;
                return Err(AppError::Cancelled);
            }
            let parts: Vec<(Range<usize>, E::Resp)> = ranges
                .into_iter()
                .zip(ends)
                .filter_map(|(range, end)| match end {
                    PartEnd::Done(response, _) => Some((range, response)),
                    PartEnd::Failed(_) | PartEnd::Skipped => None,
                })
                .collect();
            let Some(response) = E::merge(parts) else {
                self.settle_parts(ticket, items, tokens).await;
                return Err(AppError::Upstream(malformed()));
            };
            return Ok(AttemptEnd::Served(Served::Complete(Box::new(Success {
                resp: response,
                usage,
                ticket,
                admitted: root,
                served: target.group,
                deployment,
                family: prepared.family,
                path: path.to_vec(),
                fallback,
                items: Some(items),
            }))));
        };
        self.settle_parts(ticket, items, tokens).await;
        if plugin_halted {
            return f.chain.await_during().await.map_or_else(
                |rejection| Err(plugin_error(rejection)),
                |()| Err(AppError::PluginAborted),
            );
        }
        if any_done {
            return Err(AppError::Upstream(error));
        }
        Ok(AttemptEnd::Failed {
            error,
            deployment: deployment.id,
        })
    }
}
