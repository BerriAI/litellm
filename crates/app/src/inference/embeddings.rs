//! `/v1/embeddings` (design §7.2, §8.18.3): the batches an input list divides into, their merge
//! and the encoding conversion, and the endpoint. The fan-out of a call into its batches is
//! `fanout.rs`.

use std::num::NonZeroU32;
use std::ops::Range;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::controls::MockControls;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::commit::EventKind;
use litellm_domain::router::policy::DeploymentParams;
use litellm_ports::provider::{
    Call, CallResult, Capabilities, FrozenBody, Outcome, Protocol, ProviderPorts, UpstreamError,
};
use litellm_protocol::Extra;
use litellm_protocol::embeddings::{
    Embedding, EncodingFormat, Input, Request, Response, Usage as WireUsage, Vector,
};
use serde_json::json;

use super::{CallEndpoint, InferenceConfig};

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
/// request. The part's own indexes must be exactly 0, 1, 2, ... in order, one per input it was
/// asked: an upstream that reorders, repeats or drops an embedding cannot be told from a correct
/// answer by position alone, so `None`.
fn renumbered(range: &Range<usize>, data: Vec<Embedding>) -> Option<Vec<Embedding>> {
    if data.len() != range.len() {
        return None;
    }
    data.into_iter()
        .enumerate()
        .map(|(local, embedding)| {
            (usize::try_from(embedding.index).ok()? == local).then_some(())?;
            Some(Embedding {
                index: u32::try_from(range.start.checked_add(local)?).ok()?,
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

pub(super) fn malformed() -> UpstreamError {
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

    fn unknown_keys(req: &Request) -> Vec<String> {
        super::extra_gate::top_level(&req.extra)
    }

    fn top_extra(req: &mut Request) -> Option<&mut Extra> {
        Some(&mut req.extra)
    }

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

    /// One zero vector for each input of the request.
    fn mock_response(
        req: &Request,
        model: &str,
        _: &MockControls,
        _: &str,
        _: u64,
    ) -> Result<Response, serde_json::Error> {
        serde_json::from_value(json!({
            "object": "list",
            "data": (0..input_count(&req.input))
                .map(|index| json!({ "object": "embedding", "index": index, "embedding": [0.0] }))
                .collect::<Vec<_>>(),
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
