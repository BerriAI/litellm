//! Images, and the stub every media family of Task 21 is tested through (plan Task 21; design
//! §8.18.3 A table, §7.5.4): the bound's tier, the usage a response without usage settles on,
//! the stream of partial images and what a cut one is settled on, the header of an input image,
//! the gate every media entry point applies before a body reaches a credentialed upstream, and
//! the families that are never bridged.
//!
//! D2 exception (plan E-T21-1, control-side ruling): the upstream is a typed stub
//! ([`StubMedia`]) injected through the provider ports. Its usage numbers are chosen by the tests
//! and serve only to check this repository's arithmetic and control flow; it imitates no
//! provider's bytes. Real provider bytes are `e2e::p4_media_live` (skipped without credentials).

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use http::HeaderMap;
use litellm_app::bridge::select_target;
use litellm_app::error::AppError;
use litellm_app::inference::{
    CallEndpoint, CallResponse, ClientStream, ImageEditEndpoint, ImageGenerationEndpoint,
    ImageVariationEndpoint, MediaUploads, ModerationsEndpoint, OcrEndpoint, RerankEndpoint,
    ResponseBody, SpeechEndpoint, TranscriptionEndpoint, TranslationEndpoint,
};
use litellm_app::uploads::{BodyError, BodyLimits, BodyStream};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::billing::{PartialReason, SettlementBasis};
use litellm_domain::cost::bound::ImageTierBound;
use litellm_domain::cost::meter::Meter;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::decisions::extraction::ExtractionRequest as ExtractionInput;
use litellm_domain::decisions::ir::{
    BoxGeometry, ChoiceProbability, IrAnswer, IrQuestion, IrRequest, IrResponse, ScoreProbability,
};
use litellm_domain::money::{Money, Quantity};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ImageQuality, ImageSize, ServiceUnit, Usage};
use litellm_infra_http::multipart::MultipartUploadParser;
use litellm_ports::decisions::{
    DecisionsCall, DecisionsCaps, DecisionsProvider, ExtractionCall, ExtractionProvider,
    ImageLimits,
};
use litellm_ports::media::{MediaBody, Staged, StagedFile, bound_inputs, input_pixels};
use litellm_ports::provider::{
    AudioProvider, Call, CallResult, Capabilities, CostBoundProvider, DeploymentView, FamilyPorts,
    FrozenBody, FrozenRequest, ImageStreamEvent, ImagesProvider, ModerationsProvider, OcrProvider,
    Outcome, ParamMatrix, Protocol, ProtocolSet, Provider, ProviderId, ProviderPorts,
    RerankProvider, StreamItem, UnaryResult, Upload, UpstreamError,
};
use litellm_protocol::audio::{self, TranscriptEvent};
use litellm_protocol::images::{self, EditRequest, GenerateRequest, VariationRequest};
use litellm_protocol::{moderations, ocr, rerank};
use serde_json::{Value, json};

use super::rig::{Rig, STUB, closed_base};
use super::stream::{basis_of, evidence_of, quick, settled_operations, usage_of, written};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

/// The provider id of [`StubMedia`].
pub(crate) const STUB_MEDIA: &str = "stubmedia";

/// One step of a scripted stream.
pub(crate) enum Step<C> {
    Item(Result<StreamItem<C>, UpstreamError>),
    Stall,
}

fn play<C: Send + 'static>(
    steps: Vec<Step<C>>,
) -> BoxStream<'static, Result<StreamItem<C>, UpstreamError>> {
    let stall = steps.iter().any(|step| matches!(step, Step::Stall));
    let items: Vec<_> = steps
        .into_iter()
        .filter_map(|step| match step {
            Step::Item(item) => Some(item),
            Step::Stall => None,
        })
        .collect();
    let head = futures_util::stream::iter(items);
    if stall {
        head.chain(futures_util::stream::pending()).boxed()
    } else {
        head.boxed()
    }
}

pub(crate) fn event<C>(chunk: C) -> Step<C> {
    Step::Item(Ok(StreamItem::Event(chunk)))
}

pub(crate) fn usage_step<C>(usage: Usage) -> Step<C> {
    Step::Item(Ok(StreamItem::Usage(usage)))
}

pub(crate) fn overloaded<C>() -> Step<C> {
    Step::Item(Err(UpstreamError {
        class: UpstreamErrorClass::Overloaded,
        status: Some(503),
        provider_code: None,
        retry_after: None,
        sent: true,
    }))
}

type StagedBodies = Vec<(String, Vec<u8>)>;

/// What the stub was asked, per family.
#[derive(Default)]
pub(crate) struct Seen {
    pub(crate) images: Vec<GenerateRequest>,
    pub(crate) edits: Vec<(EditRequest, StagedBodies)>,
    pub(crate) variations: Vec<(VariationRequest, StagedBodies)>,
    pub(crate) transcriptions: Vec<(audio::TranscriptionRequest, StagedBodies)>,
    pub(crate) translations: Vec<(audio::TranslationRequest, StagedBodies)>,
    pub(crate) speech: Vec<audio::SpeechRequest>,
    pub(crate) moderations: Vec<moderations::Request>,
    pub(crate) reranks: Vec<rerank::Request>,
    pub(crate) ocrs: Vec<ocr::Request>,
    pub(crate) decisions: Vec<IrRequest>,
    pub(crate) extractions: Vec<ExtractionInput>,
}

/// A typed stub of the media provider ports: it answers a scripted stream per streaming call and
/// a one-body answer otherwise, records what it was asked and what the cost bound saw.
pub(crate) struct StubMedia {
    pub(crate) calls: AtomicUsize,
    pub(crate) seen: Mutex<Seen>,
    pub(crate) bounds: Mutex<Vec<FrozenRequest>>,
    pub(crate) usage: Mutex<Usage>,
    pub(crate) bound_units: Mutex<BTreeMap<Meter, Quantity>>,
    pub(crate) rerank_response: Mutex<Option<Value>>,
    pub(crate) ocr_response: Mutex<Option<Value>>,
    pub(crate) extraction_response: Mutex<Option<Value>>,
    pub(crate) decisions_caps: Mutex<DecisionsCaps>,
    pub(crate) image_scripts: Mutex<VecDeque<Vec<Step<ImageStreamEvent>>>>,
    pub(crate) transcript_scripts: Mutex<VecDeque<Vec<Step<TranscriptEvent>>>>,
    pub(crate) speech_scripts: Mutex<VecDeque<Vec<Step<Bytes>>>>,
}

impl Default for StubMedia {
    fn default() -> StubMedia {
        StubMedia {
            calls: AtomicUsize::new(0),
            seen: Mutex::new(Seen::default()),
            bounds: Mutex::new(Vec::new()),
            usage: Mutex::new(Usage::default()),
            bound_units: Mutex::new(BTreeMap::new()),
            rerank_response: Mutex::new(None),
            ocr_response: Mutex::new(None),
            extraction_response: Mutex::new(None),
            decisions_caps: Mutex::new(DecisionsCaps {
                images: Some(ImageLimits::default()),
                assets: true,
                box_questions: true,
                audio: false,
                video: false,
                safety_identifier: true,
            }),
            image_scripts: Mutex::new(VecDeque::new()),
            transcript_scripts: Mutex::new(VecDeque::new()),
            speech_scripts: Mutex::new(VecDeque::new()),
        }
    }
}

pub(crate) fn locked<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

async fn drained(files: Vec<litellm_ports::provider::UploadPart>) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    for part in files {
        let mut body = part.body;
        let mut bytes = Vec::new();
        while let Some(chunk) = body.next().await {
            bytes.extend_from_slice(&chunk.expect("an upload chunk"));
        }
        out.push((part.field, bytes));
    }
    out
}

impl StubMedia {
    pub(crate) fn ports(self: &Arc<StubMedia>) -> ProviderPorts {
        ProviderPorts {
            chat: None,
            messages: None,
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: FamilyPorts {
                images: Some(Arc::clone(self) as Arc<dyn ImagesProvider>),
                audio: Some(Arc::clone(self) as Arc<dyn AudioProvider>),
                moderations: Some(Arc::clone(self) as Arc<dyn ModerationsProvider>),
                rerank: Some(Arc::clone(self) as Arc<dyn RerankProvider>),
                ocr: Some(Arc::clone(self) as Arc<dyn OcrProvider>),
                decisions: Some(Arc::clone(self) as Arc<dyn DecisionsProvider>),
                extraction: Some(Arc::clone(self) as Arc<dyn ExtractionProvider>),
                ..FamilyPorts::default()
            },
            bound: Arc::clone(self) as Arc<dyn CostBoundProvider>,
        }
    }

    fn usage(&self) -> Usage {
        locked(&self.usage).clone()
    }

    pub(crate) fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    pub(crate) fn last_bound(&self) -> FrozenRequest {
        locked(&self.bounds)
            .last()
            .cloned()
            .expect("the cost bound was asked")
    }

    pub(crate) fn last_media(&self) -> MediaBody {
        match self.last_bound().body {
            FrozenBody::Media(body) => body,
            other => panic!("not a media body: {other:?}"),
        }
    }

    fn images_response(n: u32) -> images::Response {
        serde_json::from_value(json!({
            "created": 1,
            "data": (0..n).map(|_| json!({ "b64_json": "AAAA" })).collect::<Vec<_>>(),
        }))
        .expect("an images response")
    }

    fn image_outcome(
        &self,
        n: u32,
        stream: bool,
    ) -> CallResult<'static, images::Response, ImageStreamEvent> {
        if !stream {
            let response = StubMedia::images_response(n);
            return Box::pin(std::future::ready(Ok(Outcome::Complete(
                response,
                self.usage(),
            ))));
        }
        let script = locked(&self.image_scripts).pop_front().unwrap_or_else(|| {
            vec![
                event(completed("image_generation")),
                usage_step(self.usage()),
            ]
        });
        Box::pin(std::future::ready(Ok(Outcome::Stream(play(script)))))
    }
}

pub(crate) fn partial(prefix: &str, index: u32) -> ImageStreamEvent {
    ImageStreamEvent::Partial(
        serde_json::from_value(json!({
            "type": format!("{prefix}.partial_image"),
            "b64_json": "AAAA",
            "partial_image_index": index,
        }))
        .expect("a partial image event"),
    )
}

pub(crate) fn completed(prefix: &str) -> ImageStreamEvent {
    ImageStreamEvent::Completed(
        serde_json::from_value(json!({
            "type": format!("{prefix}.completed"),
            "b64_json": "AAAA",
        }))
        .expect("a completed image event"),
    )
}

impl Provider for StubMedia {
    fn id(&self) -> ProviderId {
        ProviderId(STUB_MEDIA.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        Capabilities {
            native: ProtocolSet::EMPTY
                .with(Protocol::ImageGeneration)
                .with(Protocol::ImageEdit)
                .with(Protocol::ImageVariation)
                .with(Protocol::Transcription)
                .with(Protocol::Translation)
                .with(Protocol::Speech)
                .with(Protocol::Moderations)
                .with(Protocol::Rerank)
                .with(Protocol::Ocr)
                .with(Protocol::Decisions)
                .with(Protocol::Extraction),
            params: ParamMatrix::default(),
            usage_source: BTreeMap::new(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

impl CostBoundProvider for StubMedia {
    fn bound(
        &self,
        _: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<litellm_domain::cost::bound::UpperBound, litellm_domain::cost::bound::Unboundable>
    {
        locked(&self.bounds).push(req.clone());
        Ok(litellm_domain::cost::bound::UpperBound {
            amount: Money::new(rust_decimal::Decimal::new(1, 2)),
            units: locked(&self.bound_units).clone(),
            price_version: *price,
        })
    }
}

impl ImagesProvider for StubMedia {
    fn generate<'a>(
        &'a self,
        call: Call<'a, GenerateRequest>,
    ) -> CallResult<'a, images::Response, ImageStreamEvent> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let (n, stream) = (
            call.request.n.unwrap_or(1),
            call.request.stream == Some(true),
        );
        locked(&self.seen).images.push(call.request);
        self.image_outcome(n, stream)
    }

    fn edit<'a>(
        &'a self,
        call: Call<'a, Upload<EditRequest>>,
    ) -> CallResult<'a, images::Response, ImageStreamEvent> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let Upload { fields, files } = call.request;
        let (n, stream) = (fields.n.unwrap_or(1), fields.stream == Some(true));
        Box::pin(async move {
            let files = drained(files).await;
            locked(&self.seen).edits.push((fields, files));
            self.image_outcome(n, stream).await
        })
    }

    fn variation<'a>(
        &'a self,
        call: Call<'a, Upload<VariationRequest>>,
    ) -> UnaryResult<'a, images::Response> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let Upload { fields, files } = call.request;
        let n = fields.n.unwrap_or(1);
        Box::pin(async move {
            let files = drained(files).await;
            locked(&self.seen).variations.push((fields, files));
            Ok((StubMedia::images_response(n), self.usage()))
        })
    }
}

impl AudioProvider for StubMedia {
    fn transcribe<'a>(
        &'a self,
        call: Call<'a, Upload<audio::TranscriptionRequest>>,
    ) -> CallResult<'a, audio::TranscriptionResponse, TranscriptEvent> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let Upload { fields, files } = call.request;
        let stream = fields.stream == Some(true);
        Box::pin(async move {
            let files = drained(files).await;
            locked(&self.seen).transcriptions.push((fields, files));
            if !stream {
                let response =
                    serde_json::from_value(json!({ "text": "hello" })).expect("a transcript");
                return Ok(Outcome::Complete(response, self.usage()));
            }
            let script = locked(&self.transcript_scripts)
                .pop_front()
                .unwrap_or_default();
            Ok(Outcome::Stream(play(script)))
        })
    }

    fn translate<'a>(
        &'a self,
        call: Call<'a, Upload<audio::TranslationRequest>>,
    ) -> UnaryResult<'a, audio::TranscriptionResponse> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let Upload { fields, files } = call.request;
        Box::pin(async move {
            let files = drained(files).await;
            locked(&self.seen).translations.push((fields, files));
            let response =
                serde_json::from_value(json!({ "text": "hello" })).expect("a transcript");
            Ok((response, self.usage()))
        })
    }

    fn speech<'a>(&'a self, call: Call<'a, audio::SpeechRequest>) -> CallResult<'a, Bytes, Bytes> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let stream = call.request.stream_format.as_deref() == Some("sse");
        locked(&self.seen).speech.push(call.request);
        if !stream {
            return Box::pin(std::future::ready(Ok(Outcome::Complete(
                Bytes::from_static(b"AUDIO"),
                self.usage(),
            ))));
        }
        let script = locked(&self.speech_scripts).pop_front().unwrap_or_default();
        Box::pin(std::future::ready(Ok(Outcome::Stream(play(script)))))
    }
}

impl ModerationsProvider for StubMedia {
    fn moderate<'a>(
        &'a self,
        call: Call<'a, moderations::Request>,
    ) -> UnaryResult<'a, moderations::Response> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        locked(&self.seen).moderations.push(call.request);
        let response = serde_json::from_value(json!({
            "id": "modr-1", "model": "m",
            "results": [{ "flagged": false, "categories": {}, "category_scores": {} }],
        }))
        .expect("a moderation");
        Box::pin(std::future::ready(Ok((response, self.usage()))))
    }
}

impl RerankProvider for StubMedia {
    fn rerank<'a>(&'a self, call: Call<'a, rerank::Request>) -> UnaryResult<'a, rerank::Response> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        locked(&self.seen).reranks.push(call.request);
        let body = locked(&self.rerank_response)
            .clone()
            .unwrap_or_else(|| json!({ "results": [{ "index": 0, "relevance_score": 0.5 }] }));
        let response = serde_json::from_value(body).expect("a rerank response");
        Box::pin(std::future::ready(Ok((response, self.usage()))))
    }
}

impl OcrProvider for StubMedia {
    fn ocr<'a>(&'a self, call: Call<'a, ocr::Request>) -> UnaryResult<'a, ocr::Response> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        locked(&self.seen).ocrs.push(call.request);
        let body = locked(&self.ocr_response)
            .clone()
            .unwrap_or_else(|| json!({ "pages": [{ "index": 0, "markdown": "text" }] }));
        let response = serde_json::from_value(body).expect("an ocr response");
        Box::pin(std::future::ready(Ok((response, self.usage()))))
    }
}

fn stub_answer(question: &IrQuestion) -> IrAnswer {
    let extra = serde_json::Map::new();
    match question {
        IrQuestion::Predicate { .. } => IrAnswer::Predicate {
            probability: 0.75,
            extra,
        },
        IrQuestion::Choice { choices, .. } => IrAnswer::Choice {
            choice: choices[0].value.clone(),
            confidence: 0.9,
            probabilities: choices
                .iter()
                .map(|option| ChoiceProbability {
                    value: option.value.clone(),
                    probability: 0.5,
                })
                .collect(),
            extra,
        },
        IrQuestion::Score { levels, .. } => IrAnswer::Score {
            score: 0.0,
            confidence: 0.8,
            probabilities: levels
                .iter()
                .enumerate()
                .map(|(index, level)| ScoreProbability {
                    value: i64::try_from(index).unwrap(),
                    label: level.label.clone(),
                    probability: 0.5,
                })
                .collect(),
            extra,
        },
        IrQuestion::Box { .. } => IrAnswer::Box {
            geometry: BoxGeometry {
                top: 0.25,
                bottom: 0.75,
                left: 0.125,
                right: 0.875,
                extra: serde_json::Map::new(),
            },
            confidence: Some(0.5),
            extra,
        },
    }
}

impl DecisionsProvider for StubMedia {
    fn caps(&self, _: &DeploymentView<'_>) -> DecisionsCaps {
        locked(&self.decisions_caps).clone()
    }

    fn decide<'a>(&'a self, call: Call<'a, DecisionsCall>) -> UnaryResult<'a, IrResponse> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let request = call.request.request;
        let response = IrResponse {
            model: Some("provider-model".to_owned()),
            answers: request.questions.iter().map(stub_answer).collect(),
            usage: None,
            extra: serde_json::Map::new(),
        };
        locked(&self.seen).decisions.push(request);
        Box::pin(std::future::ready(Ok((response, self.usage()))))
    }
}

impl ExtractionProvider for StubMedia {
    fn extract<'a>(
        &'a self,
        call: Call<'a, ExtractionCall>,
    ) -> UnaryResult<'a, litellm_protocol::decisions::ExtractionResponse> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        locked(&self.seen).extractions.push(call.request.request);
        let body = locked(&self.extraction_response)
            .clone()
            .unwrap_or_else(|| {
                json!({
                    "model": "provider-model",
                    "answers": { "total": { "type": "number", "value": 12.5 } },
                    "truncated": false,
                    "usage": { "input_tokens": 1, "output_tokens": 1 },
                })
            });
        Box::pin(std::future::ready(Ok((
            litellm_protocol::decisions::ExtractionResponse(body),
            self.usage(),
        ))))
    }
}

/// Catalog models whose `mode` agrees with each media endpoint family (design §8.18.2: a
/// deployment whose catalog entry contradicts the endpoint is not a candidate).
pub(crate) const IMAGE_MODEL: &str = "gpt-image-1";
pub(crate) const WHISPER: &str = "whisper-1";
pub(crate) const TTS: &str = "tts-1";
pub(crate) const MODERATION_MODEL: &str = "omni-moderation-latest";
pub(crate) const RERANK_MODEL: &str = "rerank-english-v3.0";
pub(crate) const OCR_MODEL: &str = "mistral/mistral-ocr-latest";

pub(crate) async fn media_group(rig: &mut Rig, name: &str, model: &str, deployments: usize) {
    let group = rig.group(name, ModelGroupKind::Exact, quick(|_| {})).await;
    for _ in 0..deployments {
        rig.deployment(group, STUB_MEDIA, closed_base(), model)
            .await;
    }
    rig.publish().await;
}

pub(crate) async fn run<E: CallEndpoint>(
    rig: &Rig,
    body: Value,
) -> Result<CallResponse<E>, AppError> {
    rig.pipeline::<E>().run(rig.inbound(body, &[])).await
}

pub(crate) async fn run_staged<E: CallEndpoint>(
    rig: &Rig,
    request: E::Req,
) -> Result<CallResponse<E>, AppError> {
    rig.pipeline::<E>()
        .run_staged(rig.inbound(json!({}), &[]), request)
        .await
}

pub(crate) fn complete<E: CallEndpoint>(response: CallResponse<E>) -> E::Resp {
    match response.body {
        ResponseBody::Complete(response) => response,
        ResponseBody::Stream(_) => panic!("a complete response was expected"),
    }
}

pub(crate) fn frames_of<E: CallEndpoint>(response: CallResponse<E>) -> ClientStream {
    match response.body {
        ResponseBody::Stream(body) => body,
        ResponseBody::Complete(_) => panic!("a stream was expected"),
    }
}

pub(crate) async fn next_frame(body: &mut ClientStream) -> Option<String> {
    tokio::time::timeout(Duration::from_secs(20), body.next())
        .await
        .expect("the stream stalled")
        .map(|frame| String::from_utf8_lossy(&frame).into_owned())
}

pub(crate) async fn all(mut body: ClientStream) -> Vec<String> {
    let mut frames = Vec::new();
    while let Some(next) = next_frame(&mut body).await {
        frames.push(next);
    }
    frames
}

fn generate(model: &str) -> Value {
    json!({ "model": model, "prompt": "a cat" })
}

pub(crate) fn png(width: u32, height: u32) -> Vec<u8> {
    let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
    bytes.extend_from_slice(&13u32.to_be_bytes());
    bytes.extend_from_slice(b"IHDR");
    bytes.extend_from_slice(&width.to_be_bytes());
    bytes.extend_from_slice(&height.to_be_bytes());
    bytes.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
    bytes
}

fn jpeg(width: u16, height: u16) -> Vec<u8> {
    let mut bytes = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10];
    bytes.extend_from_slice(b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00");
    bytes.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x11, 0x08]);
    bytes.extend_from_slice(&height.to_be_bytes());
    bytes.extend_from_slice(&width.to_be_bytes());
    bytes.extend_from_slice(&[3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
    bytes
}

fn gif(width: u16, height: u16) -> Vec<u8> {
    let mut bytes = b"GIF89a".to_vec();
    bytes.extend_from_slice(&width.to_le_bytes());
    bytes.extend_from_slice(&height.to_le_bytes());
    bytes.extend_from_slice(&[0, 0, 0]);
    bytes
}

fn le24(value: u32) -> [u8; 3] {
    let bytes = value.to_le_bytes();
    [bytes[0], bytes[1], bytes[2]]
}

fn webp_extended(width: u32, height: u32) -> Vec<u8> {
    let mut bytes = b"RIFF\x1a\0\0\0WEBPVP8X\x0a\0\0\0".to_vec();
    bytes.extend_from_slice(&[0, 0, 0, 0]);
    bytes.extend_from_slice(&le24(width - 1));
    bytes.extend_from_slice(&le24(height - 1));
    bytes
}

fn webp_lossless(width: u32, height: u32) -> Vec<u8> {
    let mut bytes = b"RIFF\x12\0\0\0WEBPVP8L\x05\0\0\0\x2f".to_vec();
    let packed = (width - 1) | ((height - 1) << 14);
    bytes.extend_from_slice(&packed.to_le_bytes());
    bytes
}

fn webp_lossy(width: u16, height: u16) -> Vec<u8> {
    let mut bytes = b"RIFF\x1a\0\0\0WEBPVP8 \x0a\0\0\0".to_vec();
    bytes.extend_from_slice(&[0, 0, 0, 0x9D, 0x01, 0x2A]);
    bytes.extend_from_slice(&width.to_le_bytes());
    bytes.extend_from_slice(&height.to_le_bytes());
    bytes
}

fn image_file(
    field: &str,
    name: &str,
    content_type: &str,
    data: Vec<u8>,
    extension: &str,
) -> StagedFile {
    let dimensions = litellm_app::inference::images::dimensions(extension, &data);
    StagedFile {
        field: field.to_owned(),
        filename: Some(name.to_owned()),
        content_type: Some(content_type.to_owned()),
        data: Bytes::from(data),
        duration_seconds: None,
        dimensions,
    }
}

fn staged_edit(model: &str, files: Vec<StagedFile>) -> Staged<EditRequest> {
    Staged {
        fields: serde_json::from_value(json!({ "model": model, "prompt": "edit it" }))
            .expect("fields"),
        files,
    }
}

pub(crate) fn multipart(
    boundary: &str,
    texts: &[(&str, &str)],
    files: &[(&str, &str, &str, &[u8])],
) -> Vec<u8> {
    let mut out = Vec::new();
    for (name, value) in texts {
        out.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    for (field, filename, content_type, data) in files {
        out.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n"
            )
            .as_bytes(),
        );
        out.extend_from_slice(data);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    out
}

pub(crate) fn upload_headers(boundary: &str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        http::header::CONTENT_TYPE,
        format!("multipart/form-data; boundary={boundary}")
            .parse()
            .expect("a header value"),
    );
    headers
}

pub(crate) fn body_stream(bytes: Vec<u8>) -> BodyStream {
    futures_util::stream::iter(vec![Ok::<Bytes, BodyError>(Bytes::from(bytes))]).boxed()
}

pub(crate) fn uploads() -> MediaUploads {
    MediaUploads::new(Arc::new(MultipartUploadParser), BodyLimits::default())
}

pub(crate) fn config() -> litellm_app::inference::InferenceConfig {
    litellm_app::inference::InferenceConfig {
        allow_fault_injection: false,
        estimate_tokenizer: "o200k_base",
        plugin_policy_version: 1,
        stream_write_timeout: Duration::from_secs(5),
        embeddings_max_inputs: 2048,
        part_concurrency: std::num::NonZeroUsize::MIN,
        part_buffer: std::num::NonZeroUsize::MIN,
        settle_retries: 3,
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn image_bound_uses_largest_tier_for_size_auto() {
    bounded(async {
        let mut rig = Rig::open("img_tier", Setup::default()).await;
        media_group(&mut rig, "img", IMAGE_MODEL, 1).await;
        let cases = [
            (json!({ "size": "auto", "quality": "high" }), true),
            (json!({ "size": "1024x1024" }), true),
            (json!({ "quality": "high" }), true),
            (json!({ "size": "1024x1024", "quality": "high" }), false),
        ];
        for (extra, auto) in cases {
            let mut body = generate("img");
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            body["n"] = json!(3);
            run::<ImageGenerationEndpoint>(&rig, body).await.unwrap();
            let inputs = bound_inputs(&rig.stub_media.last_media());
            assert_eq!(inputs.image_n, Some(3));
            match (auto, inputs.image_tier) {
                (true, Some(ImageTierBound::Auto)) => {}
                (false, Some(ImageTierBound::Exact(size, quality))) => {
                    assert_eq!(size, ImageSize::new("1024x1024"));
                    assert_eq!(quality, ImageQuality::new("high"));
                    assert_eq!(inputs.image_pixels, Some((1024, 1024)));
                }
                (_, other) => panic!(
                    "{other:?}: the tier a request names only partly must price at the largest"
                ),
            }
        }
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn image_response_without_usage_settles_on_the_images_returned() {
    bounded(async {
        let mut rig = Rig::open("img_count", Setup::default()).await;
        media_group(&mut rig, "img", IMAGE_MODEL, 1).await;
        let mut body = generate("img");
        body["n"] = json!(2);
        body["size"] = json!("1024x1024");
        body["quality"] = json!("high");
        let response = run::<ImageGenerationEndpoint>(&rig, body).await.unwrap();
        assert_eq!(complete(response).data.len(), 2);
        let usage = usage_of(&written(&rig)[0]);
        let unit = ServiceUnit::ImageCount {
            size: ImageSize::new("1024x1024"),
            quality: ImageQuality::new("high"),
        };
        assert_eq!(usage.service.get(&unit), Some(&Quantity::from_u64(2)));
        assert_eq!(
            usage.usage_source,
            litellm_domain::usage::UsageSource::Estimated,
            "the count is the gateway's own, not the upstream's"
        );

        locked(&rig.stub_media.usage).image_out = 500;
        run::<ImageGenerationEndpoint>(&rig, generate("img"))
            .await
            .unwrap();
        let usage = usage_of(&written(&rig)[1]);
        assert_eq!(
            usage.image_out, 500,
            "a usage the upstream reported is kept"
        );
        assert!(usage.service.is_empty());
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn image_token_priced_partial_images_each_add_output_tokens() {
    bounded(async {
        let mut rig = Rig::open("img_partials", Setup::default()).await;
        media_group(&mut rig, "img", IMAGE_MODEL, 1).await;
        locked(&rig.stub_media.image_scripts).push_back(vec![
            event(partial("image_generation", 0)),
            event(partial("image_generation", 1)),
            event(completed("image_generation")),
            usage_step(Usage {
                input_uncached: 10,
                image_out: 300,
                ..Usage::default()
            }),
        ]);
        let mut body = generate("img");
        body["stream"] = json!(true);
        body["partial_images"] = json!(2);
        let frames = all(frames_of(
            run::<ImageGenerationEndpoint>(&rig, body).await.unwrap(),
        ))
        .await;
        assert_eq!(frames.len(), 3, "{frames:?}");
        assert!(frames[0].starts_with("event: image_generation.partial_image\n"));
        assert!(frames[2].starts_with("event: image_generation.completed\n"));
        let MediaBody::ImageGeneration(sent) = rig.stub_media.last_media() else {
            panic!("an image generation body");
        };
        assert_eq!(
            sent.partial_images,
            Some(2),
            "the adapter sees the partials it must add"
        );
        settled_operations(&rig, 1).await;
        let items = written(&rig);
        assert_eq!(basis_of(&items[0]), SettlementBasis::Authoritative);
        assert_eq!(usage_of(&items[0]).image_out, 300);

        let mut body = generate("img");
        body["stream"] = json!(true);
        body["partial_images"] = json!(4);
        let refused = run::<ImageGenerationEndpoint>(&rig, body)
            .await
            .unwrap_err();
        assert!(
            matches!(refused, AppError::InvalidRequest { .. }),
            "{refused:?}"
        );
        assert_eq!(rig.stub_media.calls(), 1);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn image_stream_cut_settles_partial_by_delivered_partials() {
    bounded(async {
        let mut rig = Rig::open("img_cut", Setup::default()).await;
        media_group(&mut rig, "img", IMAGE_MODEL, 1).await;
        locked(&rig.stub_media.image_scripts).push_back(vec![
            event(partial("image_generation", 0)),
            event(partial("image_generation", 1)),
            Step::Stall,
        ]);
        let mut body = generate("img");
        body["stream"] = json!(true);
        body["size"] = json!("1024x1024");
        body["quality"] = json!("high");
        let inbound = rig.inbound(body, &[]);
        let cancel = inbound.cancel.clone();
        let response = rig
            .pipeline::<ImageGenerationEndpoint>()
            .run(inbound)
            .await
            .unwrap();
        let mut frames = frames_of(response);
        next_frame(&mut frames).await.unwrap();
        next_frame(&mut frames).await.unwrap();
        cancel.cancel();
        assert_eq!(next_frame(&mut frames).await, None);
        settled_operations(&rig, 1).await;
        let items = written(&rig);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        let evidence = evidence_of(&items[0]);
        assert_eq!(evidence.reason, PartialReason::ClientCancelled);
        assert_eq!(
            evidence.forwarded_output, 2,
            "two partial images were delivered"
        );
        let unit = ServiceUnit::ImageCount {
            size: ImageSize::new("1024x1024"),
            quality: ImageQuality::new("high"),
        };
        assert_eq!(
            usage_of(&items[0]).service.get(&unit),
            Some(&Quantity::from_u64(2)),
            "the cut settles on the images delivered, at the requested tier"
        );
        rig.close().await;
    })
    .await;
}

#[test]
fn image_headers_give_their_pixel_size() {
    use litellm_app::inference::images::dimensions;
    assert_eq!(dimensions("png", &png(640, 480)), Some((640, 480)));
    assert_eq!(dimensions("jpg", &jpeg(300, 200)), Some((300, 200)));
    assert_eq!(dimensions("jpeg", &jpeg(1, 9)), Some((1, 9)));
    assert_eq!(dimensions("gif", &gif(16, 32)), Some((16, 32)));
    assert_eq!(
        dimensions("webp", &webp_extended(1024, 768)),
        Some((1024, 768))
    );
    assert_eq!(
        dimensions("webp", &webp_lossless(512, 256)),
        Some((512, 256))
    );
    assert_eq!(dimensions("webp", &webp_lossy(320, 240)), Some((320, 240)));
    assert_eq!(
        dimensions("png", b"\x89PNG\r\n\x1a\n"),
        None,
        "a header cut short says nothing"
    );
    assert_eq!(
        dimensions("png", &png(0, 10)),
        None,
        "a zero size is no size"
    );
    assert_eq!(
        dimensions("exe", &png(1, 1)),
        None,
        "only image types are read"
    );
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn image_edit_variation_input_bounds_per_size() {
    bounded(async {
        let mut rig = Rig::open("img_inputs", Setup::default()).await;
        media_group(&mut rig, "img", IMAGE_MODEL, 1).await;
        let files = vec![
            image_file("image[]", "a.png", "image/png", png(1024, 1024), "png"),
            image_file("image[]", "b.jpg", "image/jpeg", jpeg(512, 256), "jpg"),
        ];
        assert_eq!(input_pixels(&files), Some(1024 * 1024 + 512 * 256));
        let mut edit = staged_edit("img", files);
        edit.fields.size = Some("1024x1536".to_owned());
        edit.fields.quality = Some("high".to_owned());
        run_staged::<ImageEditEndpoint>(&rig, edit).await.unwrap();
        let MediaBody::ImageEdit(sent) = rig.stub_media.last_media() else {
            panic!("an image edit body");
        };
        assert_eq!(input_pixels(&sent.files), Some(1024 * 1024 + 512 * 256));
        assert_eq!(
            bound_inputs(&MediaBody::ImageEdit(sent)).image_tier,
            Some(ImageTierBound::Exact(
                ImageSize::new("1024x1536"),
                ImageQuality::new("high")
            ))
        );
        let seen = locked(&rig.stub_media.seen).edits.len();
        assert_eq!(seen, 1, "the files reached the adapter as an upload");

        let unreadable = StagedFile {
            dimensions: None,
            ..image_file("image", "c.png", "image/png", png(8, 8), "png")
        };
        assert_eq!(
            input_pixels(&[unreadable]),
            None,
            "an unreadable size cannot be bounded"
        );

        let variation = Staged {
            fields: serde_json::from_value::<VariationRequest>(
                json!({ "model": "img", "n": 2, "size": "512x512" }),
            )
            .unwrap(),
            files: vec![image_file(
                "image",
                "v.png",
                "image/png",
                png(256, 256),
                "png",
            )],
        };
        run_staged::<ImageVariationEndpoint>(&rig, variation)
            .await
            .unwrap();
        let sent = rig.stub_media.last_media();
        let inputs = bound_inputs(&sent);
        assert_eq!(inputs.image_n, Some(2));
        assert_eq!(
            inputs.image_tier,
            Some(ImageTierBound::Exact(
                ImageSize::new("512x512"),
                ImageQuality::new("standard")
            ))
        );
        assert_eq!(
            rig.stub_media.last_bound().body.protocol(),
            Protocol::ImageVariation
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn multipart_edit_is_staged_under_the_route_limits() {
    let uploads = uploads();
    let png = png(64, 32);
    let body = multipart(
        "B",
        &[("model", "img"), ("prompt", "paint"), ("n", "2")],
        &[
            ("image[]", "a.png", "image/png", &png),
            ("mask", "m.png", "image/png", &png),
        ],
    );
    let staged = uploads
        .image_edit(&upload_headers("B"), body_stream(body), None)
        .await
        .unwrap();
    assert_eq!(staged.fields.n, Some(2), "a numeric form field is a number");
    assert_eq!(staged.files.len(), 2);
    assert_eq!(staged.files[0].dimensions, Some((64, 32)));
    assert_eq!(staged.files[1].field, "mask");

    let refused = |body: Vec<u8>| {
        let uploads = &uploads;
        async move {
            uploads
                .image_edit(&upload_headers("B"), body_stream(body), None)
                .await
                .unwrap_err()
        }
    };
    let repeated = multipart(
        "B",
        &[("model", "a"), ("model", "b"), ("prompt", "p")],
        &[("image", "a.png", "image/png", &png)],
    );
    assert!(
        matches!(refused(repeated).await, AppError::InvalidRequest { .. }),
        "a repeated field is two requests"
    );
    let no_file = multipart("B", &[("model", "a"), ("prompt", "p")], &[]);
    assert!(matches!(
        refused(no_file).await,
        AppError::InvalidRequest { .. }
    ));
    let two_masks = multipart(
        "B",
        &[("model", "a"), ("prompt", "p")],
        &[
            ("image", "a.png", "image/png", &png),
            ("mask", "m.png", "image/png", &png),
            ("mask", "n.png", "image/png", &png),
        ],
    );
    assert!(matches!(
        refused(two_masks).await,
        AppError::InvalidRequest { .. } | AppError::PayloadTooLarge { .. }
    ));
    let lying = multipart(
        "B",
        &[("model", "a"), ("prompt", "p")],
        &[("image", "a.png", "image/png", b"not a png at all")],
    );
    assert!(
        matches!(refused(lying).await, AppError::UnsupportedMediaType),
        "the first bytes must be what the name says"
    );
    let bad_number = multipart(
        "B",
        &[("model", "a"), ("prompt", "p"), ("n", "two")],
        &[("image", "a.png", "image/png", &png)],
    );
    assert!(matches!(
        refused(bad_number).await,
        AppError::InvalidRequest { .. }
    ));
    let unknown = multipart(
        "B",
        &[("model", "a"), ("prompt", "p"), ("file_id", "file-1")],
        &[("image", "a.png", "image/png", &png)],
    );
    assert!(
        matches!(refused(unknown).await, AppError::InvalidRequest { .. }),
        "a form field the route does not name is refused"
    );
    let named = multipart(
        "B",
        &[("prompt", "p")],
        &[("image", "a.png", "image/png", &png)],
    );
    let staged = uploads
        .image_edit(&upload_headers("B"), body_stream(named), Some("from-path"))
        .await
        .unwrap();
    assert_eq!(
        staged.fields.model, "from-path",
        "the model of the path is added"
    );
    let conflict = multipart(
        "B",
        &[("model", "other"), ("prompt", "p")],
        &[("image", "a.png", "image/png", &png)],
    );
    let error = uploads
        .image_edit(
            &upload_headers("B"),
            body_stream(conflict),
            Some("from-path"),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(error, AppError::InvalidRequest { .. }),
        "{error:?}"
    );
}

#[test]
fn the_media_families_are_never_bridged() {
    let chat_only: ProtocolSet = [Protocol::Chat, Protocol::Messages, Protocol::Responses]
        .into_iter()
        .collect();
    for protocol in [
        Protocol::Embeddings,
        Protocol::ImageGeneration,
        Protocol::ImageEdit,
        Protocol::ImageVariation,
        Protocol::Transcription,
        Protocol::Translation,
        Protocol::Speech,
        Protocol::Moderations,
        Protocol::Rerank,
        Protocol::Ocr,
    ] {
        assert_eq!(
            select_target(protocol, chat_only),
            None,
            "{protocol:?} has no bridge to a chat model"
        );
        assert_eq!(
            select_target(protocol, ProtocolSet::EMPTY.with(protocol)),
            Some((protocol, None))
        );
    }
}

fn staged_audio(model: &str) -> Staged<audio::TranscriptionRequest> {
    Staged {
        fields: serde_json::from_value(json!({ "model": model })).unwrap(),
        files: vec![StagedFile {
            field: "file".to_owned(),
            filename: Some("a.wav".to_owned()),
            content_type: Some("audio/wav".to_owned()),
            data: Bytes::from_static(b"RIFFxxxxWAVE"),
            duration_seconds: None,
            dimensions: None,
        }],
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn no_bridge_for_images_transcriptions_embeddings_rerank_ocr_video() {
    bounded(async {
        let mut rig = Rig::open("media_no_bridge", Setup::default()).await;
        let group = rig.group("chatty", ModelGroupKind::Exact, quick(|_| {})).await;
        rig.deployment(group, STUB, closed_base(), PRICED_MODEL).await;
        rig.publish().await;
        let model = "chatty";
        let refused = |error: AppError| {
            assert!(
                matches!(&error, AppError::InvalidRequest { reason } if reason.contains("does not serve")),
                "{error:?}"
            );
        };
        refused(run::<ImageGenerationEndpoint>(&rig, generate(model)).await.unwrap_err());
        refused(run_staged::<ImageEditEndpoint>(&rig, staged_edit(model, vec![image_file("image", "a.png", "image/png", png(8, 8), "png")])).await.unwrap_err());
        refused(
            run_staged::<ImageVariationEndpoint>(
                &rig,
                Staged {
                    fields: serde_json::from_value(json!({ "model": model })).unwrap(),
                    files: vec![image_file("image", "a.png", "image/png", png(8, 8), "png")],
                },
            )
            .await
            .unwrap_err(),
        );
        refused(run_staged::<TranscriptionEndpoint>(&rig, staged_audio(model)).await.unwrap_err());
        refused(
            run_staged::<TranslationEndpoint>(
                &rig,
                Staged {
                    fields: serde_json::from_value(json!({ "model": model })).unwrap(),
                    files: staged_audio(model).files,
                },
            )
            .await
            .unwrap_err(),
        );
        refused(run::<SpeechEndpoint>(&rig, json!({ "model": model, "input": "hi", "voice": "alloy" })).await.unwrap_err());
        refused(run::<ModerationsEndpoint>(&rig, json!({ "model": model, "input": "hi" })).await.unwrap_err());
        refused(run::<RerankEndpoint>(&rig, json!({ "model": model, "query": "q", "documents": ["a"] })).await.unwrap_err());
        refused(run::<OcrEndpoint>(&rig, json!({ "model": model, "document": super::rerank_ocr::inline_png() })).await.unwrap_err());
        assert_eq!(rig.stub_media.calls(), 0);
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0, "nothing was bridged to the chat model");
        rig.close().await;
    })
    .await;
}

/// Every entry point that forwards a client body to a credentialed upstream, with a body that
/// carries `payload` where a pointer could ride. Each must be refused before the upstream is
/// called (the gate of Task 22 applied to the media families).
fn pointer_cases() -> Vec<(&'static str, &'static str, Value)> {
    let url = "https://169.254.169.254/latest";
    vec![
        (
            "images/generations",
            "ImageGeneration",
            json!({ "model": "m", "prompt": "p", "image_url": url }),
        ),
        (
            "images/generations",
            "ImageGeneration",
            json!({ "model": "m", "prompt": "p", "reference": { "file_id": "file-other" } }),
        ),
        (
            "images/generations",
            "ImageGeneration",
            json!({ "model": "m", "prompt": "p", "data": { "uri": "gs://other/x" } }),
        ),
        (
            "audio/speech",
            "Speech",
            json!({ "model": "m", "input": "hi", "voice": "alloy", "audio_url": url }),
        ),
        (
            "audio/speech",
            "Speech",
            json!({ "model": "m", "input": "hi", "voice": { "id": "voice_other_tenant" } }),
        ),
        (
            "moderations",
            "Moderations",
            json!({ "model": "m", "input": [{ "type": "image_url", "image_url": { "url": url } }] }),
        ),
        (
            "moderations",
            "Moderations",
            json!({ "model": "m", "input": "hi", "file_id": "file-other" }),
        ),
        (
            "moderations",
            "Moderations",
            json!({ "model": "m", "input": [{ "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" }, "file_id": "x" }] }),
        ),
        (
            "rerank",
            "Rerank",
            json!({ "model": "m", "query": "q", "documents": ["a"], "cached": "gs://other/docs" }),
        ),
        (
            "rerank",
            "Rerank",
            json!({ "model": "m", "query": "q", "documents": ["a"], "rank_fields": ["https://x"] }),
        ),
        (
            "ocr",
            "Ocr",
            json!({ "model": "m", "document": { "type": "file", "file_id": "file-other" } }),
        ),
        (
            "ocr",
            "Ocr",
            json!({ "model": "m", "document": super::rerank_ocr::inline_png(), "image_url": url }),
        ),
        (
            "ocr",
            "Ocr",
            json!({ "model": "m", "document": { "type": "document_url", "document_url": url } }),
        ),
    ]
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn media_gate_covers_every_media_entry_point() {
    bounded(async {
        let mut rig = Rig::open("media_gate", Setup::default()).await;
        media_group(&mut rig, "m", IMAGE_MODEL, 1).await;
        for (route, kind, body) in pointer_cases() {
            let error = match kind {
                "ImageGeneration" => run::<ImageGenerationEndpoint>(&rig, body).await.err(),
                "Speech" => run::<SpeechEndpoint>(&rig, body).await.err(),
                "Moderations" => run::<ModerationsEndpoint>(&rig, body).await.err(),
                "Rerank" => run::<RerankEndpoint>(&rig, body).await.err(),
                _ => run::<OcrEndpoint>(&rig, body).await.err(),
            };
            assert!(
                matches!(error, Some(AppError::InvalidRequest { .. })),
                "{route}: {error:?}: a body that points outside itself must not reach the upstream"
            );
        }
        let repeated: [(&str, &str); 5] = [
            ("images", r#"{"model":"m","prompt":"a","prompt":"b"}"#),
            ("speech", r#"{"model":"m","input":"a","voice":"alloy","voice":"echo"}"#),
            ("moderations", r#"{"model":"m","input":"a","input":"b"}"#),
            ("rerank", r#"{"model":"m","query":"q","documents":["a"],"query":"r"}"#),
            ("ocr", r#"{"model":"m","document":{"type":"document_url","document_url":"data:application/pdf;base64,JVBERi0="},"model":"n"}"#),
        ];
        for (route, text) in repeated {
            let mut inbound = rig.inbound(json!({}), &[]);
            inbound.body = Bytes::from(text.to_owned());
            let error = match route {
                "images" => rig.pipeline::<ImageGenerationEndpoint>().run(inbound).await.err(),
                "speech" => rig.pipeline::<SpeechEndpoint>().run(inbound).await.err(),
                "moderations" => rig.pipeline::<ModerationsEndpoint>().run(inbound).await.err(),
                "rerank" => rig.pipeline::<RerankEndpoint>().run(inbound).await.err(),
                _ => rig.pipeline::<OcrEndpoint>().run(inbound).await.err(),
            };
            assert!(
                matches!(error, Some(AppError::InvalidRequest { .. })),
                "{route}: {error:?}: a repeated key is two documents"
            );
        }
        assert_eq!(rig.stub_media.calls(), 0, "no refused body reached the upstream");
        rig.close().await;
    })
    .await;
}
