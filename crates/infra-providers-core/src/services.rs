//! The call-shape services a spec declares beyond the generative protocols (design §7.4.2): the
//! registry of compiled-in implementations and the ports a spec's declared services fill. The
//! images and audio services of a spec without `native` speak the OpenAI wire.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use http::{HeaderName, HeaderValue, Method};
use litellm_domain::decisions::extraction;
use litellm_domain::decisions::ir::{IrRequest, IrResponse};
use litellm_domain::money::Quantity;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_infra_http::HttpDocumentFetcher;
use litellm_ports::config::DeploymentRow;
use litellm_ports::decisions::{
    DecisionsCall, DecisionsCaps, DecisionsProvider, ExtractionCall, ExtractionProvider,
    ImageLimits,
};
use litellm_ports::media::{DocumentFetcher, FetchScope, image_unit, pixels_of};
use litellm_ports::provider::{
    AudioProvider, BatchesProvider, Call, CallResult, CancelAck, Created, DeleteOutcome,
    DeploymentView, FilesProvider, ImageStreamEvent, ImagesProvider, JobPoll, ModelFlags,
    ModerationsProvider, OcrProvider, Outcome, ProviderFuture, ProviderJobRef, ProviderResourceRef,
    RerankProvider, ResolvedCredentials, StreamItem, UnaryResult, Upload, UploadPart,
    UpstreamError, VideoProvider, VideoRequest,
};
use litellm_ports::search::SearchProvider;
use litellm_protocol::decisions::ExtractionResponse;
use litellm_protocol::{audio, batches, files, images, moderations, ocr, rerank, search, video};
use serde::Deserialize;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::adapter::{
    ANY_CONTENT, CompatAdapter, JSON, Outbound, ResourcePath, ResourceRequest, ServiceBody,
    is_plain_segment,
};
use crate::deadline::{attempt_deadline, complete_by, stream_by};
use crate::decisions::{Wire, answer, extraction_answer, request_body};
use crate::events::{Parsed, sse_items};
use crate::exchange::{after_send, malformed, parse_json, sent_failure};
use crate::form::Form;
use crate::native_services::SERVICE_IMPLS;
use crate::spec::{ServiceUnits, SpecService, model_of};
use crate::stream::MAX_NDJSON_LINE_BYTES;
use crate::transport::PodRoute;

pub(crate) const IMAGE_FIELDS: [&str; 2] = ["image", "image[]"];
const IMAGE_EDIT_FIELDS: [&str; 3] = ["image", "image[]", MASK];
const IMAGE_VARIATION_FIELDS: [&str; 1] = ["image"];
const AUDIO_FIELDS: [&str; 1] = ["file"];
const OCTET_STREAM: &str = "application/octet-stream";
const MASK: &str = "mask";
const SSE: &str = "sse";
const POLL_INTERVAL: Duration = Duration::from_millis(1500);
const CLEANUP_WINDOW: Duration = Duration::from_secs(10);
const MAX_POLLS: u32 = 200;
const ANNOTATION_FIELDS: [&str; 2] = ["bbox_annotation_format", "document_annotation_format"];

/// A service implementation compiled in for an upstream whose wire format is not OpenAI shaped.
/// It translates between the gateway's canonical bodies and the upstream's: `request` maps the
/// canonical JSON request to the wire request, `response` maps the wire response to the canonical
/// body (JSON, or the audio bytes of a speech call). `bounded_by_request` says the canonical
/// request alone bounds the call, as for a declared OpenAI or Cohere shaped service.
/// A video service maps its job responses with `job_response` (given the job id the caller holds)
/// and creates below `submit_segments`. A batch service may cancel at `cancel_segments` and list
/// its results in pages (`paginated_results`, `results_page`) instead of an output file.
pub trait ServiceImpl: Send + Sync {
    fn service(&self) -> SpecService;
    fn request(&self, request: Value) -> Result<Value, UpstreamError>;
    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError>;
    fn bounded_by_request(&self) -> bool {
        false
    }

    /// The request keys outside the protocol type's own fields this implementation reads (user
    /// ruling 122); the gateway refuses every other one before dispatch. An entry that ends in
    /// `*` takes every key that starts with what precedes it (the bracketed fields of a form).
    /// The implementation still checks each value it takes.
    fn accepted_extra(&self) -> &'static [&'static str] {
        &[]
    }

    fn billed_queries(&self, requested: u64, _response: &search::Response) -> u64 {
        requested
    }

    fn http_get(&self) -> bool {
        false
    }

    fn job_response(&self, _job: Option<&str>, wire: Bytes) -> Result<Bytes, UpstreamError> {
        self.response(wire)
    }

    fn submit_segments(&self) -> &'static [&'static str] {
        &[]
    }

    /// The path segments below the service path that name `model`.
    fn model_segments(&self, _model: &str) -> Vec<String> {
        Vec::new()
    }

    /// The decisions request as the upstream takes it.
    fn decisions_request(&self, request: IrRequest) -> IrRequest {
        request
    }

    /// Whether the upstream route can be built for `model`; a model that cannot be carried in it
    /// is refused before anything is sent.
    fn serves_model(&self, _model: &str) -> bool {
        true
    }

    /// The whole path on the deployment's host that serves `model`, when it is not below the
    /// service's declared path (`base_path` is the path of the deployment's base URL).
    fn absolute_path(&self, _base_path: &str, _model: &str) -> Option<String> {
        None
    }

    /// The model the request body names for the deployment's `model`.
    fn request_model(&self, model: &str) -> String {
        model.to_owned()
    }

    /// Where the job `job` of a video service is polled when that is not below the service's
    /// declared path: path segments from the root of the deployment's host and a query (a task
    /// path such as `/api/v1/tasks/{id}`, or a query parameter that names the job). The URL is
    /// built on the deployment's own origin, so the key goes to no other host.
    fn job_location(&self, _job: &str) -> Option<JobLocation> {
        None
    }

    fn cancel_segments(&self, id: &str) -> Vec<String> {
        vec![id.to_owned(), "cancel".to_owned()]
    }

    fn paginated_results(&self) -> bool {
        false
    }

    fn results_page(&self, _wire: Bytes) -> Result<ResultsPage, UpstreamError> {
        Err(refusal(UpstreamErrorClass::BadRequest))
    }

    /// Whether the submit answer starts a job the call polls to its end. `polling_url` reads the
    /// URL of the job from the submit answer and `poll_result` reads one poll answer: the
    /// `PollStep` the answer says, an error when the job failed or the answer is not one it knows.
    /// A URL, the first or a later one, must lie in the deployment's origin or the call is
    /// refused, so the key never leaves it. `submit_path` names the segments the job is created
    /// below, from the deployment's model.
    fn polls(&self) -> bool {
        false
    }

    fn submit_path(&self, _model: &str) -> Result<Vec<String>, UpstreamError> {
        Ok(Vec::new())
    }

    fn polling_url(&self, _submitted: Bytes) -> Result<PollTarget, UpstreamError> {
        Err(refusal(UpstreamErrorClass::Server))
    }

    fn poll_result(&self, _polled: Bytes) -> Result<PollStep, UpstreamError> {
        Err(refusal(UpstreamErrorClass::Server))
    }

    /// Where an unpolled call goes below the service's declared path, and its query, read from
    /// the canonical request. A request the upstream cannot carry is refused here, before any
    /// send.
    fn target(&self, _request: &Value) -> Result<ServiceTarget, UpstreamError> {
        Ok(ServiceTarget::default())
    }

    /// Whether a transcription sends its one audio part as the whole request body, with the
    /// query `target` names, instead of as a multipart form.
    fn raw_audio(&self) -> bool {
        false
    }

    /// A request body that is not JSON, with its content type and the extra headers it needs
    /// (lowercase names), read from the canonical request. `None` sends `request` as JSON.
    fn raw_request(&self, _request: &Value) -> Result<Option<RawBody>, UpstreamError> {
        Ok(None)
    }

    /// The text fields of a multipart body that carries the whole request, read from the
    /// canonical request. `None` sends the request as JSON.
    fn form_request(&self, _request: &Value) -> Result<Option<Value>, UpstreamError> {
        Ok(None)
    }

    /// Whether the answer is the bytes of a file, not JSON.
    fn binary_answer(&self) -> bool {
        false
    }

    /// The text fields of a multipart transcription, variation or streamed edit, from the
    /// canonical fields.
    fn form_fields(&self, fields: Value) -> Result<Value, UpstreamError> {
        Ok(fields)
    }

    /// The file parts a streamed multipart edit may carry; any other part is refused before
    /// anything is sent.
    fn edit_parts(&self) -> &'static [&'static str] {
        &IMAGE_EDIT_FIELDS
    }

    /// Whether the clip of a finished video job is read at the upstream's OpenAI content route
    /// (`{videos}/{id}/content`) although the service is native.
    fn serves_content(&self) -> bool {
        false
    }

    /// Whether an edit's files are read whole, within `MAX_BUFFERED_EDIT_BYTES`, and written into
    /// the JSON body `edit_request` builds instead of streamed as multipart parts.
    fn buffers_upload(&self) -> bool {
        false
    }

    /// The JSON body of an edit from its canonical fields and its buffered `image` parts.
    fn edit_request(
        &self,
        _fields: Value,
        _images: Vec<BufferedFile>,
    ) -> Result<Value, UpstreamError> {
        Err(refusal(UpstreamErrorClass::BadRequest))
    }

    /// Whether the answer of a speech call is the address of the audio, not the audio: the
    /// engine then fetches it without the vendor credential, through the outbound URL policy,
    /// when `result_url_allowed` allows the address.
    fn fetches_result(&self) -> bool {
        false
    }

    /// Whether the audio may be fetched at `url`. Every other address is refused, the call has
    /// already run, so the failure is a sent one.
    fn result_url_allowed(&self, _url: &Url) -> bool {
        false
    }

    /// Where the audio of a transcription is stored before its job is created, when the upstream
    /// takes the file in a call of its own: path segments from the root of the deployment's host.
    /// Such a transcription is `upload_location`, `uploaded`, `staged_request`, the submit and the
    /// polls (`polls`, `PollStep::Fetch`, `poll_finished`), `staged_response`, then
    /// `staged_cleanup`.
    fn upload_location(&self) -> Option<JobLocation> {
        None
    }

    /// The id the upstream gave the stored audio, from the answer of the upload.
    fn uploaded(&self, _wire: Bytes) -> Result<String, UpstreamError> {
        Err(refusal(UpstreamErrorClass::Server))
    }

    /// The JSON body that creates the job from the upstream fields `form_fields` validated and the
    /// id of the stored audio.
    fn staged_request(&self, _fields: Value, _file: &str) -> Result<Value, UpstreamError> {
        Err(refusal(UpstreamErrorClass::BadRequest))
    }

    /// The document `staged_response` reads, from the poll answer `held` that said the job is done
    /// and the answer of the read `PollStep::Fetch` named.
    fn poll_finished(&self, _held: Bytes, _polled: Bytes) -> Result<Bytes, UpstreamError> {
        Err(refusal(UpstreamErrorClass::Server))
    }

    /// The canonical transcription from the document `poll_finished` built, shaped by the
    /// canonical request (its `response_format`).
    fn staged_response(&self, _answer: Bytes, _request: &Value) -> Result<Bytes, UpstreamError> {
        Err(refusal(UpstreamErrorClass::Server))
    }

    /// What is deleted once the transcription ended, in order, whether it succeeded or not: the
    /// job (when the submit answer `submitted` named one) and the stored audio `file`.
    fn staged_cleanup(&self, _file: &str, _submitted: Option<&Bytes>) -> Vec<JobLocation> {
        Vec::new()
    }

    /// Whether the upstream prices a transcription's audio seconds on its output side as well: the
    /// seconds are then bounded and settled as input and as output seconds.
    fn bills_output_seconds(&self) -> bool {
        false
    }
}

/// The largest result the engine fetches on a vendor's link.
pub const MAX_FETCHED_RESULT_BYTES: usize = 64 * 1024 * 1024;

/// The largest total of file bytes an edit that is read whole may carry; one byte more and the
/// call is refused, no file is cut short.
pub const MAX_BUFFERED_EDIT_BYTES: usize = 32 * 1024 * 1024;

/// One uploaded file, read whole.
pub struct BufferedFile {
    pub content_type: Option<String>,
    pub bytes: Bytes,
}

pub struct RawBody {
    pub content_type: &'static str,
    pub body: Bytes,
    pub headers: Vec<(&'static str, String)>,
}

/// The segments below the service's declared path and the query of one call.
#[derive(Default)]
pub struct ServiceTarget {
    pub segments: Vec<String>,
    pub query: Vec<(String, String)>,
}

/// The poll address of a video job on the deployment's host (`ServiceImpl::job_location`).
pub struct JobLocation {
    pub segments: Vec<String>,
    pub query: Vec<(String, String)>,
}

/// `location` on the origin of `base`: the id and every other segment is one escaped path segment
/// that cannot change the path.
fn job_url(base: &Url, location: &JobLocation) -> Result<Url, UpstreamError> {
    if !location
        .segments
        .iter()
        .all(|segment| is_plain_segment(segment))
    {
        return Err(refusal(UpstreamErrorClass::BadRequest));
    }
    let mut url = base.clone();
    url.set_query(None);
    url.path_segments_mut()
        .map_err(|()| refusal(UpstreamErrorClass::Server))?
        .clear()
        .extend(&location.segments);
    if !location.query.is_empty() {
        url.query_pairs_mut().extend_pairs(&location.query);
    }
    Ok(url)
}

/// The whole path on the deployment's host a native service names for `d`'s model, as a URL on the
/// deployment's origin.
fn host_path_url(native: Option<&dyn ServiceImpl>, d: &DeploymentView<'_>) -> Option<Url> {
    let path = native?.absolute_path(d.base_url.path(), &model_of(d))?;
    let mut url = d.base_url.clone();
    url.set_path(&path);
    url.set_query(None);
    Some(url)
}

/// Where the first poll reads: a URL the upstream named, or segments below the service path of the
/// deployment.
pub enum PollTarget {
    Url(String),
    Under(Vec<String>),
}

/// What one poll answer says: the job still runs, its result lives at another URL the next poll
/// reads (held to the deployment's origin like the first), the job is done and its result is read
/// at `target` (the answer `held` is handed to `ServiceImpl::poll_finished` with that read), or it
/// is done with the canonical response.
pub enum PollStep {
    Running,
    Next(String),
    Fetch { target: PollTarget, held: Bytes },
    Done(Bytes),
}

/// One page of a paginated batch result listing: its rows in the OpenAI batch row shape and the
/// token that asks for the next page, `None` on the last.
pub struct ResultsPage {
    pub rows: Vec<Value>,
    pub next: Option<String>,
}

/// Compiled-in service implementations by the id a spec names in `[services.*] native`.
pub type ServiceRegistry = phf::Map<&'static str, &'static dyn ServiceImpl>;

/// The OpenAI wire of the media services: the usage a response reports and the events of a
/// stream, shared by every adapter that speaks it.
pub mod wire {
    use bytes::Bytes;
    use litellm_domain::money::Quantity;
    use litellm_domain::router::UpstreamErrorClass;
    use litellm_domain::usage::{ServiceTier, ServiceUnit, Usage, VideoResolution};
    use litellm_ports::provider::{ImageStreamEvent, UpstreamError};
    use litellm_protocol::{audio, files, images, video};
    use rust_decimal::Decimal;
    use serde::Deserialize;
    use serde_json::{Map, Value};

    use crate::events::Parsed;
    use crate::exchange::{parse_json, refused, sent_failure};

    const PARTIAL: &str = ".partial_image";
    const COMPLETED: &str = ".completed";
    const ERROR: &str = "error";
    const TRANSCRIPT_DONE: &str = "transcript.text.done";
    const SPEECH_DONE: &str = "speech.audio.done";

    pub fn requested() -> Usage {
        Usage {
            requests: 1,
            ..Usage::default()
        }
    }

    pub fn searches(queries: u64) -> Usage {
        let mut usage = requested();
        usage.service.insert(
            ServiceUnit::SearchQueries { tier: None },
            Quantity::from_u64(queries),
        );
        usage
    }

    pub fn batch_total() -> Usage {
        Usage {
            service_tier: ServiceTier::Batch,
            ..Usage::default()
        }
    }

    /// Adds the `usage` object of one batch row: `prompt_tokens` and `completion_tokens` (chat) or
    /// `input_tokens` and `output_tokens` (responses, embeddings), with `cached_tokens` and
    /// `reasoning_tokens` among their details. `None` when a sum overflows. A row without usage
    /// counts as one request with no tokens.
    pub fn add_row(total: &mut Usage, row: &Value) -> Option<()> {
        let first = |names: &[&str]| names.iter().find_map(|name| row.get(*name)?.as_u64());
        let prompt = first(&["prompt_tokens", "input_tokens"]).unwrap_or(0);
        let completion = first(&["completion_tokens", "output_tokens"]).unwrap_or(0);
        let detail = |names: &[&str], field: &str| {
            names
                .iter()
                .find_map(|name| row.get(*name)?.get(field)?.as_u64())
                .unwrap_or(0)
        };
        let cached = detail(
            &["prompt_tokens_details", "input_tokens_details"],
            "cached_tokens",
        );
        let reasoning = detail(
            &["completion_tokens_details", "output_tokens_details"],
            "reasoning_tokens",
        );
        total.input_uncached = total
            .input_uncached
            .checked_add(prompt.saturating_sub(cached))?;
        total.cache_read = total.cache_read.checked_add(cached)?;
        total.output_text = total
            .output_text
            .checked_add(completion.saturating_sub(reasoning))?;
        total.output_reasoning = total.output_reasoning.checked_add(reasoning)?;
        total.requests = total.requests.checked_add(1)?;
        Some(())
    }

    /// Adds the usage of one answered batch row, which counts as one request. `None` when a sum
    /// overflows.
    pub fn add_usage(total: &mut Usage, row: &Usage) -> Option<()> {
        let counters = [
            (&mut total.input_uncached, row.input_uncached),
            (&mut total.cache_read, row.cache_read),
            (&mut total.cache_write_5m, row.cache_write_5m),
            (&mut total.cache_write_1h, row.cache_write_1h),
            (&mut total.cache_write_12h, row.cache_write_12h),
            (&mut total.output_text, row.output_text),
            (&mut total.output_reasoning, row.output_reasoning),
            (&mut total.audio_in, row.audio_in),
            (&mut total.audio_out, row.audio_out),
            (&mut total.image_in, row.image_in),
            (&mut total.image_out, row.image_out),
            (&mut total.video_in, row.video_in),
            (&mut total.cache_read_audio, row.cache_read_audio),
            (&mut total.cache_read_image, row.cache_read_image),
            (&mut total.citation, row.citation),
            (&mut total.requests, 1),
        ];
        for (slot, added) in counters {
            *slot = slot.checked_add(added)?;
        }
        for (kind, calls) in &row.server_tool_calls {
            let slot = total.server_tool_calls.entry(*kind).or_insert(0);
            *slot = slot.checked_add(*calls)?;
        }
        for (unit, quantity) in &row.service {
            let held = total
                .service
                .get(unit)
                .map_or(Some(quantity.value()), |held| {
                    held.value().checked_add(quantity.value())
                })?;
            total
                .service
                .insert(unit.clone(), Quantity::new(held).ok()?);
        }
        Some(())
    }

    pub fn images(usage: Option<&images::Usage>) -> Usage {
        let Some(usage) = usage else {
            return requested();
        };
        let mut out = requested();
        match &usage.input_tokens_details {
            Some(details) => {
                out.input_uncached = details.text_tokens.unwrap_or(0);
                out.image_in = details.image_tokens.unwrap_or(0);
            }
            None => out.input_uncached = usage.input_tokens.unwrap_or(0),
        }
        out.image_out = usage.output_tokens.unwrap_or(0);
        out
    }

    pub fn transcription(usage: Option<&audio::TranscriptionUsage>) -> Usage {
        let Some(usage) = usage else {
            return requested();
        };
        let mut out = requested();
        if usage.kind.as_deref() == Some("duration") {
            let seconds = usage
                .seconds
                .and_then(|seconds| Decimal::try_from(seconds).ok())
                .and_then(|seconds| Quantity::new(seconds).ok());
            if let Some(seconds) = seconds {
                out.service.insert(ServiceUnit::AudioInSeconds, seconds);
            }
            return out;
        }
        match &usage.input_token_details {
            Some(details) => {
                out.input_uncached = details.text_tokens.unwrap_or(0);
                out.audio_in = details.audio_tokens.unwrap_or(0);
            }
            None => out.audio_in = usage.input_tokens.unwrap_or(0),
        }
        out.output_text = usage.output_tokens.unwrap_or(0);
        out
    }

    /// The text fields of a file upload; `expires_after` is sent as its two bracketed fields.
    pub fn file_fields(request: &files::CreateRequest) -> Result<Value, UpstreamError> {
        let Value::Object(mut fields) =
            serde_json::to_value(request).map_err(|_| refused(UpstreamErrorClass::Server))?
        else {
            return Err(refused(UpstreamErrorClass::Server));
        };
        if let Some(Value::Object(expiry)) = fields.remove("expires_after") {
            let bracketed: Map<String, Value> = expiry
                .into_iter()
                .map(|(name, value)| (format!("expires_after[{name}]"), value))
                .collect();
            fields.extend(bracketed);
        }
        Ok(Value::Object(fields))
    }

    /// The tier label of a `WIDTHxHEIGHT` size: its shorter side, as `720p`.
    fn video_resolution(size: Option<&str>) -> VideoResolution {
        let label = size
            .and_then(|size| size.split_once('x'))
            .and_then(|(width, height)| Some(width.parse::<u32>().ok()?.min(height.parse().ok()?)))
            .map_or_else(|| "auto".to_owned(), |side| format!("{side}p"));
        VideoResolution::new(&label)
    }

    /// The usage of a finished video: its seconds at the tier its size names.
    pub fn video_usage(video: &video::Video) -> Usage {
        let mut usage = requested();
        let seconds = video
            .seconds
            .as_deref()
            .and_then(|seconds| seconds.parse::<Decimal>().ok())
            .and_then(|seconds| Quantity::new(seconds).ok());
        if let Some(seconds) = seconds {
            usage.service.insert(
                ServiceUnit::VideoOutSeconds {
                    resolution: video_resolution(video.size.as_deref()),
                },
                seconds,
            );
        }
        usage
    }

    fn count(object: &Value, name: &str) -> u64 {
        object.get(name).and_then(Value::as_u64).unwrap_or(0)
    }

    /// `usage` of the final event of a speech stream: text tokens in, audio tokens out.
    pub fn speech(usage: Option<&Value>) -> Usage {
        let Some(usage) = usage else {
            return requested();
        };
        let mut out = requested();
        out.input_uncached = count(usage, "input_tokens");
        out.audio_out = count(usage, "output_tokens");
        out
    }

    #[derive(Deserialize)]
    struct Head {
        #[serde(rename = "type")]
        kind: String,
    }

    pub fn image_event(data: &str) -> Result<Parsed<ImageStreamEvent>, UpstreamError> {
        let head: Head = parse_json(data.as_bytes())?;
        if head.kind == ERROR {
            return Err(sent_failure(UpstreamErrorClass::Server));
        }
        if head.kind.ends_with(PARTIAL) {
            let event: images::PartialImageEvent = parse_json(data.as_bytes())?;
            return Ok(Parsed::Event {
                chunk: ImageStreamEvent::Partial(event),
                terminal: None,
            });
        }
        if head.kind.ends_with(COMPLETED) {
            let event: images::CompletedEvent = parse_json(data.as_bytes())?;
            let terminal = images(event.usage.value());
            return Ok(Parsed::Event {
                chunk: ImageStreamEvent::Completed(event),
                terminal: Some(terminal),
            });
        }
        Ok(Parsed::Skip)
    }

    pub fn transcript_event(data: &str) -> Result<Parsed<audio::TranscriptEvent>, UpstreamError> {
        let event: audio::TranscriptEvent = parse_json(data.as_bytes())?;
        if event.kind == ERROR {
            return Err(sent_failure(UpstreamErrorClass::Server));
        }
        let terminal = (event.kind == TRANSCRIPT_DONE).then(|| transcription(event.usage.as_ref()));
        Ok(Parsed::Event {
            chunk: event,
            terminal,
        })
    }

    #[derive(Deserialize)]
    struct SpeechHead {
        #[serde(rename = "type")]
        kind: String,
        usage: Option<Value>,
    }

    pub fn speech_event(data: &str) -> Result<Parsed<Bytes>, UpstreamError> {
        let head: SpeechHead = parse_json(data.as_bytes())?;
        if head.kind == ERROR {
            return Err(sent_failure(UpstreamErrorClass::Server));
        }
        let terminal = (head.kind == SPEECH_DONE).then(|| speech(head.usage.as_ref()));
        Ok(Parsed::Event {
            chunk: Bytes::copy_from_slice(data.as_bytes()),
            terminal,
        })
    }
}

/// What one call carries besides its request.
struct Env<'a> {
    d: &'a DeploymentView<'a>,
    credentials: &'a ResolvedCredentials,
    timeouts: Timeouts,
    budget: Instant,
    route: PodRoute<'a>,
    cancel: CancellationToken,
}

impl<'a> Env<'a> {
    fn of<R>(call: &Call<'a, R>) -> Env<'a> {
        Env {
            d: call.deployment,
            credentials: call.credentials,
            timeouts: call.timeouts,
            budget: call.request_budget,
            route: PodRoute::of(call),
            cancel: call.cancel.clone(),
        }
    }
}

type Events<C> = BoxStream<'static, Result<StreamItem<C>, UpstreamError>>;
type Parser<C> = fn(&str) -> Result<Parsed<C>, UpstreamError>;

fn refusal(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

fn sent(err: UpstreamError) -> UpstreamError {
    UpstreamError { sent: true, ..err }
}

fn json_body<T: Serialize>(request: &T) -> Result<ServiceBody, UpstreamError> {
    serde_json::to_vec(request)
        .map(|bytes| ServiceBody::Json(Bytes::from(bytes)))
        .map_err(|_| refusal(UpstreamErrorClass::Server))
}

fn raw_body(raw: RawBody) -> Result<ServiceBody, UpstreamError> {
    let invalid = || refusal(UpstreamErrorClass::Server);
    let headers = raw
        .headers
        .into_iter()
        .map(|(name, value)| {
            Ok((
                HeaderName::from_bytes(name.as_bytes()).map_err(|_| invalid())?,
                HeaderValue::from_str(&value).map_err(|_| invalid())?,
            ))
        })
        .collect::<Result<Vec<_>, UpstreamError>>()?;
    Ok(ServiceBody::Raw {
        content_type: HeaderValue::from_static(raw.content_type),
        body: raw.body,
        headers,
    })
}

impl CompatAdapter {
    pub(crate) fn unserved_error(&self, service: SpecService) -> UpstreamError {
        tracing::error!(
            spec = %self.spec().spec().id,
            service = service.name(),
            "compat_service_has_no_implementation"
        );
        refusal(UpstreamErrorClass::Server)
    }

    /// The request keys outside the protocol type's fields a declared service takes (user ruling
    /// 122): the ones its native implementation reads; on the OpenAI wire none, but for the OCR
    /// annotation formats the call is priced by. A service whose native is not compiled in takes
    /// none (its call is refused anyway).
    pub(crate) fn service_accepted_extra(
        &self,
        service: SpecService,
    ) -> std::collections::BTreeSet<String> {
        let names: &[&str] = match self.native(service) {
            Ok(Some(native)) => native.accepted_extra(),
            Ok(None) if service == SpecService::Ocr => &ANNOTATION_FIELDS,
            Ok(None) | Err(_) => &[],
        };
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    pub(crate) fn native(
        &self,
        service: SpecService,
    ) -> Result<Option<&'static dyn ServiceImpl>, UpstreamError> {
        let declared = self.spec().spec().services.get(&service);
        let Some(id) = declared.and_then(|declared| declared.native.as_deref()) else {
            return Ok(None);
        };
        match SERVICE_IMPLS.get(id) {
            Some(native) => Ok(Some(*native)),
            None => Err(self.unserved_error(service)),
        }
    }

    fn service_body<T: Serialize>(
        &self,
        service: SpecService,
        request: &T,
    ) -> Result<ServiceBody, UpstreamError> {
        let Some(native) = self.native(service)? else {
            return json_body(request);
        };
        let canonical =
            serde_json::to_value(request).map_err(|_| refusal(UpstreamErrorClass::Server))?;
        if let Some(fields) = native.form_request(&canonical)? {
            let form = Form::new(&format!("litellm-{}", self.ids.ulid()))
                .fields(&fields)
                .map_err(|_| refusal(UpstreamErrorClass::Server))?;
            let (content_type, body) = form.finish()?;
            return Ok(ServiceBody::Raw {
                content_type,
                body,
                headers: Vec::new(),
            });
        }
        match native.raw_request(&canonical)? {
            Some(raw) => raw_body(raw),
            None => json_body(&native.request(canonical)?),
        }
    }

    fn service_target<T: Serialize>(
        &self,
        service: SpecService,
        request: &T,
    ) -> Result<ServiceTarget, UpstreamError> {
        let Some(native) = self.native(service)? else {
            return Ok(ServiceTarget::default());
        };
        let canonical =
            serde_json::to_value(request).map_err(|_| refusal(UpstreamErrorClass::Server))?;
        native.target(&canonical)
    }

    fn form_fields<T: Serialize>(
        &self,
        service: SpecService,
        fields: &T,
    ) -> Result<Value, UpstreamError> {
        let canonical =
            serde_json::to_value(fields).map_err(|_| refusal(UpstreamErrorClass::Server))?;
        match self.native(service)? {
            Some(native) => native.form_fields(canonical),
            None => Ok(canonical),
        }
    }

    fn audio_body(env: &Env<'_>, files: Vec<UploadPart>) -> Result<ServiceBody, UpstreamError> {
        let Ok([part]) = <[UploadPart; 1]>::try_from(files) else {
            return Err(refusal(UpstreamErrorClass::BadRequest));
        };
        if !AUDIO_FIELDS.contains(&part.field.as_str()) {
            return Err(refusal(UpstreamErrorClass::BadRequest));
        }
        Ok(ServiceBody::Upload {
            content_type: HeaderValue::from_static(OCTET_STREAM),
            source: part.body,
            cancel: env.cancel.clone(),
        })
    }

    fn units(&self, service: SpecService) -> Option<ServiceUnits> {
        self.spec()
            .spec()
            .services
            .get(&service)
            .map(|declared| declared.units)
    }

    fn upload<T: Serialize>(
        &self,
        env: &Env<'_>,
        fields: &T,
        files: Vec<UploadPart>,
        allowed: &[&str],
    ) -> Result<ServiceBody, UpstreamError> {
        let form = Form::new(&format!("litellm-{}", self.ids.ulid()))
            .fields(fields)
            .map_err(|_| refusal(UpstreamErrorClass::Server))?;
        let (content_type, source) = form.finish_streaming(files, allowed)?;
        Ok(ServiceBody::Upload {
            content_type,
            source,
            cancel: env.cancel.clone(),
        })
    }

    async fn unary(
        &self,
        env: &Env<'_>,
        service: SpecService,
        body: ServiceBody,
        target: &ServiceTarget,
    ) -> Result<Bytes, UpstreamError> {
        let native = self.native(service)?;
        if let Some(native) = native.filter(|native| native.polls()) {
            let submitted = self.submit_job(env, service, native, body).await?;
            return self.poll_job(env, service, native, submitted).await;
        }
        let by_model = if target.segments.is_empty() {
            native.map_or_else(Vec::new, |native| native.model_segments(&model_of(env.d)))
        } else {
            Vec::new()
        };
        let segments: Vec<&str> = target
            .segments
            .iter()
            .chain(&by_model)
            .map(String::as_str)
            .collect();
        let query: Vec<(&str, &str)> = target
            .query
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .collect();
        let accept = if service == SpecService::AudioSpeech
            || native.is_some_and(|native| native.binary_answer())
        {
            ANY_CONTENT
        } else {
            JSON
        };
        let on_host = host_path_url(native, env.d);
        let request = ResourceRequest {
            method: Method::POST,
            path: match &on_host {
                Some(url) => ResourcePath::Vendor(url),
                None => ResourcePath::Under(&segments),
            },
            query: &query,
            accept,
            streaming: false,
        };
        let out =
            self.resource_outbound(env.d, env.credentials, env.route, service, &request, body)?;
        let wire = self
            .exchange(out, service.protocol(), &env.timeouts, env.budget)
            .await?;
        match native {
            Some(native) => native.response(wire),
            None => Ok(wire),
        }
    }

    /// The answer of the call that creates the job a polling service runs, below the segments the
    /// native names for the deployment's model.
    async fn submit_job(
        &self,
        env: &Env<'_>,
        service: SpecService,
        native: &dyn ServiceImpl,
        body: ServiceBody,
    ) -> Result<Bytes, UpstreamError> {
        let segments = native.submit_path(&model_of(env.d))?;
        let segments: Vec<&str> = segments.iter().map(String::as_str).collect();
        let target = ResourceRequest {
            method: Method::POST,
            path: ResourcePath::Under(&segments),
            query: &[],
            accept: JSON,
            streaming: false,
        };
        let out =
            self.resource_outbound(env.d, env.credentials, env.route, service, &target, body)?;
        self.exchange(out, service.protocol(), &env.timeouts, env.budget)
            .await
    }

    /// The result a speech answer names by address: fetched by the outbound URL policy of the
    /// deployment's scope (an organization's is public-only), with no credential and no redirect,
    /// from an address the native allows, within the attempt's window and
    /// `MAX_FETCHED_RESULT_BYTES`. The synthesis already ran, so every failure here is a sent one.
    async fn fetch_result(
        &self,
        env: &Env<'_>,
        native: &dyn ServiceImpl,
        answer: &Bytes,
    ) -> Result<Bytes, UpstreamError> {
        let url = std::str::from_utf8(answer)
            .ok()
            .and_then(|text| Url::parse(text).ok())
            .ok_or_else(malformed)?;
        if !native.result_url_allowed(&url) {
            tracing::error!(spec = %self.spec().spec().id, "compat_result_address_refused");
            return Err(sent_failure(UpstreamErrorClass::Server));
        }
        let scope = env
            .d
            .row
            .owner_org
            .map_or(FetchScope::Platform, FetchScope::Org);
        let fetcher =
            HttpDocumentFetcher::new(Arc::new(self.http.clone()), self.global_policy.clone());
        let deadline = attempt_deadline(Instant::now(), env.timeouts.total_non_stream, env.budget);
        let fetch = async {
            let max = u64::try_from(MAX_FETCHED_RESULT_BYTES).unwrap_or(u64::MAX);
            fetcher
                .fetch(scope, &url, max)
                .await
                .map(|fetched| fetched.data)
                .map_err(|error| {
                    tracing::warn!(%error, "compat_result_fetch_failed");
                    sent_failure(UpstreamErrorClass::Server)
                })
        };
        complete_by(fetch, deadline).await
    }

    /// Polls the job a submit answer started until it is done, within the attempt's window and at
    /// most `MAX_POLLS` times. Every failure after the submit may have reached the upstream.
    async fn poll_job(
        &self,
        env: &Env<'_>,
        service: SpecService,
        native: &dyn ServiceImpl,
        submitted: Bytes,
    ) -> Result<Bytes, UpstreamError> {
        let mut location = native.polling_url(submitted)?;
        let mut held: Option<Bytes> = None;
        let deadline = attempt_deadline(Instant::now(), env.timeouts.total_non_stream, env.budget);
        let polling = async {
            for _ in 0..MAX_POLLS {
                let named;
                let segments: Vec<&str>;
                let path = match &location {
                    PollTarget::Url(text) => {
                        named = Url::parse(text).map_err(|_| malformed())?;
                        ResourcePath::Vendor(&named)
                    }
                    PollTarget::Under(parts) => {
                        segments = parts.iter().map(String::as_str).collect();
                        ResourcePath::Under(&segments)
                    }
                };
                let target = ResourceRequest {
                    method: Method::GET,
                    path,
                    query: &[],
                    accept: JSON,
                    streaming: false,
                };
                let out = self
                    .resource_outbound(
                        env.d,
                        env.credentials,
                        env.route,
                        service,
                        &target,
                        ServiceBody::Empty,
                    )
                    .map_err(sent)?;
                let wire = self
                    .exchange(out, service.protocol(), &env.timeouts, env.budget)
                    .await
                    .map_err(sent)?;
                let step = match held.take() {
                    Some(held) => PollStep::Done(native.poll_finished(held, wire)?),
                    None => native.poll_result(wire)?,
                };
                match step {
                    PollStep::Done(done) => return Ok(done),
                    PollStep::Fetch {
                        target,
                        held: carried,
                    } => {
                        held = Some(carried);
                        location = target;
                    }
                    PollStep::Next(next) => {
                        if matches!(&location, PollTarget::Url(current) if *current == next) {
                            return Err(malformed());
                        }
                        location = PollTarget::Url(next);
                    }
                    PollStep::Running => tokio::time::sleep(POLL_INTERVAL).await,
                }
            }
            Err(sent_failure(UpstreamErrorClass::Timeout))
        };
        complete_by(polling, deadline).await
    }

    async fn events<C: Send + 'static>(
        &self,
        env: &Env<'_>,
        service: SpecService,
        body: ServiceBody,
        parse: Parser<C>,
    ) -> Result<Events<C>, UpstreamError> {
        let out = self.service_outbound(env.d, env.credentials, env.route, service, body, true)?;
        let first_by = attempt_deadline(Instant::now(), env.timeouts.ttft, env.budget);
        let model = out.model.clone();
        let flags = out.flags;
        let opened = async {
            let sent = out.transport.send(out.request, &env.timeouts).await?;
            self.success(sent.response, service.protocol(), &model, flags)
                .await
        };
        let response = complete_by(opened, first_by).await?;
        Ok(stream_by(
            sse_items(response, parse),
            first_by,
            env.timeouts.idle,
            |item| matches!(item, StreamItem::Event(_)),
        )
        .boxed())
    }

    async fn image_call(
        &self,
        env: &Env<'_>,
        service: SpecService,
        body: ServiceBody,
        tier: ImageTier,
        streaming: bool,
        target: &ServiceTarget,
    ) -> Result<Outcome<images::Response, ImageStreamEvent>, UpstreamError> {
        if streaming {
            return Ok(Outcome::Stream(
                self.events(env, service, body, wire::image_event).await?,
            ));
        }
        let bytes = self.unary(env, service, body, target).await?;
        let response: images::Response = parse_json(&bytes)?;
        let units = self.units(service).unwrap_or(ServiceUnits::Count);
        let usage = image_usage(units, &tier, &response, tier.input_images);
        Ok(Outcome::Complete(response, usage))
    }
}

/// The `image` parts of an edit read whole. Any other part (a mask) is refused before a byte is
/// read, and a total over `MAX_BUFFERED_EDIT_BYTES` is refused, never truncated.
async fn buffer_images(
    files: Vec<UploadPart>,
    cancel: &CancellationToken,
) -> Result<Vec<BufferedFile>, UpstreamError> {
    if files
        .iter()
        .any(|part| !IMAGE_FIELDS.contains(&part.field.as_str()))
    {
        return Err(refusal(UpstreamErrorClass::BadRequest));
    }
    let mut total = 0usize;
    let mut images = Vec::with_capacity(files.len());
    for part in files {
        let mut body = part.body;
        let mut bytes = Vec::new();
        loop {
            let next = cancel
                .run_until_cancelled(body.next())
                .await
                .ok_or_else(|| refusal(UpstreamErrorClass::Connection))?;
            let Some(chunk) = next else { break };
            let chunk = chunk.map_err(|_| refusal(UpstreamErrorClass::BadRequest))?;
            total = total.saturating_add(chunk.len());
            if total > MAX_BUFFERED_EDIT_BYTES {
                return Err(refusal(UpstreamErrorClass::BadRequest));
            }
            bytes.extend_from_slice(&chunk);
        }
        images.push(BufferedFile {
            content_type: part.content_type,
            bytes: Bytes::from(bytes),
        });
    }
    Ok(images)
}

struct ImageTier {
    size: Option<String>,
    quality: Option<String>,
    input_images: Option<u64>,
}

/// The usage of an image response: the tokens it reports, else the images it carries in the
/// unit the spec declares, with the input images of an edit or a variation.
fn image_usage(
    units: ServiceUnits,
    tier: &ImageTier,
    response: &images::Response,
    input_images: Option<u64>,
) -> Usage {
    let reported = wire::images(response.usage.as_ref());
    if reported.image_out > 0 || reported.image_in > 0 || reported.input_uncached > 0 {
        return reported;
    }
    let produced = u64::try_from(response.data.len()).unwrap_or(u64::MAX);
    let output = match units {
        ServiceUnits::Pixels => {
            pixels(tier, response, produced).map(|total| (ServiceUnit::ImageOutPixels, total))
        }
        _ => Some((
            image_unit(tier.size.as_deref(), tier.quality.as_deref()),
            produced,
        )),
    };
    let Some((unit, quantity)) = output else {
        return reported;
    };
    let mut usage = Usage {
        requests: 1,
        usage_source: UsageSource::Estimated,
        ..Usage::default()
    };
    usage.service.insert(unit, Quantity::from_u64(quantity));
    if let Some(inputs) = input_images {
        usage
            .service
            .insert(ServiceUnit::ImageInCount, Quantity::from_u64(inputs));
    }
    usage
}

/// The pixels of `produced` images: the size the response names, else the one requested.
fn pixels(tier: &ImageTier, response: &images::Response, produced: u64) -> Option<u64> {
    let size = response
        .extra
        .get("size")
        .and_then(Value::as_str)
        .or(tier.size.as_deref())?;
    let (width, height) = pixels_of(size)?;
    u64::from(width)
        .checked_mul(u64::from(height))?
        .checked_mul(produced)
}

fn transcript_usage(units: ServiceUnits, response: &audio::TranscriptionResponse) -> Usage {
    let reported = wire::transcription(response.usage.as_ref());
    let unmetered = reported.service.is_empty()
        && reported.audio_in == 0
        && reported.input_uncached == 0
        && reported.output_text == 0;
    if !unmetered || units != ServiceUnits::Seconds {
        return reported;
    }
    wire::transcription(Some(&audio::TranscriptionUsage {
        kind: Some("duration".to_owned()),
        seconds: response.duration,
        ..audio::TranscriptionUsage::default()
    }))
}

impl CompatAdapter {
    /// A transcription whose audio the upstream stores first: the request is validated, the audio
    /// is streamed to the upstream's store (within `MAX_UPLOAD_BYTES`, never buffered), the job is
    /// created from the stored audio's id and polled, and the stored audio and the job are deleted
    /// afterwards whatever the outcome, a cancelled call included. Once the upload went, every
    /// failure is a sent one.
    ///
    /// The upload, once sent, is not interrupted (user ruling 2026-12-04): it runs in a task of
    /// its own to its answer within the attempt's limit, whatever the caller does. When the call
    /// was cancelled or went away by then, that task deletes the stored audio and the call ends as
    /// cancelled, so no stored audio is left at the upstream.
    async fn staged_transcription(
        &self,
        env: &Env<'_>,
        native: &'static dyn ServiceImpl,
        fields: &audio::TranscriptionRequest,
        files: Vec<UploadPart>,
    ) -> Result<Outcome<audio::TranscriptionResponse, audio::TranscriptEvent>, UpstreamError> {
        let service = SpecService::AudioTranscription;
        let location = native
            .upload_location()
            .ok_or_else(|| self.unserved_error(service))?;
        let canonical =
            serde_json::to_value(fields).map_err(|_| refusal(UpstreamErrorClass::Server))?;
        let wire_fields = native.form_fields(canonical.clone())?;
        let stored_at = job_url(env.d.base_url, &location)?;
        let uninterrupted = Env {
            cancel: CancellationToken::new(),
            ..*env
        };
        let body = self.upload(
            &uninterrupted,
            &serde_json::Map::new(),
            files,
            &AUDIO_FIELDS,
        )?;
        let target = ResourceRequest {
            method: Method::POST,
            path: ResourcePath::Vendor(&stored_at),
            query: &[],
            accept: JSON,
            streaming: false,
        };
        let out =
            self.resource_outbound(env.d, env.credentials, env.route, service, &target, body)?;
        let owner = StagedOwner::of(self, env, service, native);
        let (handoff, delivered) = tokio::sync::oneshot::channel();
        tokio::spawn(staged_upload(owner, out, env.cancel.clone(), handoff));
        let file = match delivered.await {
            Ok(Ok(uploaded)) => uploaded.adopt(),
            Ok(Err(error)) => return Err(error),
            Err(_) => return Err(sent_failure(UpstreamErrorClass::Server)),
        };
        let mut staged = StagedCleanup {
            adapter: self,
            env,
            service,
            native,
            file: &file,
            submitted: None,
            armed: true,
        };
        let answer = async {
            let body = json_body(&native.staged_request(wire_fields, &file)?)?;
            let created = self.submit_job(env, service, native, body).await?;
            staged.submitted = Some(created.clone());
            self.poll_job(env, service, native, created).await
        }
        .await;
        staged.finish().await;
        let shaped = native
            .staged_response(answer.map_err(sent)?, &canonical)
            .map_err(sent)?;
        let response: audio::TranscriptionResponse = parse_json(&shaped)?;
        let units = self.units(service).unwrap_or(ServiceUnits::Seconds);
        let mut usage = transcript_usage(units, &response);
        if native.bills_output_seconds()
            && let Some(seconds) = usage.service.get(&ServiceUnit::AudioInSeconds).copied()
        {
            usage.service.insert(ServiceUnit::AudioOutSeconds, seconds);
        }
        Ok(Outcome::Complete(response, usage))
    }
}

/// One delete of a staged transcription, built and ready to send.
struct StagedDelete {
    path: String,
    out: Outbound,
}

/// What a staged transcription left at the upstream. `finish` deletes it inline when the call
/// ended; a guard dropped while armed (the call was cancelled) hands the same deletes to a
/// detached task, so the upstream's job and stored audio never outlive a client that went away.
struct StagedCleanup<'a, 'e> {
    adapter: &'a CompatAdapter,
    env: &'a Env<'e>,
    service: SpecService,
    native: &'a dyn ServiceImpl,
    file: &'a str,
    submitted: Option<Bytes>,
    armed: bool,
}

/// The deletes `native` names for `file` (and the job `submitted`, if any), in its order. A
/// delete that cannot be built is logged and skipped.
fn staged_deletes(
    adapter: &CompatAdapter,
    env: &Env<'_>,
    service: SpecService,
    native: &dyn ServiceImpl,
    file: &str,
    submitted: Option<&Bytes>,
) -> Vec<StagedDelete> {
    let mut deletes = Vec::new();
    for location in native.staged_cleanup(file, submitted) {
        let built = job_url(env.d.base_url, &location).and_then(|url| {
            let target = ResourceRequest {
                method: Method::DELETE,
                path: ResourcePath::Vendor(&url),
                query: &[],
                accept: JSON,
                streaming: false,
            };
            adapter
                .resource_outbound(
                    env.d,
                    env.credentials,
                    env.route,
                    service,
                    &target,
                    ServiceBody::Empty,
                )
                .map(|out| StagedDelete {
                    path: url.path().to_owned(),
                    out,
                })
        });
        match built {
            Ok(delete) => deletes.push(delete),
            Err(error) => tracing::warn!(
                spec = %adapter.spec().spec().id,
                file = %file,
                class = ?error.class,
                "compat_staged_cleanup_failed"
            ),
        }
    }
    deletes
}

/// The parts of a staged transcription's call its upload task owns: the upload outlives a caller
/// that went away, so what deletes the stored audio cannot borrow from the call.
struct StagedOwner {
    adapter: CompatAdapter,
    row: DeploymentRow,
    captured_model: Option<String>,
    base_url: Url,
    provider_params: BTreeMap<String, String>,
    flags: Option<ModelFlags>,
    credentials: ResolvedCredentials,
    session: Option<String>,
    attempt_index: u16,
    timeouts: Timeouts,
    budget: Instant,
    service: SpecService,
    native: &'static dyn ServiceImpl,
}

impl StagedOwner {
    fn of(
        adapter: &CompatAdapter,
        env: &Env<'_>,
        service: SpecService,
        native: &'static dyn ServiceImpl,
    ) -> StagedOwner {
        StagedOwner {
            adapter: adapter.clone(),
            row: env.d.row.clone(),
            captured_model: env.d.captured_model.map(str::to_owned),
            base_url: env.d.base_url.clone(),
            provider_params: env.d.provider_params.clone(),
            flags: env.d.flags,
            credentials: env.credentials.clone(),
            session: env.route.session.map(str::to_owned),
            attempt_index: env.route.attempt_index,
            timeouts: env.timeouts,
            budget: env.budget,
            service,
            native,
        }
    }

    /// Deletes the stored audio `file` within `CLEANUP_WINDOW`; nothing else was created.
    async fn delete(self, file: String) {
        let d = DeploymentView {
            row: &self.row,
            captured_model: self.captured_model.as_deref(),
            base_url: &self.base_url,
            provider_params: &self.provider_params,
            flags: self.flags,
        };
        let env = Env {
            d: &d,
            credentials: &self.credentials,
            timeouts: self.timeouts,
            budget: self.budget,
            route: PodRoute {
                session: self.session.as_deref(),
                attempt_index: self.attempt_index,
            },
            cancel: CancellationToken::new(),
        };
        let deletes = staged_deletes(&self.adapter, &env, self.service, self.native, &file, None);
        let spec = self.adapter.spec().spec().id.clone();
        send_staged_deletes(spec, file, deletes, self.timeouts).await;
    }
}

/// The stored audio's id handed from the upload task to the call. Dropped undelivered (the call
/// went away between the send and the receive), it deletes the stored audio from a detached task.
struct UploadedFile {
    file: String,
    owner: Option<StagedOwner>,
}

impl UploadedFile {
    /// The id, now the call's own to clean up.
    fn adopt(mut self) -> String {
        self.owner = None;
        std::mem::take(&mut self.file)
    }
}

impl Drop for UploadedFile {
    fn drop(&mut self) {
        let Some(owner) = self.owner.take() else {
            return;
        };
        let file = std::mem::take(&mut self.file);
        match tokio::runtime::Handle::try_current() {
            Ok(runtime) => {
                runtime.spawn(owner.delete(file));
            }
            Err(_) => tracing::error!(
                spec = %owner.adapter.spec().spec().id,
                file = %file,
                "compat_staged_cleanup_not_spawned"
            ),
        }
    }
}

/// Sends the upload and reads the stored audio's id within the attempt's limit, never cut short
/// by the caller. A call cancelled or gone by then gets its stored audio deleted here and ends as
/// cancelled; otherwise the id is handed over.
async fn staged_upload(
    owner: StagedOwner,
    out: Outbound,
    cancel: CancellationToken,
    handoff: tokio::sync::oneshot::Sender<Result<UploadedFile, UpstreamError>>,
) {
    let stored = owner
        .adapter
        .exchange(out, None, &owner.timeouts, owner.budget)
        .await
        .and_then(|stored| owner.native.uploaded(stored));
    let file = match stored {
        Ok(file) => file,
        Err(error) => {
            if handoff.send(Err(error)).is_err() {
                tracing::debug!(
                    spec = %owner.adapter.spec().spec().id,
                    "compat_staged_upload_failed_after_the_call_went_away"
                );
            }
            return;
        }
    };
    if cancel.is_cancelled() || handoff.is_closed() {
        tracing::info!(
            spec = %owner.adapter.spec().spec().id,
            file = %file,
            "compat_staged_upload_cancelled"
        );
        owner.delete(file).await;
        if handoff
            .send(Err(sent_failure(UpstreamErrorClass::Connection)))
            .is_err()
        {
            tracing::debug!("compat_staged_upload_cancelled_after_the_call_went_away");
        }
        return;
    }
    let uploaded = UploadedFile {
        file,
        owner: Some(owner),
    };
    if let Err(Ok(mut undelivered)) = handoff.send(Ok(uploaded))
        && let Some(owner) = undelivered.owner.take()
    {
        owner.delete(std::mem::take(&mut undelivered.file)).await;
    }
}

impl StagedCleanup<'_, '_> {
    fn deletes(&self) -> Vec<StagedDelete> {
        staged_deletes(
            self.adapter,
            self.env,
            self.service,
            self.native,
            self.file,
            self.submitted.as_ref(),
        )
    }

    fn sender(&self, deletes: Vec<StagedDelete>) -> impl Future<Output = ()> + Send + use<> {
        send_staged_deletes(
            self.adapter.spec().spec().id.clone(),
            self.file.to_owned(),
            deletes,
            self.env.timeouts,
        )
    }

    /// Deletes inline, within a window of its own (the request's may be spent by then).
    async fn finish(mut self) {
        self.armed = false;
        let deletes = self.deletes();
        self.sender(deletes).await;
    }
}

impl Drop for StagedCleanup<'_, '_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let deletes = self.deletes();
        let sending = self.sender(deletes);
        match tokio::runtime::Handle::try_current() {
            Ok(runtime) => {
                runtime.spawn(sending);
            }
            Err(_) => tracing::error!(
                spec = %self.adapter.spec().spec().id,
                file = %self.file,
                "compat_staged_cleanup_not_spawned"
            ),
        }
    }
}

/// Sends the deletes one after another within `CLEANUP_WINDOW` in all. A 404 means the object is
/// gone already; any other failure is logged with the paths (which carry the job and file ids),
/// never an error of the call.
async fn send_staged_deletes(
    spec: String,
    file: String,
    deletes: Vec<StagedDelete>,
    timeouts: Timeouts,
) {
    let deadline = Instant::now()
        .checked_add(CLEANUP_WINDOW)
        .unwrap_or_else(Instant::now);
    for StagedDelete { path, out } in deletes {
        let attempt = async {
            let sent = out.transport.send(out.request, &timeouts).await?;
            match sent.response.status.as_u16() {
                status if sent.response.status.is_success() || status == NOT_FOUND => Ok(()),
                status => Err(UpstreamError {
                    status: Some(status),
                    ..sent_failure(UpstreamErrorClass::Server)
                }),
            }
        };
        if let Err(error) = complete_by(attempt, deadline).await {
            tracing::warn!(
                spec = %spec,
                file = %file,
                path = %path,
                class = ?error.class,
                status = ?error.status,
                "compat_staged_cleanup_failed"
            );
        }
    }
}

impl ImagesProvider for CompatAdapter {
    fn generate<'a>(
        &'a self,
        call: Call<'a, images::GenerateRequest>,
    ) -> CallResult<'a, images::Response, ImageStreamEvent> {
        Box::pin(async move {
            let env = Env::of(&call);
            let mut request = call.request;
            request.model = model_of(env.d).into_owned();
            let streaming = request.stream == Some(true);
            let tier = ImageTier {
                size: request.size.clone(),
                quality: request.quality.clone(),
                input_images: None,
            };
            let target = self.service_target(SpecService::ImagesGenerate, &request)?;
            let body = self.service_body(SpecService::ImagesGenerate, &request)?;
            let outcome = self
                .image_call(
                    &env,
                    SpecService::ImagesGenerate,
                    body,
                    tier,
                    streaming,
                    &target,
                )
                .await?;
            let polled = self
                .native(SpecService::ImagesGenerate)?
                .is_some_and(|native| native.polls());
            let asked = usize::try_from(request.n.unwrap_or(1)).unwrap_or(usize::MAX);
            let over = matches!(
                &outcome,
                Outcome::Complete(response, _) if polled && response.data.len() > asked
            );
            if over {
                return Err(malformed());
            }
            Ok(outcome)
        })
    }

    fn edit<'a>(
        &'a self,
        call: Call<'a, Upload<images::EditRequest>>,
    ) -> CallResult<'a, images::Response, ImageStreamEvent> {
        Box::pin(async move {
            let env = Env::of(&call);
            let Upload { mut fields, files } = call.request;
            let inputs = files.iter().filter(|part| part.field != MASK).count();
            if inputs == 0 {
                return Err(refusal(UpstreamErrorClass::BadRequest));
            }
            fields.model = model_of(env.d).into_owned();
            let streaming = fields.stream == Some(true);
            let tier = ImageTier {
                size: fields.size.clone(),
                quality: fields.quality.clone(),
                input_images: u64::try_from(inputs).ok(),
            };
            let body = match self
                .native(SpecService::ImagesEdit)?
                .filter(|native| native.buffers_upload())
            {
                Some(native) => {
                    let canonical = serde_json::to_value(&fields)
                        .map_err(|_| refusal(UpstreamErrorClass::Server))?;
                    let images = buffer_images(files, &env.cancel).await?;
                    let wire = native.edit_request(canonical, images)?;
                    json_body(&wire)?
                }
                None => match self.native(SpecService::ImagesEdit)? {
                    Some(native) => {
                        let canonical = serde_json::to_value(&fields)
                            .map_err(|_| refusal(UpstreamErrorClass::Server))?;
                        let form = native.form_fields(canonical)?;
                        self.upload(&env, &form, files, native.edit_parts())?
                    }
                    None => self.upload(&env, &fields, files, &IMAGE_EDIT_FIELDS)?,
                },
            };
            self.image_call(
                &env,
                SpecService::ImagesEdit,
                body,
                tier,
                streaming,
                &ServiceTarget::default(),
            )
            .await
        })
    }

    fn variation<'a>(
        &'a self,
        call: Call<'a, Upload<images::VariationRequest>>,
    ) -> UnaryResult<'a, images::Response> {
        Box::pin(async move {
            let env = Env::of(&call);
            let Upload { mut fields, files } = call.request;
            if files.len() != 1 {
                return Err(refusal(UpstreamErrorClass::BadRequest));
            }
            if fields.model.is_some() {
                fields.model = Some(model_of(env.d).into_owned());
            }
            let tier = ImageTier {
                size: fields.size.clone(),
                quality: None,
                input_images: Some(1),
            };
            let service = SpecService::ImagesVariation;
            let form = self.form_fields(service, &fields)?;
            let body = self.upload(&env, &form, files, &IMAGE_VARIATION_FIELDS)?;
            let bytes = self
                .unary(&env, service, body, &ServiceTarget::default())
                .await?;
            let response: images::Response = parse_json(&bytes)?;
            let units = self.units(service).unwrap_or(ServiceUnits::Count);
            let usage = image_usage(units, &tier, &response, tier.input_images);
            Ok((response, usage))
        })
    }
}

impl AudioProvider for CompatAdapter {
    fn transcribe<'a>(
        &'a self,
        call: Call<'a, Upload<audio::TranscriptionRequest>>,
    ) -> CallResult<'a, audio::TranscriptionResponse, audio::TranscriptEvent> {
        Box::pin(async move {
            let env = Env::of(&call);
            let Upload { mut fields, files } = call.request;
            if files.len() != 1 {
                return Err(refusal(UpstreamErrorClass::BadRequest));
            }
            fields.model = model_of(env.d).into_owned();
            let service = SpecService::AudioTranscription;
            if let Some(native) = self
                .native(service)?
                .filter(|native| native.upload_location().is_some())
            {
                return self
                    .staged_transcription(&env, native, &fields, files)
                    .await;
            }
            let target = self.service_target(service, &fields)?;
            let raw = self
                .native(service)?
                .is_some_and(|native| native.raw_audio());
            let body = if raw {
                Self::audio_body(&env, files)?
            } else {
                let form = self.form_fields(service, &fields)?;
                self.upload(&env, &form, files, &AUDIO_FIELDS)?
            };
            if fields.stream == Some(true) {
                return Ok(Outcome::Stream(
                    self.events(&env, service, body, wire::transcript_event)
                        .await?,
                ));
            }
            let bytes = self.unary(&env, service, body, &target).await?;
            let response: audio::TranscriptionResponse = parse_json(&bytes)?;
            let units = self.units(service).unwrap_or(ServiceUnits::Seconds);
            let usage = transcript_usage(units, &response);
            Ok(Outcome::Complete(response, usage))
        })
    }

    fn translate<'a>(
        &'a self,
        _: Call<'a, Upload<audio::TranslationRequest>>,
    ) -> UnaryResult<'a, audio::TranscriptionResponse> {
        Box::pin(std::future::ready(Err(refusal(
            UpstreamErrorClass::BadRequest,
        ))))
    }

    fn speech<'a>(&'a self, call: Call<'a, audio::SpeechRequest>) -> CallResult<'a, Bytes, Bytes> {
        Box::pin(async move {
            let env = Env::of(&call);
            let mut request = call.request;
            request.model = model_of(env.d).into_owned();
            let service = SpecService::AudioSpeech;
            let target = self.service_target(service, &request)?;
            let body = self.service_body(service, &request)?;
            if request.stream_format.as_deref() == Some(SSE) {
                return Ok(Outcome::Stream(
                    self.events(&env, service, body, wire::speech_event).await?,
                ));
            }
            let answer = self.unary(&env, service, body, &target).await?;
            let audio = match self
                .native(service)?
                .filter(|native| native.fetches_result())
            {
                Some(native) => self.fetch_result(&env, native, &answer).await?,
                None => answer,
            };
            Ok(Outcome::Complete(audio, wire::requested()))
        })
    }
}

pub(crate) fn json_bytes(value: &Value) -> u64 {
    serde_json::to_vec(value).map_or(u64::MAX, |bytes| {
        u64::try_from(bytes.len()).unwrap_or(u64::MAX)
    })
}

fn rerank_usage(units: ServiceUnits, response: &rerank::Response) -> Usage {
    let billed = response
        .meta
        .as_ref()
        .and_then(|meta| meta.billed_units.as_ref());
    let mut usage = wire::requested();
    match units {
        ServiceUnits::SearchUnits => {
            if let Some(units) = billed.and_then(|billed| billed.search_units) {
                usage
                    .service
                    .insert(ServiceUnit::RerankSearchUnits, Quantity::from_u64(units));
            }
        }
        ServiceUnits::Queries => {
            usage.usage_source = UsageSource::Estimated;
            usage
                .service
                .insert(ServiceUnit::RerankQueries, Quantity::from_u64(1));
        }
        ServiceUnits::Tokens => {
            if let Some(tokens) = billed.and_then(|billed| billed.input_tokens) {
                usage.input_uncached = tokens;
            }
        }
        _ => {}
    }
    usage
}

fn ocr_usage(units: ServiceUnits, annotated: bool, response: &ocr::Response) -> Usage {
    let mut usage = wire::requested();
    let processed = response
        .usage_info
        .as_ref()
        .map(|info| info.pages_processed);
    let (ServiceUnits::Pages, Some(pages)) = (units, processed) else {
        return usage;
    };
    usage
        .service
        .insert(ServiceUnit::OcrPages, Quantity::from_u64(pages));
    if annotated {
        usage
            .service
            .insert(ServiceUnit::OcrAnnotationPages, Quantity::from_u64(pages));
    }
    usage
}

pub(crate) fn ocr_annotated(request: &ocr::Request) -> bool {
    ANNOTATION_FIELDS.iter().any(|field| {
        request
            .extra
            .get(*field)
            .is_some_and(|value| !value.is_null())
    })
}

fn is_inline_document(document: &Value) -> bool {
    let Some(object) = document.as_object() else {
        return false;
    };
    let field = match object.get("type").and_then(Value::as_str) {
        Some("document_url") => "document_url",
        Some("image_url") => "image_url",
        _ => return false,
    };
    object
        .get(field)
        .and_then(|value| value.as_str().or_else(|| value.get("url")?.as_str()))
        .is_some_and(|url| url.trim_start().to_ascii_lowercase().starts_with("data:"))
}

impl CompatAdapter {
    async fn json_service<Req: Serialize, Resp: DeserializeOwned>(
        &self,
        env: &Env<'_>,
        service: SpecService,
        request: &Req,
    ) -> Result<Resp, UpstreamError> {
        let body = self.service_body(service, request)?;
        let bytes = self
            .unary(env, service, body, &ServiceTarget::default())
            .await?;
        parse_json(&bytes)
    }
}

impl ModerationsProvider for CompatAdapter {
    fn moderate<'a>(
        &'a self,
        call: Call<'a, moderations::Request>,
    ) -> UnaryResult<'a, moderations::Response> {
        Box::pin(async move {
            let env = Env::of(&call);
            let mut request = call.request;
            request.model = Some(model_of(env.d).into_owned());
            let response = self
                .json_service(&env, SpecService::Moderations, &request)
                .await?;
            Ok((response, wire::requested()))
        })
    }
}

impl RerankProvider for CompatAdapter {
    fn rerank<'a>(&'a self, call: Call<'a, rerank::Request>) -> UnaryResult<'a, rerank::Response> {
        Box::pin(async move {
            let env = Env::of(&call);
            let mut request = call.request;
            request.model = model_of(env.d).into_owned();
            let service = SpecService::Rerank;
            if self
                .native(service)?
                .is_some_and(|native| !native.serves_model(&request.model))
            {
                return Err(refusal(UpstreamErrorClass::BadRequest));
            }
            let response: rerank::Response = self.json_service(&env, service, &request).await?;
            let units = self.units(service).unwrap_or(ServiceUnits::SearchUnits);
            let usage = rerank_usage(units, &response);
            Ok((response, usage))
        })
    }
}

impl CompatAdapter {
    fn wire_model(&self, service: SpecService, model: &str) -> Result<String, UpstreamError> {
        Ok(self
            .native(service)?
            .map_or_else(|| model.to_owned(), |native| native.request_model(model)))
    }
}

impl CompatAdapter {
    fn serves_decisions_model(&self, model: &str) -> Result<(), UpstreamError> {
        let served = self
            .spec()
            .spec()
            .services
            .get(&SpecService::Decisions)
            .is_none_or(|service| service.models.is_empty() || service.models.contains(model));
        let carried = self
            .native(SpecService::Decisions)?
            .is_none_or(|native| native.serves_model(model));
        if served && carried {
            return Ok(());
        }
        Err(refusal(UpstreamErrorClass::BadRequest))
    }
}

impl DecisionsProvider for CompatAdapter {
    fn caps(&self, d: &DeploymentView<'_>) -> DecisionsCaps {
        let flag = |name: &str| d.provider_params.get(name).map(String::as_str) == Some("true");
        let declared = self
            .spec()
            .spec()
            .services
            .get(&SpecService::Decisions)
            .and_then(|service| service.images.as_ref());
        let images = declared.filter(|spec| spec.requires_param.as_deref().is_none_or(flag));
        let box_allowed =
            declared.is_none_or(|spec| spec.requires_param.is_none() || images.is_some());
        DecisionsCaps {
            assets: images.is_some_and(|spec| spec.assets),
            box_questions: flag("box_questions") && box_allowed,
            images: images.map(|spec| ImageLimits {
                max_images: spec.max_images,
                max_image_bytes: spec.max_image_bytes,
                max_total_bytes: spec.max_total_bytes,
                media_types: (!spec.media_types.is_empty()).then(|| spec.media_types.clone()),
            }),
            ..DecisionsCaps::default()
        }
    }

    fn decide<'a>(&'a self, call: Call<'a, DecisionsCall>) -> UnaryResult<'a, IrResponse> {
        Box::pin(async move {
            let env = Env::of(&call);
            let request = match self.native(SpecService::Decisions)? {
                Some(native) => native.decisions_request(call.request.request),
                None => call.request.request,
            };
            let model = model_of(env.d);
            self.serves_decisions_model(&model)?;
            let wire_model = self.wire_model(SpecService::Decisions, &model)?;
            let body = request_body(Wire::SystemOne, &wire_model, &request)?;
            let body = match self.native(SpecService::Decisions)? {
                Some(native) => native.request(body)?,
                None => body,
            };
            let bytes = self
                .unary(
                    &env,
                    SpecService::Decisions,
                    json_body(&body)?,
                    &ServiceTarget::default(),
                )
                .await?;
            answer(Wire::SystemOne, &bytes, &request)
        })
    }
}

impl ExtractionProvider for CompatAdapter {
    fn extract<'a>(
        &'a self,
        call: Call<'a, ExtractionCall>,
    ) -> UnaryResult<'a, ExtractionResponse> {
        Box::pin(async move {
            let env = Env::of(&call);
            let wire_model = self.wire_model(SpecService::Extraction, &model_of(env.d))?;
            let body = extraction::to_json(&wire_model, &call.request.request);
            let bytes = self
                .unary(
                    &env,
                    SpecService::Extraction,
                    json_body(&body)?,
                    &ServiceTarget::default(),
                )
                .await?;
            let (value, usage) = extraction_answer(&bytes)?;
            Ok((ExtractionResponse(value), usage))
        })
    }
}

impl OcrProvider for CompatAdapter {
    fn ocr<'a>(&'a self, call: Call<'a, ocr::Request>) -> UnaryResult<'a, ocr::Response> {
        Box::pin(async move {
            let env = Env::of(&call);
            let mut request = call.request;
            if !is_inline_document(&request.document) {
                return Err(refusal(UpstreamErrorClass::BadRequest));
            }
            request.model = model_of(env.d).into_owned();
            let service = SpecService::Ocr;
            let response: ocr::Response = self.json_service(&env, service, &request).await?;
            let units = self.units(service).unwrap_or(ServiceUnits::Pages);
            let usage = ocr_usage(units, ocr_annotated(&request), &response);
            Ok((response, usage))
        })
    }
}

const UNSUPPORTED: u16 = 501;
const NOT_FOUND: u16 = 404;
const CONFLICT: u16 = 409;
const BATCH_MODEL: &str = "model";
const FILE_FIELD: &str = "file";

impl<'a> Env<'a> {
    fn bare(d: &'a DeploymentView<'a>, credentials: &'a ResolvedCredentials) -> Env<'a> {
        let timeouts = Timeouts::default();
        Env {
            d,
            credentials,
            timeouts,
            budget: Instant::now()
                .checked_add(timeouts.total_non_stream)
                .unwrap_or_else(Instant::now),
            route: PodRoute {
                session: None,
                attempt_index: 0,
            },
            cancel: CancellationToken::new(),
        }
    }
}

impl CompatAdapter {
    async fn resource_bytes(
        &self,
        env: &Env<'_>,
        service: SpecService,
        method: Method,
        path: ResourcePath<'_>,
        body: ServiceBody,
    ) -> Result<Bytes, UpstreamError> {
        self.resource_bytes_query(env, service, method, path, &[], body)
            .await
    }

    async fn resource_bytes_query(
        &self,
        env: &Env<'_>,
        service: SpecService,
        method: Method,
        path: ResourcePath<'_>,
        query: &[(&str, &str)],
        body: ServiceBody,
    ) -> Result<Bytes, UpstreamError> {
        let target = ResourceRequest {
            method,
            path,
            query,
            accept: JSON,
            streaming: false,
        };
        let out =
            self.resource_outbound(env.d, env.credentials, env.route, service, &target, body)?;
        self.exchange(out, None, &env.timeouts, env.budget).await
    }

    async fn resource_json<R: DeserializeOwned>(
        &self,
        env: &Env<'_>,
        service: SpecService,
        method: Method,
        path: ResourcePath<'_>,
        body: ServiceBody,
    ) -> Result<R, UpstreamError> {
        parse_json(
            &self
                .resource_bytes(env, service, method, path, body)
                .await?,
        )
    }

    async fn resource_delete(
        &self,
        env: &Env<'_>,
        service: SpecService,
        id: &str,
    ) -> Result<DeleteOutcome, UpstreamError> {
        let path = ResourcePath::Under(&[id]);
        match self
            .resource_bytes(env, service, Method::DELETE, path, ServiceBody::Empty)
            .await
        {
            Ok(_) => Ok(DeleteOutcome::Deleted),
            Err(err) if err.status == Some(NOT_FOUND) => Ok(DeleteOutcome::AlreadyGone),
            Err(err) => Err(err),
        }
    }

    async fn resource_content(
        &self,
        env: &Env<'_>,
        service: SpecService,
        id: &str,
    ) -> Result<BoxStream<'static, Result<Bytes, UpstreamError>>, UpstreamError> {
        let target = ResourceRequest {
            method: Method::GET,
            path: ResourcePath::Content { id },
            query: &[],
            accept: ANY_CONTENT,
            streaming: false,
        };
        let out = self.resource_outbound(
            env.d,
            env.credentials,
            env.route,
            service,
            &target,
            ServiceBody::Empty,
        )?;
        let first_by = attempt_deadline(Instant::now(), env.timeouts.ttft, env.budget);
        let model = out.model.clone();
        let flags = out.flags;
        let opened = async {
            let sent = out.transport.send(out.request, &env.timeouts).await?;
            self.success(sent.response, None, &model, flags).await
        };
        let response = complete_by(opened, first_by).await?;
        let chunks = response
            .into_stream()
            .map(|chunk| chunk.map_err(|err| after_send(&err)));
        Ok(stream_by(chunks, first_by, env.timeouts.idle, |_| true).boxed())
    }

    fn job_phase<S>(&self, service: SpecService, literal: &str, status: S) -> JobPoll<S> {
        let ended = self
            .spec()
            .spec()
            .services
            .get(&service)
            .and_then(|declared| declared.status_map.get(literal))
            .map(|end| end.terminal());
        match ended {
            Some(terminal) => JobPoll::Terminal(status, terminal),
            None => JobPoll::Running(status),
        }
    }
}

impl FilesProvider for CompatAdapter {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, Upload<files::CreateRequest>>,
    ) -> ProviderFuture<'a, Created<files::File>> {
        Box::pin(async move {
            let env = Env::of(&call);
            let Upload { fields, files } = call.request;
            if files.len() != 1 {
                return Err(refusal(UpstreamErrorClass::BadRequest));
            }
            let body = self.upload(&env, &wire::file_fields(&fields)?, files, &[FILE_FIELD])?;
            let file: files::File = self
                .resource_json(
                    &env,
                    SpecService::Files,
                    Method::POST,
                    ResourcePath::Under(&[]),
                    body,
                )
                .await?;
            Ok(Created {
                reference: ProviderResourceRef::new(file.id.clone()),
                view: file,
            })
        })
    }

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, files::File> {
        Box::pin(async move {
            self.resource_json(
                &Env::bare(d, c),
                SpecService::Files,
                Method::GET,
                ResourcePath::Under(&[file.expose()]),
                ServiceBody::Empty,
            )
            .await
        })
    }

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(async move {
            self.resource_delete(&Env::bare(d, c), SpecService::Files, file.expose())
                .await
        })
    }

    fn content_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, BoxStream<'static, Result<Bytes, UpstreamError>>> {
        Box::pin(async move {
            self.resource_content(&Env::bare(d, c), SpecService::Files, file.expose())
                .await
        })
    }
}

impl CompatAdapter {
    async fn video_json(
        &self,
        env: &Env<'_>,
        method: Method,
        path: ResourcePath<'_>,
        body: ServiceBody,
        job: Option<&str>,
    ) -> Result<video::Video, UpstreamError> {
        let wire = self
            .resource_bytes(env, SpecService::VideoCreate, method, path, body)
            .await?;
        let canonical = match self.native(SpecService::VideoCreate)? {
            Some(native) => native.job_response(job, wire)?,
            None => wire,
        };
        parse_json(&canonical)
    }
}

impl VideoProvider for CompatAdapter {
    fn submit<'a>(&'a self, call: Call<'a, VideoRequest>) -> ProviderFuture<'a, ProviderJobRef> {
        Box::pin(async move {
            let env = Env::of(&call);
            let native = self.native(SpecService::VideoCreate)?;
            if native.is_some() && !matches!(call.request, VideoRequest::Create(_)) {
                return Err(refusal(UpstreamErrorClass::BadRequest));
            }
            let (segments, body): (Vec<String>, ServiceBody) = match call.request {
                VideoRequest::Create(mut request) => {
                    if request.model.is_some() {
                        request.model = Some(model_of(env.d).into_owned());
                    }
                    let below = native.map_or(&[][..], |native| native.submit_segments());
                    (
                        below.iter().map(|segment| (*segment).to_owned()).collect(),
                        self.service_body(SpecService::VideoCreate, &request)?,
                    )
                }
                VideoRequest::CreateFromReference { .. } | VideoRequest::Character { .. } => {
                    return Err(refusal(UpstreamErrorClass::BadRequest));
                }
                VideoRequest::Remix { source, request } => (
                    vec![source.expose().to_owned(), "remix".to_owned()],
                    json_body(&request)?,
                ),
                VideoRequest::Edit {
                    source,
                    mut request,
                } => {
                    source.expose().clone_into(&mut request.video.id);
                    (vec!["edits".to_owned()], json_body(&request)?)
                }
                VideoRequest::Extend {
                    source,
                    mut request,
                } => {
                    source.expose().clone_into(&mut request.video.id);
                    (vec!["extensions".to_owned()], json_body(&request)?)
                }
            };
            let segments: Vec<&str> = segments.iter().map(String::as_str).collect();
            let on_host = host_path_url(native, env.d);
            let path = match &on_host {
                Some(url) => ResourcePath::Vendor(url),
                None => ResourcePath::Under(&segments),
            };
            let started = self
                .video_json(&env, Method::POST, path, body, None)
                .await?;
            Ok(ProviderJobRef::new(started.id))
        })
    }

    fn poll<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<video::Video>> {
        Box::pin(async move {
            let located = self
                .native(SpecService::VideoCreate)?
                .and_then(|native| native.job_location(job.expose()))
                .map(|location| job_url(d.base_url, &location))
                .transpose()?;
            let under = [job.expose()];
            let path = match &located {
                Some(url) => ResourcePath::Vendor(url),
                None => ResourcePath::Under(&under),
            };
            let polled = self
                .video_json(
                    &Env::bare(d, c),
                    Method::GET,
                    path,
                    ServiceBody::Empty,
                    Some(job.expose()),
                )
                .await;
            match polled {
                Ok(status) => {
                    let literal = status.status.clone();
                    Ok(self.job_phase(SpecService::VideoCreate, &literal, status))
                }
                Err(err) if err.status == Some(NOT_FOUND) => Ok(JobPoll::NotFound),
                Err(err) => Err(err),
            }
        })
    }

    fn cancel<'a>(
        &'a self,
        _d: &'a DeploymentView<'a>,
        _c: &'a ResolvedCredentials,
        _job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        Box::pin(std::future::ready(Err(UpstreamError {
            status: Some(UNSUPPORTED),
            ..refusal(UpstreamErrorClass::BadRequest)
        })))
    }

    fn finalize<'a>(
        &'a self,
        _d: &'a DeploymentView<'a>,
        _c: &'a ResolvedCredentials,
        _job: &'a ProviderJobRef,
        status: &'a video::Video,
    ) -> ProviderFuture<'a, Usage> {
        Box::pin(std::future::ready(Ok(wire::video_usage(status))))
    }

    fn content_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, BoxStream<'static, Result<Bytes, UpstreamError>>> {
        Box::pin(async move {
            if self
                .native(SpecService::VideoCreate)?
                .is_some_and(|native| !native.serves_content())
            {
                return Err(refusal(UpstreamErrorClass::BadRequest));
            }
            self.resource_content(&Env::bare(d, c), SpecService::VideoCreate, job.expose())
                .await
        })
    }
}

#[derive(Deserialize)]
struct BatchRow {
    response: Option<BatchRowResponse>,
}

#[derive(Deserialize)]
struct BatchRowResponse {
    status_code: Option<u64>,
    body: Option<Value>,
}

const BATCH_ROW_OK: u64 = 200;
const RESULTS_SEGMENT: &str = "results";
const RESULTS_PAGE_LIMIT: &str = "100";
const RESULTS_PAGE_TOKEN: &str = "pagination_token";
const MAX_RESULT_PAGES: usize = 10_000;

fn add_batch_line(total: &mut Usage, line: &[u8]) -> Result<(), UpstreamError> {
    if line.trim_ascii().is_empty() {
        return Ok(());
    }
    let row: BatchRow = serde_json::from_slice(line).map_err(|_| malformed())?;
    add_batch_row(total, row)
}

fn add_batch_row(total: &mut Usage, row: BatchRow) -> Result<(), UpstreamError> {
    let Some(BatchRowResponse {
        status_code,
        body: Some(body),
    }) = row.response
    else {
        return Ok(());
    };
    if status_code.is_some_and(|code| code != BATCH_ROW_OK) {
        return Ok(());
    }
    wire::add_row(total, body.get("usage").unwrap_or(&Value::Null))
        .ok_or_else(|| sent_failure(UpstreamErrorClass::Server))
}

impl CompatAdapter {
    async fn batch_json(
        &self,
        env: &Env<'_>,
        method: Method,
        path: ResourcePath<'_>,
        body: ServiceBody,
    ) -> Result<batches::Batch, UpstreamError> {
        let wire = self
            .resource_bytes(env, SpecService::Batches, method, path, body)
            .await?;
        let canonical = match self.native(SpecService::Batches)? {
            Some(native) => native.response(wire)?,
            None => wire,
        };
        parse_json(&canonical)
    }

    async fn sum_batch_pages(
        &self,
        env: &Env<'_>,
        native: &dyn ServiceImpl,
        job: &str,
        total: &mut Usage,
    ) -> Result<(), UpstreamError> {
        let mut token: Option<String> = None;
        for _ in 0..MAX_RESULT_PAGES {
            let mut query = vec![("limit", RESULTS_PAGE_LIMIT)];
            if let Some(token) = &token {
                query.push((RESULTS_PAGE_TOKEN, token));
            }
            let wire = self
                .resource_bytes_query(
                    env,
                    SpecService::Batches,
                    Method::GET,
                    ResourcePath::Under(&[job, RESULTS_SEGMENT]),
                    &query,
                    ServiceBody::Empty,
                )
                .await?;
            let page = native.results_page(wire)?;
            for row in page.rows {
                let row: BatchRow = serde_json::from_value(row).map_err(|_| malformed())?;
                add_batch_row(total, row)?;
            }
            match page.next {
                Some(next) => token = Some(next),
                None => return Ok(()),
            }
        }
        Err(malformed())
    }

    async fn sum_batch_file(
        &self,
        env: &Env<'_>,
        file: &str,
        total: &mut Usage,
    ) -> Result<(), UpstreamError> {
        let mut chunks = self.resource_content(env, SpecService::Files, file).await?;
        let mut pending = Vec::new();
        while let Some(chunk) = chunks.next().await {
            pending.extend_from_slice(&chunk?);
            while let Some(end) = pending.iter().position(|byte| *byte == b'\n') {
                let line: Vec<u8> = pending.drain(..=end).collect();
                add_batch_line(total, &line)?;
            }
            if pending.len() > MAX_NDJSON_LINE_BYTES {
                return Err(malformed());
            }
        }
        add_batch_line(total, &pending)
    }
}

impl BatchesProvider for CompatAdapter {
    fn submit<'a>(
        &'a self,
        call: Call<'a, batches::CreateRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        Box::pin(async move {
            let env = Env::of(&call);
            let mut request = serde_json::to_value(&call.request)
                .map_err(|_| refusal(UpstreamErrorClass::Server))?;
            if self.native(SpecService::Batches)?.is_some()
                && let Some(fields) = request.as_object_mut()
            {
                fields.insert(
                    BATCH_MODEL.to_owned(),
                    Value::String(model_of(env.d).into_owned()),
                );
            }
            let body = self.service_body(SpecService::Batches, &request)?;
            let started = self
                .batch_json(&env, Method::POST, ResourcePath::Under(&[]), body)
                .await?;
            Ok(ProviderJobRef::new(started.id))
        })
    }

    fn poll<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<batches::Batch>> {
        Box::pin(async move {
            let polled = self
                .batch_json(
                    &Env::bare(d, c),
                    Method::GET,
                    ResourcePath::Under(&[job.expose()]),
                    ServiceBody::Empty,
                )
                .await;
            match polled {
                Ok(status) => {
                    let literal = status.status.clone();
                    Ok(self.job_phase(SpecService::Batches, &literal, status))
                }
                Err(err) if err.status == Some(NOT_FOUND) => Ok(JobPoll::NotFound),
                Err(err) => Err(err),
            }
        })
    }

    fn cancel<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        Box::pin(async move {
            let segments = match self.native(SpecService::Batches)? {
                Some(native) => native.cancel_segments(job.expose()),
                None => vec![job.expose().to_owned(), "cancel".to_owned()],
            };
            let segments: Vec<&str> = segments.iter().map(String::as_str).collect();
            let path = ResourcePath::Under(&segments);
            match self
                .resource_bytes(
                    &Env::bare(d, c),
                    SpecService::Batches,
                    Method::POST,
                    path,
                    ServiceBody::Empty,
                )
                .await
            {
                Ok(_) => Ok(CancelAck::Accepted),
                Err(err) if err.status == Some(CONFLICT) => Ok(CancelAck::AlreadyTerminal),
                Err(err) => Err(err),
            }
        })
    }

    fn finalize<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
        status: &'a batches::Batch,
    ) -> ProviderFuture<'a, Usage> {
        Box::pin(async move {
            let env = Env::bare(d, c);
            let mut total = wire::batch_total();
            if let Some(native) = self
                .native(SpecService::Batches)?
                .filter(|native| native.paginated_results())
            {
                self.sum_batch_pages(&env, native, job.expose(), &mut total)
                    .await?;
                return Ok(total);
            }
            for file in [&status.output_file_id, &status.error_file_id] {
                if let Some(file) = file.value() {
                    self.sum_batch_file(&env, file, &mut total).await?;
                }
            }
            Ok(total)
        })
    }
}

/// A search call carries at least one query and none of them is blank: an empty list would run at
/// the vendor while metering no unit, a blank string runs a call that returns nothing.
fn has_usable_queries(request: &search::Request) -> bool {
    match &request.query {
        search::Query::One(query) => !query.trim().is_empty(),
        search::Query::Many(queries) => {
            !queries.is_empty() && queries.iter().all(|query| !query.trim().is_empty())
        }
    }
}

fn query_pairs(body: &ServiceBody) -> Result<Vec<(String, String)>, UpstreamError> {
    let ServiceBody::Json(bytes) = body else {
        return Err(refusal(UpstreamErrorClass::Server));
    };
    let Ok(Value::Object(fields)) = serde_json::from_slice(bytes) else {
        return Err(refusal(UpstreamErrorClass::Server));
    };
    fields
        .into_iter()
        .map(|(name, value)| match value {
            Value::String(text) => Ok((name, text)),
            Value::Number(number) => Ok((name, number.to_string())),
            Value::Bool(flag) => Ok((name, flag.to_string())),
            _ => Err(refusal(UpstreamErrorClass::BadRequest)),
        })
        .collect()
}

impl SearchProvider for CompatAdapter {
    fn default_base_url(&self) -> Option<url::Url> {
        self.spec().deployment_base_url(None).ok()
    }

    fn accepted_search_extra(&self) -> std::collections::BTreeSet<String> {
        self.service_accepted_extra(SpecService::Search)
    }

    fn search<'a>(&'a self, call: Call<'a, search::Request>) -> UnaryResult<'a, search::Response> {
        Box::pin(async move {
            if !has_usable_queries(&call.request) {
                return Err(refusal(UpstreamErrorClass::BadRequest));
            }
            let env = Env::of(&call);
            let queries = call.request.query_count();
            let native = self.native(SpecService::Search)?;
            let body = self.service_body(SpecService::Search, &call.request)?;
            let wire = if native.is_some_and(|native| native.http_get()) {
                let pairs = query_pairs(&body)?;
                let pairs: Vec<(&str, &str)> = pairs
                    .iter()
                    .map(|(name, value)| (name.as_str(), value.as_str()))
                    .collect();
                self.resource_bytes_query(
                    &env,
                    SpecService::Search,
                    Method::GET,
                    ResourcePath::Under(&[]),
                    &pairs,
                    ServiceBody::Empty,
                )
                .await?
            } else {
                self.resource_bytes(
                    &env,
                    SpecService::Search,
                    Method::POST,
                    ResourcePath::Under(&[]),
                    body,
                )
                .await?
            };
            let canonical = match native {
                Some(native) => native.response(wire)?,
                None => wire,
            };
            let response: search::Response = parse_json(&canonical)?;
            let billed = native.map_or(queries, |native| native.billed_queries(queries, &response));
            Ok((response, wire::searches(billed)))
        })
    }
}
