//! NVIDIA Riva speech recognition (`nvidia_riva`), served as the transcription endpoint over
//! gRPC (reference `litellm/llms/nvidia_riva/audio_transcription`, read 2026-12-04). The uploaded
//! audio is decoded and resampled to 16 kHz mono PCM16 in process (`audio`), then streamed to
//! `RivaSpeechRecognition.StreamingRecognize` in 50 ms slices (final results only), or sent whole
//! to `Recognize` when the request sets `riva_offline`. The final transcripts are joined as the
//! reference joins them. The deployment's URL names the endpoint (`https` is TLS with the platform
//! roots, `http` is plaintext), its parameter `nvcf_function_id` adds the NVCF `function-id`
//! metadata, and the credential, when there is one, travels as `authorization` metadata.
//! The connection is made by `PolicyConnector`, so the outbound URL policy applies to every
//! address (an organization's deployment never reaches a private one). Riva reports no usage:
//! the billed seconds are the length of the audio sent.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BoundUnit, Unboundable, UpperBound, price_upper_bound, unit_upper_bound,
};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::money::Quantity;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_infra_http::{NameResolver, UrlPolicy};
use litellm_infra_providers_core::deadline::{attempt_deadline, complete_by};
use litellm_infra_providers_core::error::classify;
use litellm_ports::clock::Clock;
use litellm_ports::media::{MediaBody, bound_inputs};
use litellm_ports::provider::{
    AudioProvider, Call, CallResult, Capabilities, CostBoundProvider, DeploymentView, FamilyPorts,
    FrozenBody, FrozenRequest, Outcome, ParamMatrix, PriceLookup, Protocol, ProtocolSet, Provider,
    ProviderId, ProviderPorts, ResolvedCredentials, UnaryResult, Upload, UploadPart, UpstreamError,
    upstream_model_of,
};
use litellm_protocol::audio;
use litellm_util::secret::SecretValue;
use rust_decimal::prelude::ToPrimitive;
use serde_json::{Map, Value, json};
use tonic::metadata::{Ascii, MetadataValue};
use tonic::transport::{ClientTlsConfig, Endpoint};
use tonic::{Code, Request, Status};
use url::Url;

use crate::audio::{AudioError, FormatHint, Pcm, to_riva_pcm};
use crate::connector::PolicyConnector;
use crate::proto::nvidia::riva::AudioEncoding;
use crate::proto::nvidia::riva::asr::riva_speech_recognition_client::RivaSpeechRecognitionClient;
use crate::proto::nvidia::riva::asr::streaming_recognize_request::StreamingRequest;
use crate::proto::nvidia::riva::asr::{
    EndpointingConfig, RecognitionConfig, RecognizeRequest, SpeechRecognitionAlternative,
    StreamingRecognitionConfig, StreamingRecognizeRequest,
};

pub const PROVIDER_ID: &str = "nvidia_riva";
/// The deployment parameter that names the NVCF function (`function-id` metadata).
pub const PARAM_NVCF_FUNCTION_ID: &str = "nvcf_function_id";
const FUNCTION_ID: &str = "function-id";
const AUTHORIZATION: &str = "authorization";
const FILE_FIELD: &str = "file";
/// 1600 samples of 16-bit audio: the 50 ms slice NVIDIA recommends for streaming.
const CHUNK_BYTES: usize = 3200;
/// The largest upload read (the audio is decoded in memory).
const MAX_AUDIO_BYTES: usize = 64 * 1024 * 1024;
/// The largest answer message decoded.
const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
const MAX_ALTERNATIVES: u64 = 10;
const DEFAULT_LANGUAGE: &str = "en-US";
const GRPC_MESSAGE_TOO_LARGE: &str = "message larger than max";
const SUPPORTED: [&str; 12] = [
    "model",
    "language",
    "response_format",
    "timestamp_granularities",
    "chunking_strategy",
    "riva_offline",
    "riva_model_name",
    "enable_automatic_punctuation",
    "max_alternatives",
    "verbatim_transcripts",
    "profanity_filter",
    "endpointing_config",
];
const BARE_LANGUAGES: [(&str, &str); 12] = [
    ("en", "en-US"),
    ("es", "es-ES"),
    ("de", "de-DE"),
    ("fr", "fr-FR"),
    ("it", "it-IT"),
    ("pt", "pt-BR"),
    ("ja", "ja-JP"),
    ("ko", "ko-KR"),
    ("zh", "zh-CN"),
    ("ru", "ru-RU"),
    ("hi", "hi-IN"),
    ("ar", "ar-SA"),
];

/// What every adapter of one gateway shares.
#[derive(Clone)]
pub struct RivaDeps {
    pub resolver: Arc<dyn NameResolver>,
    /// The policy of gateway-wide deployments; an organization's deployment is public-only.
    pub global_policy: UrlPolicy,
    /// A gRPC channel connects directly: with this set a gateway-wide deployment is refused
    /// instead of bypassing the proxy the operator put in the way.
    pub proxy_required: bool,
    pub prices: Arc<dyn PriceLookup>,
    pub clock: Arc<dyn Clock>,
}

#[derive(Clone)]
pub struct RivaAdapter {
    deps: RivaDeps,
}

impl RivaAdapter {
    pub fn new(deps: RivaDeps) -> RivaAdapter {
        RivaAdapter { deps }
    }

    pub fn ports(self) -> ProviderPorts {
        let adapter = Arc::new(self);
        ProviderPorts {
            chat: None,
            messages: None,
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: FamilyPorts {
                audio: Some(Arc::clone(&adapter) as Arc<dyn AudioProvider>),
                ..FamilyPorts::default()
            },
            bound: adapter,
        }
    }
}

fn refused(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn unboundable(unit: &'static str, reason: &'static str) -> Unboundable {
    Unboundable { unit, reason }
}

/// The HTTP status of a gRPC code (reference `common_utils._GRPC_STATUS_CODE_TO_HTTP`) and the
/// code's name.
fn http_of(code: Code) -> (u16, &'static str) {
    match code {
        Code::Ok => (200, "OK"),
        Code::Cancelled => (499, "CANCELLED"),
        Code::Unknown => (500, "UNKNOWN"),
        Code::InvalidArgument => (400, "INVALID_ARGUMENT"),
        Code::DeadlineExceeded => (504, "DEADLINE_EXCEEDED"),
        Code::NotFound => (404, "NOT_FOUND"),
        Code::AlreadyExists => (409, "ALREADY_EXISTS"),
        Code::PermissionDenied => (403, "PERMISSION_DENIED"),
        Code::ResourceExhausted => (429, "RESOURCE_EXHAUSTED"),
        Code::FailedPrecondition => (400, "FAILED_PRECONDITION"),
        Code::Aborted => (409, "ABORTED"),
        Code::OutOfRange => (400, "OUT_OF_RANGE"),
        Code::Unimplemented => (501, "UNIMPLEMENTED"),
        Code::Internal => (500, "INTERNAL"),
        Code::Unavailable => (503, "UNAVAILABLE"),
        Code::DataLoss => (500, "DATA_LOSS"),
        Code::Unauthenticated => (401, "UNAUTHENTICATED"),
    }
}

/// An error the server answered after the request went out. A message the server found too large
/// is the client's 413, as in the reference.
fn status_error(status: &Status) -> UpstreamError {
    let (mut http, name) = http_of(status.code());
    if status.code() == Code::ResourceExhausted && status.message().contains(GRPC_MESSAGE_TOO_LARGE)
    {
        http = 413;
    }
    tracing::debug!(grpc = name, http, "riva_upstream_error");
    UpstreamError {
        class: classify(http, status.message().as_bytes(), &[]),
        status: Some(http),
        provider_code: Some(name.to_owned()),
        retry_after: None,
        sent: true,
    }
}

fn connection_refused(error: &tonic::transport::Error) -> UpstreamError {
    tracing::warn!(error = %error, event = "riva_connect_failed");
    refused(UpstreamErrorClass::Connection)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Json,
    Text,
    VerboseJson,
}

/// A validated request: everything the reference's config maps to Riva's `RecognitionConfig`.
struct Plan {
    language_code: String,
    format: Format,
    granularities: Vec<String>,
    offline: bool,
    model: String,
    punctuation: bool,
    max_alternatives: i32,
    verbatim: bool,
    profanity_filter: bool,
    endpointing: Option<EndpointingConfig>,
}

fn normalized_language(language: &str) -> String {
    if language.is_empty() {
        return DEFAULT_LANGUAGE.to_owned();
    }
    if language.contains('-') {
        return language.to_owned();
    }
    let lowered = language.to_ascii_lowercase();
    BARE_LANGUAGES
        .iter()
        .find(|(bare, _)| *bare == lowered)
        .map_or_else(|| language.to_owned(), |(_, full)| (*full).to_owned())
}

fn flag(value: &Value) -> Result<bool, UpstreamError> {
    match value {
        Value::Bool(flag) => Ok(*flag),
        Value::String(text) if text.eq_ignore_ascii_case("true") => Ok(true),
        Value::String(text) if text.eq_ignore_ascii_case("false") => Ok(false),
        _ => Err(bad_request()),
    }
}

fn integer(value: &Value) -> Result<i64, UpstreamError> {
    match value {
        Value::Number(number) => number.as_i64().ok_or_else(bad_request),
        Value::String(text) => text.trim().parse().map_err(|_| bad_request()),
        _ => Err(bad_request()),
    }
}

fn float(value: &Value) -> Result<f32, UpstreamError> {
    let number = match value {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => text.trim().parse().ok(),
        _ => None,
    }
    .filter(|number| number.is_finite())
    .ok_or_else(bad_request)?;
    Ok(number as f32)
}

fn int32(value: &Value) -> Result<i32, UpstreamError> {
    i32::try_from(integer(value)?).map_err(|_| bad_request())
}

/// The `EndpointingConfig` an explicit `endpointing_config` object names; a field Riva does not
/// have is refused (the reference drops the whole config when the construction fails).
fn explicit_endpointing(value: &Value) -> Result<EndpointingConfig, UpstreamError> {
    let Value::Object(fields) = value else {
        return Err(bad_request());
    };
    let mut config = EndpointingConfig::default();
    for (name, field) in fields {
        match name.as_str() {
            "start_history" => config.start_history = Some(int32(field)?),
            "start_threshold" => config.start_threshold = Some(float(field)?),
            "stop_history" => config.stop_history = Some(int32(field)?),
            "stop_threshold" => config.stop_threshold = Some(float(field)?),
            "stop_history_eou" => config.stop_history_eou = Some(int32(field)?),
            "stop_threshold_eou" => config.stop_threshold_eou = Some(float(field)?),
            _ => return Err(bad_request()),
        }
    }
    Ok(config)
}

/// A `server_vad` chunking strategy as the reference maps it; `auto`, an absent strategy and any
/// other strategy leave Riva's own endpointing.
fn vad_endpointing(chunking: &Value) -> Result<Option<EndpointingConfig>, UpstreamError> {
    let Value::Object(fields) = chunking else {
        return Ok(None);
    };
    if fields.get("type").and_then(Value::as_str) != Some("server_vad") {
        return Ok(None);
    }
    let mut config = EndpointingConfig::default();
    if let Some(threshold) = fields.get("threshold") {
        let threshold = float(threshold)?;
        config.start_threshold = Some(threshold);
        config.stop_threshold = Some(threshold);
    }
    if let Some(silence) = fields.get("silence_duration_ms") {
        config.stop_history = Some(int32(silence)?);
    }
    if let Some(padding) = fields.get("prefix_padding_ms") {
        config.stop_history_eou = Some(int32(padding)?);
    }
    Ok((config != EndpointingConfig::default()).then_some(config))
}

fn response_format(requested: Option<&str>) -> Result<Format, UpstreamError> {
    match requested {
        None | Some("json") => Ok(Format::Json),
        Some("text") => Ok(Format::Text),
        Some("verbose_json") => Ok(Format::VerboseJson),
        Some(_) => Err(bad_request()),
    }
}

impl Plan {
    fn of(fields: &audio::TranscriptionRequest) -> Result<Plan, UpstreamError> {
        if fields.prompt.is_some()
            || fields.temperature.is_some()
            || fields.stream == Some(true)
            || fields.include.is_some()
            || fields.known_speaker_names.is_some()
            || fields.known_speaker_references.is_some()
        {
            return Err(bad_request());
        }
        let granularities = fields.timestamp_granularities.clone().unwrap_or_default();
        let mut plan = Plan {
            language_code: fields
                .language
                .as_deref()
                .map_or_else(|| DEFAULT_LANGUAGE.to_owned(), normalized_language),
            format: response_format(fields.response_format.as_deref())?,
            granularities,
            offline: false,
            model: String::new(),
            punctuation: true,
            max_alternatives: 1,
            verbatim: false,
            profanity_filter: false,
            endpointing: match &fields.chunking_strategy {
                Some(chunking) => vad_endpointing(chunking)?,
                None => None,
            },
        };
        for (name, value) in &fields.extra {
            plan.set_extra(name, value)?;
        }
        Ok(plan)
    }

    fn set_extra(&mut self, name: &str, value: &Value) -> Result<(), UpstreamError> {
        match name {
            "riva_offline" => self.offline = flag(value)?,
            "riva_model_name" => {
                self.model = value.as_str().ok_or_else(bad_request)?.to_owned();
            }
            "enable_automatic_punctuation" => self.punctuation = flag(value)?,
            "verbatim_transcripts" => self.verbatim = flag(value)?,
            "profanity_filter" => self.profanity_filter = flag(value)?,
            "max_alternatives" => {
                let count = u64::try_from(integer(value)?).map_err(|_| bad_request())?;
                if !(1..=MAX_ALTERNATIVES).contains(&count) {
                    return Err(bad_request());
                }
                self.max_alternatives = i32::try_from(count).map_err(|_| bad_request())?;
            }
            "endpointing_config" => self.endpointing = Some(explicit_endpointing(value)?),
            _ => return Err(bad_request()),
        }
        Ok(())
    }

    fn word_offsets(&self) -> bool {
        self.granularities
            .iter()
            .any(|granularity| granularity == "word")
    }

    /// The wire format is the one the audio was converted to, whatever the request said.
    fn recognition_config(&self) -> RecognitionConfig {
        RecognitionConfig {
            encoding: AudioEncoding::LinearPcm as i32,
            sample_rate_hertz: i32::try_from(crate::audio::TARGET_RATE).unwrap_or(16_000),
            language_code: self.language_code.clone(),
            max_alternatives: self.max_alternatives,
            profanity_filter: self.profanity_filter,
            audio_channel_count: 1,
            enable_word_time_offsets: self.word_offsets(),
            enable_automatic_punctuation: self.punctuation,
            model: self.model.clone(),
            verbatim_transcripts: self.verbatim,
            endpointing_config: self.endpointing.as_ref().cloned(),
            ..RecognitionConfig::default()
        }
    }
}

/// One final result: the top alternative's transcript and word timings (milliseconds).
struct Final {
    transcript: String,
    words: Vec<(String, i32, i32)>,
}

fn final_of(alternatives: &[SpeechRecognitionAlternative]) -> Option<Final> {
    let top = alternatives.first()?;
    Some(Final {
        transcript: top.transcript.clone(),
        words: top
            .words
            .iter()
            .map(|word| (word.word.clone(), word.start_time, word.end_time))
            .collect(),
    })
}

/// The canonical transcription of the final results (reference `build_transcription_response`):
/// the transcripts joined as they are and trimmed, `task`, and for `verbose_json` the word
/// timings when `word` granularity was asked and the audio's length.
fn transcription(
    results: &[Final],
    plan: &Plan,
    seconds: f64,
) -> Result<audio::TranscriptionResponse, UpstreamError> {
    let text: String = results
        .iter()
        .map(|part| part.transcript.as_str())
        .collect();
    let mut body = Map::new();
    body.insert("text".to_owned(), json!(text.trim()));
    body.insert("task".to_owned(), json!("transcribe"));
    if plan.format == Format::VerboseJson {
        if plan.word_offsets() {
            let words: Vec<Value> = results
                .iter()
                .flat_map(|part| &part.words)
                .map(|(word, start, end)| {
                    json!({
                        "word": word,
                        "start": f64::from(*start) / 1000.0,
                        "end": f64::from(*end) / 1000.0,
                    })
                })
                .collect();
            if !words.is_empty() {
                body.insert("words".to_owned(), Value::Array(words));
            }
        }
        body.insert("duration".to_owned(), json!(seconds));
    }
    // `words` is a `RawValue`, which only parses from JSON text.
    let text = Value::Object(body).to_string();
    serde_json::from_str(&text).map_err(|_| UpstreamError {
        sent: true,
        ..refused(UpstreamErrorClass::Server)
    })
}

fn usage_of(seconds: rust_decimal::Decimal) -> Result<Usage, UpstreamError> {
    let quantity = Quantity::new(seconds).map_err(|_| UpstreamError {
        sent: true,
        ..refused(UpstreamErrorClass::Server)
    })?;
    let mut usage = Usage {
        requests: 1,
        usage_source: UsageSource::Estimated,
        ..Usage::default()
    };
    usage.service.insert(ServiceUnit::AudioInSeconds, quantity);
    usage.service.insert(ServiceUnit::AudioOutSeconds, quantity);
    Ok(usage)
}

/// The metadata of every RPC: the NVCF function and the credential.
struct CallMetadata {
    entries: Vec<(&'static str, MetadataValue<Ascii>)>,
}

impl CallMetadata {
    fn of(
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
    ) -> Result<CallMetadata, UpstreamError> {
        let mut entries = Vec::new();
        if let Some(function) = d.provider_params.get(PARAM_NVCF_FUNCTION_ID) {
            let value = MetadataValue::try_from(function.as_str())
                .map_err(|_| refused(UpstreamErrorClass::Auth))?;
            entries.push((FUNCTION_ID, value));
        }
        match credentials {
            ResolvedCredentials::None => {}
            ResolvedCredentials::Header { name, value } if *name == http::header::AUTHORIZATION => {
                entries.push((AUTHORIZATION, secret_metadata(value)?));
            }
            _ => return Err(refused(UpstreamErrorClass::Auth)),
        }
        Ok(CallMetadata { entries })
    }

    fn carries_credential(&self) -> bool {
        self.entries.iter().any(|(name, _)| *name == AUTHORIZATION)
    }

    fn request<T>(&self, message: T, timeout: std::time::Duration) -> Request<T> {
        let mut request = Request::new(message);
        for (name, value) in &self.entries {
            request.metadata_mut().insert(*name, value.clone());
        }
        request.set_timeout(timeout);
        request
    }
}

fn secret_metadata(secret: &SecretValue) -> Result<MetadataValue<Ascii>, UpstreamError> {
    let mut value =
        MetadataValue::try_from(secret.expose()).map_err(|_| refused(UpstreamErrorClass::Auth))?;
    value.set_sensitive(true);
    Ok(value)
}

/// Plaintext gRPC is only for an operator-run Riva: a global deployment that carries no credential.
/// A credential, or an organization's deployment, needs `https`; otherwise the call is refused
/// before any connection as a configuration error. This is the one place the rule is checked.
fn require_tls(d: &DeploymentView<'_>, metadata: &CallMetadata) -> Result<(), UpstreamError> {
    let plaintext = d.base_url.scheme() == "http";
    if plaintext && (d.row.owner_org.is_some() || metadata.carries_credential()) {
        tracing::warn!(deployment = %d.row.id, event = "riva_plaintext_refused");
        return Err(bad_request());
    }
    Ok(())
}

/// The origin of the deployment's gRPC endpoint: scheme, host and port of its URL.
fn endpoint_uri(base: &Url) -> Result<String, UpstreamError> {
    let host = base.host_str().ok_or_else(bad_request)?;
    let port = base.port_or_known_default().ok_or_else(bad_request)?;
    if !matches!(base.scheme(), "http" | "https")
        || !matches!(base.path(), "" | "/")
        || base.query().is_some()
    {
        return Err(bad_request());
    }
    Ok(format!("{}://{host}:{port}", base.scheme()))
}

async fn read_audio(part: UploadPart) -> Result<(Vec<u8>, FormatHint), std::io::Error> {
    let hint = FormatHint {
        extension: part
            .filename
            .as_deref()
            .and_then(|name| std::path::Path::new(name).extension())
            .and_then(|extension| extension.to_str())
            .map(str::to_owned),
        mime: part.content_type.clone(),
    };
    let mut body = part.body;
    let mut bytes = Vec::new();
    while let Some(chunk) = body.next().await {
        let chunk: Bytes = chunk?;
        if bytes.len().saturating_add(chunk.len()) > MAX_AUDIO_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "audio is larger than the call may hold",
            ));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok((bytes, hint))
}

impl RivaAdapter {
    fn connector(
        &self,
        d: &DeploymentView<'_>,
        timeout: std::time::Duration,
    ) -> Result<PolicyConnector, UpstreamError> {
        let policy = if d.row.owner_org.is_some() {
            UrlPolicy::public_only()
        } else if self.deps.proxy_required {
            tracing::warn!(event = "riva_proxy_required");
            return Err(refused(UpstreamErrorClass::Connection));
        } else {
            self.deps.global_policy.clone()
        };
        Ok(PolicyConnector::new(
            Arc::clone(&self.deps.resolver),
            policy,
            timeout,
        ))
    }

    async fn channel(
        &self,
        d: &DeploymentView<'_>,
        timeout: std::time::Duration,
    ) -> Result<tonic::transport::Channel, UpstreamError> {
        let uri = endpoint_uri(d.base_url)?;
        let connector = self.connector(d, timeout)?;
        let mut endpoint = Endpoint::from_shared(uri).map_err(|e| connection_refused(&e))?;
        if d.base_url.scheme() == "https" {
            endpoint = endpoint
                .tls_config(ClientTlsConfig::new().with_native_roots())
                .map_err(|e| connection_refused(&e))?;
        }
        endpoint
            .connect_timeout(timeout)
            .connect_with_connector(connector)
            .await
            .map_err(|e| connection_refused(&e))
    }

    /// The stream of the audio: the configuration first, then 50 ms slices.
    async fn streaming(
        client: &mut RivaSpeechRecognitionClient<tonic::transport::Channel>,
        metadata: &CallMetadata,
        plan: &Plan,
        pcm: &[u8],
        timeout: std::time::Duration,
    ) -> Result<Vec<Final>, UpstreamError> {
        let configuration = StreamingRecognizeRequest {
            streaming_request: Some(StreamingRequest::StreamingConfig(
                StreamingRecognitionConfig {
                    config: Some(plan.recognition_config()),
                    interim_results: false,
                },
            )),
            ..StreamingRecognizeRequest::default()
        };
        let slices = pcm
            .chunks(CHUNK_BYTES)
            .map(|slice| StreamingRecognizeRequest {
                streaming_request: Some(StreamingRequest::AudioContent(slice.to_vec())),
                ..StreamingRecognizeRequest::default()
            });
        let messages: Vec<StreamingRecognizeRequest> =
            std::iter::once(configuration).chain(slices).collect();
        let request = metadata.request(futures_util::stream::iter(messages), timeout);
        let mut answers = client
            .streaming_recognize(request)
            .await
            .map_err(|status| status_error(&status))?
            .into_inner();
        let mut collected = Vec::new();
        while let Some(answer) = answers
            .message()
            .await
            .map_err(|status| status_error(&status))?
        {
            collected.extend(
                answer
                    .results
                    .iter()
                    .filter(|result| result.is_final)
                    .filter_map(|result| final_of(&result.alternatives)),
            );
        }
        Ok(collected)
    }

    /// The whole audio in one `Recognize` call; every result counts, final or not.
    async fn offline(
        client: &mut RivaSpeechRecognitionClient<tonic::transport::Channel>,
        metadata: &CallMetadata,
        plan: &Plan,
        pcm: Vec<u8>,
        timeout: std::time::Duration,
    ) -> Result<Vec<Final>, UpstreamError> {
        let message = RecognizeRequest {
            config: Some(plan.recognition_config()),
            audio: pcm,
            ..RecognizeRequest::default()
        };
        let answer = client
            .recognize(metadata.request(message, timeout))
            .await
            .map_err(|status| status_error(&status))?
            .into_inner();
        Ok(answer
            .results
            .iter()
            .filter_map(|result| final_of(&result.alternatives))
            .collect())
    }

    async fn pcm_of(
        call: &mut Call<'_, Upload<audio::TranscriptionRequest>>,
    ) -> Result<Pcm, UpstreamError> {
        let mut files = std::mem::take(&mut call.request.files);
        let part = match (files.pop(), files.is_empty()) {
            (Some(part), true) if part.field == FILE_FIELD => part,
            _ => return Err(bad_request()),
        };
        let read = call
            .cancel
            .run_until_cancelled(read_audio(part))
            .await
            .ok_or_else(|| refused(UpstreamErrorClass::Connection))?;
        let (bytes, hint) = read.map_err(|_| bad_request())?;
        let converted = tokio::task::spawn_blocking(move || to_riva_pcm(bytes, &hint))
            .await
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        converted.map_err(|error| match error {
            AudioError::Resample => refused(UpstreamErrorClass::Server),
            AudioError::Undecodable | AudioError::Empty | AudioError::TooLong => bad_request(),
        })
    }

    async fn transcription_call(
        &self,
        mut call: Call<'_, Upload<audio::TranscriptionRequest>>,
    ) -> Result<(audio::TranscriptionResponse, Usage), UpstreamError> {
        let plan = Plan::of(&call.request.fields)?;
        let metadata = CallMetadata::of(call.deployment, call.credentials)?;
        require_tls(call.deployment, &metadata)?;
        let Pcm { bytes, seconds } = Self::pcm_of(&mut call).await?;
        let deadline = attempt_deadline(
            Instant::now(),
            call.timeouts.total_non_stream,
            call.request_budget,
        );
        let remaining = deadline.saturating_duration_since(Instant::now());
        let channel = self.channel(call.deployment, call.timeouts.connect).await?;
        let mut client =
            RivaSpeechRecognitionClient::new(channel).max_decoding_message_size(MAX_RESPONSE_BYTES);
        let rpc = async {
            if plan.offline {
                Self::offline(&mut client, &metadata, &plan, bytes, remaining).await
            } else {
                Self::streaming(&mut client, &metadata, &plan, &bytes, remaining).await
            }
        };
        let results = complete_by(rpc, deadline).await?;
        Ok((
            transcription(&results, &plan, seconds.to_f64().unwrap_or_default())?,
            usage_of(seconds)?,
        ))
    }
}

impl Provider for RivaAdapter {
    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(ResolvedCredentials::Header {
            name: http::header::AUTHORIZATION,
            value: SecretValue::new(format!("Bearer {}", key.expose())),
        })
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        Capabilities {
            native: ProtocolSet::EMPTY.with(Protocol::Transcription),
            params: ParamMatrix {
                supported: SUPPORTED.iter().map(|name| (*name).to_owned()).collect(),
            },
            usage_source: BTreeMap::from([(Protocol::Transcription, UsageSource::Estimated)]),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

impl AudioProvider for RivaAdapter {
    fn transcribe<'a>(
        &'a self,
        call: Call<'a, Upload<audio::TranscriptionRequest>>,
    ) -> CallResult<'a, audio::TranscriptionResponse, audio::TranscriptEvent> {
        Box::pin(async move {
            let (response, usage) = self.transcription_call(call).await?;
            Ok(Outcome::Complete(response, usage))
        })
    }

    fn translate<'a>(
        &'a self,
        _: Call<'a, Upload<audio::TranslationRequest>>,
    ) -> UnaryResult<'a, audio::TranscriptionResponse> {
        Box::pin(std::future::ready(Err(bad_request())))
    }

    fn speech<'a>(&'a self, _: Call<'a, audio::SpeechRequest>) -> CallResult<'a, Bytes, Bytes> {
        Box::pin(std::future::ready(Err(bad_request())))
    }
}

impl CostBoundProvider for RivaAdapter {
    /// The audio's length bounds both seconds units the catalog may price (the reference sums
    /// the input and the output second price); a model with no catalog price is refused.
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        let FrozenBody::Media(body @ MediaBody::Transcription(_)) = &req.body else {
            return Err(unboundable("transcription", "protocol_not_served"));
        };
        let model = upstream_model_of(d.row, d.captured_model);
        let entry = self
            .deps
            .prices
            .model_for(price, d.row, &self.id(), &model, req.priced_at)
            .ok_or(unboundable("cost", "price_missing"))?;
        let inputs = bound_inputs(body);
        let mut usage = Usage {
            requests: 1,
            ..Usage::estimated()
        };
        usage.service.insert(
            ServiceUnit::AudioInSeconds,
            unit_upper_bound(BoundUnit::AudioInSeconds, &inputs)?,
        );
        usage.service.insert(
            ServiceUnit::AudioOutSeconds,
            unit_upper_bound(BoundUnit::AudioOutSeconds, &inputs)?,
        );
        let ctx = PricingContext {
            at: self.deps.clock.now(),
            explicit_cache: false,
            price_version: *price,
        };
        price_upper_bound(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &usage,
            &ctx,
        )
    }
}
