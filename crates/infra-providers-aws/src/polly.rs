//! Amazon Polly text to speech (`POST https://polly.{region}.amazonaws.com/v1/speech`), served as
//! the speech endpoint of `aws_polly`. Requests are signed with SigV4 service `polly` under the
//! deployment's own AWS identity: a client key, no credentials or a credential of another kind is
//! refused, and an organization's endpoint must be an official `polly[-fips]` host in its region.
//! The model names the engine (`standard`, `neural`, `long-form`, `generative`). The answer is
//! the audio itself; the billed characters come from `x-amzn-RequestCharacters`.

use std::collections::BTreeMap;
use std::sync::Arc;

use bytes::Bytes;
use http::Method;
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BilledUnits, BoundUnit, PRICE_MISSING, Unboundable, UpperBound, price_upper_bound,
    require_prices, unit_upper_bound,
};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::money::Quantity;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_infra_providers_core::adapter::BuildError;
use litellm_ports::media::{MediaBody, bound_inputs};
use litellm_ports::provider::{
    AudioProvider, Call, CallResult, Capabilities, CostBoundProvider, DeploymentView, FamilyPorts,
    FrozenBody, FrozenRequest, Outcome, ParamMatrix, Protocol, ProtocolSet, Provider, ProviderId,
    ProviderPorts, UnaryResult, Upload, UpstreamError, upstream_model_of,
};
use litellm_protocol::audio;
use serde_json::{Map, Value, json};

use crate::bound::fail;
use crate::s3::require_sigv4;
use crate::transport::{Attempt, Host, Wire};
use crate::{
    BedrockAdapter, BedrockDeps, MAX_RESPONSE_BYTES, PROVEN_ZERO, check_params, malformed, refused,
};

pub const PROVIDER_ID: &str = "aws_polly";
const SERVICE: &str = "polly";
const PATH: &str = "v1/speech";
const JSON: &str = "application/json";
const ANY: &str = "*/*";
const AUDIO: &str = "audio/";
const CHARACTERS_HEADER: &str = "x-amzn-requestcharacters";
const ENGINES: [&str; 4] = ["standard", "neural", "long-form", "generative"];
const VOICES: [(&str, &str); 6] = [
    ("alloy", "Joanna"),
    ("echo", "Matthew"),
    ("fable", "Amy"),
    ("onyx", "Brian"),
    ("nova", "Ivy"),
    ("shimmer", "Kendra"),
];
const SUPPORTED: [&str; 7] = [
    "model",
    "input",
    "voice",
    "response_format",
    "language_code",
    "lexicon_names",
    "sample_rate",
];
const MAX_LEXICONS: usize = 5;
const MAX_LEXICON_NAME_BYTES: usize = 20;
const MAX_LANGUAGE_BYTES: usize = 16;
const MAX_SAMPLE_RATE_DIGITS: usize = 6;

/// The speech adapter of Amazon Polly.
#[derive(Clone)]
pub struct PollyAdapter {
    aws: BedrockAdapter,
}

impl PollyAdapter {
    pub fn new(deps: BedrockDeps) -> Result<PollyAdapter, BuildError> {
        Ok(PollyAdapter {
            aws: BedrockAdapter::new(deps)?,
        })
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

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn voice_of(voice: &Value) -> Result<String, UpstreamError> {
    let name = match voice {
        Value::String(name) => name.as_str(),
        Value::Object(fields) if fields.len() == 1 => fields
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(bad_request)?,
        _ => return Err(bad_request()),
    };
    let mapped = VOICES
        .iter()
        .find(|(openai, _)| *openai == name)
        .map_or(name, |(_, polly)| polly);
    (!mapped.is_empty() && mapped.bytes().all(|byte| byte.is_ascii_alphabetic()))
        .then(|| mapped.to_owned())
        .ok_or_else(bad_request)
}

fn output_format(requested: Option<&str>) -> Result<&'static str, UpstreamError> {
    match requested {
        None | Some("mp3") => Ok("mp3"),
        Some("opus") => Ok("ogg_vorbis"),
        Some("pcm") => Ok("pcm"),
        Some(_) => Err(bad_request()),
    }
}

fn is_ssml(input: &str) -> bool {
    input.contains("<speak>") || input.contains("<speak ")
}

fn plain(value: &str, limit: usize, extra: &[u8]) -> bool {
    !value.is_empty()
        && value.len() <= limit
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || extra.contains(&byte))
}

fn sample_rate(value: &Value) -> Result<String, UpstreamError> {
    let text = match value {
        Value::String(text) => text.clone(),
        Value::Number(number) => number.to_string(),
        _ => return Err(bad_request()),
    };
    (!text.is_empty()
        && text.len() <= MAX_SAMPLE_RATE_DIGITS
        && text.bytes().all(|byte| byte.is_ascii_digit()))
    .then_some(text)
    .ok_or_else(bad_request)
}

fn lexicons(value: &Value) -> Result<Vec<String>, UpstreamError> {
    let Value::Array(names) = value else {
        return Err(bad_request());
    };
    if names.len() > MAX_LEXICONS {
        return Err(bad_request());
    }
    names
        .iter()
        .map(|name| {
            name.as_str()
                .filter(|name| plain(name, MAX_LEXICON_NAME_BYTES, b""))
                .map(str::to_owned)
                .ok_or_else(bad_request)
        })
        .collect()
}

fn present(request: &audio::SpeechRequest) -> Vec<String> {
    let named = [
        ("instructions", request.instructions.is_some()),
        ("speed", request.speed.is_some()),
    ];
    named
        .iter()
        .filter(|(_, set)| *set)
        .map(|(name, _)| (*name).to_owned())
        .chain(request.extra.keys().cloned())
        .collect()
}

fn wire_body(request: &audio::SpeechRequest, engine: &str) -> Result<Vec<u8>, UpstreamError> {
    if !matches!(request.stream_format.as_deref(), None | Some("audio")) {
        return Err(bad_request());
    }
    let mut body = Map::new();
    body.insert("Engine".to_owned(), json!(engine));
    body.insert(
        "OutputFormat".to_owned(),
        json!(output_format(request.response_format.as_deref())?),
    );
    body.insert("Text".to_owned(), json!(request.input));
    body.insert("VoiceId".to_owned(), json!(voice_of(&request.voice)?));
    body.insert(
        "TextType".to_owned(),
        json!(if is_ssml(&request.input) {
            "ssml"
        } else {
            "text"
        }),
    );
    if let Some(code) = request.extra.get("language_code") {
        let code = code
            .as_str()
            .filter(|code| plain(code, MAX_LANGUAGE_BYTES, b"-"))
            .ok_or_else(bad_request)?;
        body.insert("LanguageCode".to_owned(), json!(code));
    }
    if let Some(names) = request.extra.get("lexicon_names") {
        body.insert("LexiconNames".to_owned(), json!(lexicons(names)?));
    }
    if let Some(rate) = request.extra.get("sample_rate") {
        body.insert("SampleRate".to_owned(), json!(sample_rate(rate)?));
    }
    serde_json::to_vec(&Value::Object(body)).map_err(|_| refused(UpstreamErrorClass::Server))
}

fn characters(input: &str) -> u64 {
    u64::try_from(input.chars().count()).unwrap_or(u64::MAX)
}

fn usage(billed: u64) -> Usage {
    let mut usage = Usage {
        requests: 1,
        ..Usage::default()
    };
    usage
        .service
        .insert(ServiceUnit::TtsCharacters, Quantity::from_u64(billed));
    usage
}

fn billed_characters(headers: &http::HeaderMap, input: &str) -> Result<Usage, UpstreamError> {
    let sent = characters(input);
    let Some(reported) = headers.get(CHARACTERS_HEADER) else {
        return Ok(Usage {
            usage_source: UsageSource::Estimated,
            ..usage(sent)
        });
    };
    let billed: u64 = reported
        .to_str()
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|billed| *billed <= sent)
        .ok_or_else(malformed)?;
    Ok(usage(billed))
}

fn is_audio(headers: &http::HeaderMap) -> bool {
    headers
        .get(http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.starts_with(AUDIO))
}

impl PollyAdapter {
    async fn speech_call(
        &self,
        call: Call<'_, audio::SpeechRequest>,
    ) -> Result<(Bytes, Usage), UpstreamError> {
        let attempt = Attempt::of(&call).on(Host::Polly);
        let d: &DeploymentView<'_> = call.deployment;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        let request = call.request;
        require_sigv4(attempt.credentials)?;
        if !ENGINES.contains(&model.as_str()) {
            return Err(bad_request());
        }
        check_params(&SUPPORTED, &present(&request), d)?;
        let body = wire_body(&request, &model)?;
        let url = format!("{}/{PATH}", d.base_url.as_str().trim_end_matches('/'));
        let wire = Wire {
            method: Method::POST,
            content_type: Some(JSON),
            accept: ANY,
            target: None,
            extra_headers: Vec::new(),
        };
        let out = self
            .aws
            .outbound_wire(&attempt, &url, SERVICE, "", Bytes::from(body), wire)
            .await?;
        let (headers, audio) = self
            .aws
            .exchange_with_headers(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        if audio.is_empty() || !is_audio(&headers) {
            return Err(malformed());
        }
        Ok((audio, billed_characters(&headers, &request.input)?))
    }
}

impl Provider for PollyAdapter {
    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        Capabilities {
            native: ProtocolSet::EMPTY.with(Protocol::Speech),
            params: ParamMatrix {
                supported: SUPPORTED.iter().map(|name| (*name).to_owned()).collect(),
            },
            usage_source: BTreeMap::from([(Protocol::Speech, UsageSource::Upstream)]),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }

    fn proven_zero_statuses(&self, _: &DeploymentView<'_>) -> std::collections::BTreeSet<u16> {
        PROVEN_ZERO.into_iter().collect()
    }
}

impl AudioProvider for PollyAdapter {
    fn transcribe<'a>(
        &'a self,
        _: Call<'a, Upload<audio::TranscriptionRequest>>,
    ) -> CallResult<'a, audio::TranscriptionResponse, audio::TranscriptEvent> {
        Box::pin(std::future::ready(Err(bad_request())))
    }

    fn translate<'a>(
        &'a self,
        _: Call<'a, Upload<audio::TranslationRequest>>,
    ) -> UnaryResult<'a, audio::TranscriptionResponse> {
        Box::pin(std::future::ready(Err(bad_request())))
    }

    fn speech<'a>(&'a self, call: Call<'a, audio::SpeechRequest>) -> CallResult<'a, Bytes, Bytes> {
        Box::pin(async move {
            let (audio, usage) = self.speech_call(call).await?;
            Ok(Outcome::Complete(audio, usage))
        })
    }
}

impl CostBoundProvider for PollyAdapter {
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        let model = upstream_model_of(d.row, d.captured_model);
        let entry = self
            .aws
            .deps
            .prices
            .model_for(price, d.row, &self.id(), &model, req.priced_at)
            .ok_or(fail("cost", PRICE_MISSING))?;
        let FrozenBody::Media(body @ MediaBody::Speech(_)) = &req.body else {
            return Err(fail("speech", "protocol_not_served"));
        };
        let ctx = PricingContext {
            at: self.aws.deps.clock.now(),
            explicit_cache: false,
            price_version: *price,
        };
        // Ruling 118: the character price before the request's characters are read.
        require_prices(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &BilledUnits::of(&Usage::estimated()).service(ServiceUnit::TtsCharacters),
            &ctx,
        )?;
        let inputs = bound_inputs(body);
        let mut usage = Usage {
            requests: 1,
            ..Usage::estimated()
        };
        usage.service.insert(
            ServiceUnit::TtsCharacters,
            unit_upper_bound(BoundUnit::TtsCharacters, &inputs)?,
        );
        price_upper_bound(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &usage,
            &ctx,
        )
    }
}
