//! The Decisions adapter contract and the conversions between the System One format and the IR.
//! Every provider that speaks System One uses these as they are, others override the request and
//! response steps

use std::collections::{BTreeSet, HashMap, HashSet};

use indexmap::IndexMap;
use reqwest::header::HeaderMap;
use serde_json::{Map, Value, json};

use litellm_env::Lookup;
use litellm_llms_types::formats::decisions::{
    BoxAnswer, BoxQuestion, ChoiceAnswer, ChoiceQuestion, DecisionsBase64Media, DecisionsIRAnswer,
    DecisionsIRBoxAnswer, DecisionsIRBoxQuestion, DecisionsIRChoiceAnswer, DecisionsIRChoiceOption,
    DecisionsIRChoiceProbability, DecisionsIRChoiceQuestion, DecisionsIRInput,
    DecisionsIRMultiChoiceAnswer, DecisionsIRPredicateAnswer, DecisionsIRPredicateQuestion,
    DecisionsIRQuestion, DecisionsIRRequest, DecisionsIRResponse, DecisionsIRScoreAnswer,
    DecisionsIRScoreLevel, DecisionsIRScoreProbability, DecisionsIRScoreQuestion, DecisionsIRUsage,
    DecisionsJson, DecisionsMedia, DecisionsUsage, MultiChoiceAnswer, NoulAnswer, NoulQuestion,
    OpenAIChoiceValue, OpenAIDecisionContent, OpenAIDecisionContentPart,
    OpenAIDecisionInputMessage, ScoreAnswer, ScoreQuestion, SingleOrMultiChoiceAnswer,
    SystemOneAnswer, SystemOneQuestion, SystemOneRequest, SystemOneResponse,
};
use litellm_python_compat::{Value as PyValue, repr::repr};

use crate::url_utils::join_api_base;

const RESERVED_HEADERS: [&str; 2] = ["authorization", "content-type"];
const DATA_URL_PREFIX: &str = "data:";
/// The key LiteLLM fills in for hosts that need none. A provider whose key is optional sends none
pub const PLACEHOLDER_API_KEY: &str = "fake-api-key";

/// A request a provider cannot send, and why
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnsupportedDecisionsRequest {
    pub reason: String,
}

/// Why a provider's response could not be read into the IR
#[derive(Debug, thiserror::Error)]
pub enum DecisionsResponseError {
    #[error("{0}")]
    Unreadable(#[from] serde_json::Error),
    #[error("a choice or score answer has no confidence")]
    MissingConfidence,
    #[error(
        "Decisions provider returned answers that cannot be matched to the requested questions: no requested question is named {}",
        python_name(name)
    )]
    UnaskedAnswer { name: Option<String> },
    #[error(
        "Decisions provider returned answers that cannot be matched to the requested questions: answers are out of order and the name {} is used more than once",
        python_name(name)
    )]
    AmbiguousAnswers { name: Option<String> },
    /// A failure the provider reported inside a successful response, with the status it stands for
    #[error("{message}")]
    Upstream { status: u16, message: String },
}

fn python_name(name: &Option<String>) -> String {
    repr(&name.clone().map_or(PyValue::None, PyValue::Str))
}

impl DecisionsResponseError {
    /// The message of the `DecisionsResponseValidationError` Python raises for it.
    pub fn describe(&self, provider: &str) -> String {
        match self {
            Self::Unreadable(_) | Self::MissingConfidence => {
                format!("Decisions provider '{provider}' returned an unexpected response: {self}")
            }
            Self::UnaskedAnswer { .. } | Self::AmbiguousAnswers { .. } | Self::Upstream { .. } => {
                self.to_string()
            }
        }
    }
}

/// Python's `BaseDecisionsConfig`. The defaults are the System One wire, so a System One
/// provider only names its path, environment and limits
pub trait BaseDecisionsConfig: Send + Sync {
    fn path(&self) -> &'static str {
        "/v1/systemone"
    }

    fn api_key_env(&self) -> &'static [&'static str] {
        &[]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &[]
    }

    fn api_key_required(&self) -> bool {
        true
    }

    fn supports_safety_identifier(&self) -> bool {
        false
    }

    /// The most characters the provider takes in a `safety_identifier`
    fn safety_identifier_max_length(&self) -> Option<usize> {
        None
    }

    fn supports_prompt_cache(&self) -> bool {
        false
    }

    fn supports_developer_and_system_messages(&self) -> bool {
        false
    }

    fn supports_images(&self) -> bool {
        false
    }

    fn supports_json_input(&self) -> bool {
        false
    }

    fn max_images(&self) -> Option<usize> {
        None
    }

    fn max_image_bytes(&self) -> Option<usize> {
        None
    }

    fn max_total_image_bytes(&self) -> Option<usize> {
        None
    }

    fn image_media_types(&self) -> Option<&'static [&'static str]> {
        None
    }

    fn inlines_remote_images(&self) -> bool {
        false
    }

    /// Whether the images a call fetches share what its inline ones leave of
    /// `max_total_image_bytes`. Otherwise each may take the download limit
    fn fetches_within_total_image_bytes(&self) -> bool {
        false
    }

    /// Whether images go out as named assets, whose base64 has to be plain base64 text
    fn sends_images_as_assets(&self) -> bool {
        false
    }

    fn openai_evidence_fields(&self) -> &'static [&'static str] {
        &[]
    }

    fn provider_request_fields(&self) -> &'static [&'static str] {
        &[]
    }

    fn confidence_optional(&self) -> bool {
        false
    }

    fn get_default_api_base(&self, _secrets: &dyn Lookup) -> Option<String> {
        None
    }

    fn provider_reported_cost(&self, _response: &DecisionsIRResponse) -> Option<f64> {
        None
    }

    fn missing_api_base_message(&self, custom_llm_provider: &str) -> String {
        format!("api_base is required for Decisions provider '{custom_llm_provider}'")
    }

    fn missing_api_key_message(&self, custom_llm_provider: &str) -> String {
        format!("Missing API key for Decisions provider '{custom_llm_provider}'")
    }

    fn resolve_api_base(&self, api_base: Option<&str>, secrets: &dyn Lookup) -> Option<String> {
        nonempty(api_base)
            .or_else(|| first_secret(self.api_base_env(), secrets))
            .or_else(|| self.get_default_api_base(secrets))
    }

    fn resolve_api_key(&self, api_key: Option<&str>, secrets: &dyn Lookup) -> Option<String> {
        nonempty(api_key).or_else(|| first_secret(self.api_key_env(), secrets))
    }

    /// The api_base and api_key a call uses. A provider that checks its server first refuses a
    /// connection here
    fn resolve_connection(
        &self,
        api_base: Option<&str>,
        api_key: Option<&str>,
        secrets: &dyn Lookup,
    ) -> Result<(Option<String>, Option<String>), UnsupportedDecisionsRequest> {
        Ok((
            self.resolve_api_base(api_base, secrets),
            self.resolve_api_key(api_key, secrets),
        ))
    }

    fn canonical_model(&self, model: &str) -> Result<String, UnsupportedDecisionsRequest> {
        Ok(model.to_owned())
    }

    fn request_model<'a>(&self, model: &'a str) -> &'a str {
        model
    }

    fn validate_environment(
        &self,
        headers: &[(String, String)],
        api_key: Option<&str>,
    ) -> Vec<(String, String)> {
        bearer_environment(headers, api_key)
    }

    /// The credential Python makes for a call to this provider that has no key, and the route does
    /// not
    fn host_credential(&self) -> Option<HostCredential> {
        None
    }

    /// Whether a call with no key needs that credential, which a route without a host then declines
    fn needs_host_credential(&self, _api_base: &str, _secrets: &dyn Lookup) -> bool {
        self.host_credential() == Some(HostCredential::AuthHeaders)
    }

    /// Every environment name the provider's connection reads
    fn secret_names(&self) -> Vec<&'static str> {
        [self.api_key_env(), self.api_base_env()].concat()
    }

    fn get_complete_url(&self, api_base: &str, _model: &str) -> String {
        unversioned_url(api_base, self.path())
    }

    fn sign_request(
        &self,
        headers: Vec<(String, String)>,
        _api_base: &str,
    ) -> Vec<(String, String)> {
        headers
    }

    fn supports_images_in(&self, _input: &DecisionsIRInput, _headers: &[(String, String)]) -> bool {
        self.supports_images()
    }

    fn supports_assets(&self, _headers: &[(String, String)]) -> bool {
        false
    }

    /// A deployment's own flag wins over what the model catalog says
    fn supports_box_questions(
        &self,
        deployment_flag: Option<bool>,
        in_catalog: bool,
        _headers: &[(String, String)],
    ) -> bool {
        deployment_flag.unwrap_or(in_catalog)
    }

    fn supports_audio_input(&self, deployment_flag: Option<bool>, in_catalog: bool) -> bool {
        deployment_flag.unwrap_or(in_catalog)
    }

    fn supports_video_input(&self, deployment_flag: Option<bool>, in_catalog: bool) -> bool {
        deployment_flag.unwrap_or(in_catalog)
    }

    fn supports_pdf_input(&self, deployment_flag: Option<bool>, in_catalog: bool) -> bool {
        deployment_flag.unwrap_or(in_catalog)
    }

    /// The config a System One request to this provider uses, when it is not this one
    fn systemone_config(&self) -> Option<&'static dyn BaseDecisionsConfig> {
        None
    }

    fn transform_decisions_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, UnsupportedDecisionsRequest> {
        Ok(systemone_body(self.request_model(model), request))
    }

    /// The body a host logs for a call whose remote images are about to be fetched, before their
    /// bytes are in it
    fn logged_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, UnsupportedDecisionsRequest> {
        self.transform_decisions_request(model, request)
    }

    fn unwrap_response(&self, payload: Value) -> Value {
        payload
    }

    fn parse_response(
        &self,
        payload: Value,
        request: &DecisionsIRRequest,
    ) -> Result<DecisionsIRResponse, DecisionsResponseError> {
        Ok(parse_systemone_response(
            self.unwrap_response(payload),
            request,
        )?)
    }

    fn transform_decisions_response(
        &self,
        _sent: &SentRequest<'_>,
        _headers: &HeaderMap,
        body: &[u8],
        request: &DecisionsIRRequest,
    ) -> Result<DecisionsIRResponse, DecisionsResponseError> {
        read_decisions_response(self, body, request)
    }
}

/// A credential the route leaves to Python: a key or auth headers it mints, or a signature over the
/// request
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostCredential {
    ApiKey,
    AuthHeaders,
    Signature,
}

/// Where a call was sent, as Python's `transform_decisions_response` reads it from its arguments
/// and the response's request
#[derive(Clone, Copy, Debug, Default)]
pub struct SentRequest<'a> {
    pub model: &'a str,
    pub url: &'a str,
}

/// `path` under `api_base` without its trailing `/v1`: Python's default `get_complete_url`
pub fn unversioned_url(api_base: &str, path: &str) -> String {
    let trimmed = api_base.trim_end_matches('/');
    join_api_base(trimmed.strip_suffix("/v1").unwrap_or(trimmed), path)
}

/// The caller's headers, less any auth or content type of theirs, with the key as a bearer and a
/// JSON content type: Python's default `validate_environment`
pub fn bearer_environment(
    headers: &[(String, String)],
    api_key: Option<&str>,
) -> Vec<(String, String)> {
    environment(
        headers,
        "Authorization",
        api_key.map(|key| format!("Bearer {key}")),
    )
}

/// Python's default `validate_environment` for a provider that takes its key as is in
/// `api_key_header`, which replaces any of the caller's
pub fn api_key_header_environment(
    headers: &[(String, String)],
    api_key_header: &str,
    api_key: Option<&str>,
) -> Vec<(String, String)> {
    environment(headers, api_key_header, api_key.map(str::to_owned))
}

fn environment(
    headers: &[(String, String)],
    auth_header: &str,
    credential: Option<String>,
) -> Vec<(String, String)> {
    headers
        .iter()
        .filter(|(name, _)| {
            !name.eq_ignore_ascii_case(auth_header)
                && !RESERVED_HEADERS.contains(&name.to_ascii_lowercase().as_str())
        })
        .cloned()
        .chain(credential.map(|credential| (auth_header.to_owned(), credential)))
        .chain([("Content-Type".to_owned(), "application/json".to_owned())])
        .collect()
}

/// The key a provider whose key is optional sends: the given or environment key, unless it is
/// the placeholder LiteLLM fills in for keyless hosts
pub fn resolve_api_key_without_placeholder(
    api_key: Option<&str>,
    api_key_env: &[&str],
    secrets: &dyn Lookup,
) -> Option<String> {
    nonempty(api_key)
        .or_else(|| first_secret(api_key_env, secrets))
        .filter(|key| key != PLACEHOLDER_API_KEY)
}

/// Python's default `transform_decisions_response`, for a provider that adds to it
pub fn read_decisions_response<C: BaseDecisionsConfig + ?Sized>(
    config: &C,
    body: &[u8],
    request: &DecisionsIRRequest,
) -> Result<DecisionsIRResponse, DecisionsResponseError> {
    let response = config.parse_response(serde_json::from_slice(body)?, request)?;
    if !config.confidence_optional() && response.answers.iter().any(lacks_confidence) {
        return Err(DecisionsResponseError::MissingConfidence);
    }
    Ok(response)
}

/// The System One key of each question: its name when every question has a distinct one, its
/// position otherwise
pub fn systemone_keys(questions: &[DecisionsIRQuestion]) -> Vec<String> {
    let names: Vec<&str> = questions
        .iter()
        .filter_map(DecisionsIRQuestion::name)
        .collect();
    if names.iter().collect::<HashSet<_>>().len() == questions.len() {
        return names.into_iter().map(str::to_owned).collect();
    }
    (0..questions.len())
        .map(|index| index.to_string())
        .collect()
}

pub fn systemone_request_to_ir(request: SystemOneRequest) -> DecisionsIRRequest {
    DecisionsIRRequest {
        input: DecisionsIRInput::State {
            state: request.state,
            images: request.images,
        },
        questions: request
            .questions
            .into_iter()
            .map(|(name, question)| ir_question(name, question))
            .collect(),
        safety_identifier: request
            .extra
            .get("safety_identifier")
            .and_then(Value::as_str)
            .map(str::to_owned),
        prompt_cache_key: None,
        prompt_cache_options: None,
        assets: request.assets,
        audio: request.audio,
        videos: request.videos,
        documents: Vec::new(),
        drop_params: false,
        dropped_image_positions: BTreeSet::new(),
        provider_fields: request.extra,
    }
}

/// One image of a request, where the caller put it
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InputImage<'a> {
    Url(&'a str),
    Base64(&'a DecisionsBase64Media),
}

impl<'a> From<&'a DecisionsMedia> for InputImage<'a> {
    fn from(media: &'a DecisionsMedia) -> Self {
        match media {
            DecisionsMedia::Url(url) => Self::Url(url),
            DecisionsMedia::Base64(media) => Self::Base64(media),
        }
    }
}

pub fn input_images(input: &DecisionsIRInput) -> Vec<InputImage<'_>> {
    match input {
        DecisionsIRInput::State { images, .. } => images.iter().map(InputImage::from).collect(),
        DecisionsIRInput::Messages(messages) => messages
            .iter()
            .flat_map(message_parts)
            .filter_map(|part| match part {
                OpenAIDecisionContentPart::InputImage(image) => {
                    Some(InputImage::Url(&image.image_url))
                }
                _ => None,
            })
            .collect(),
    }
}

/// The request field a caller put images in, for errors that name it
pub fn image_param(input: &DecisionsIRInput) -> Option<&'static str> {
    if input_images(input).is_empty() {
        return None;
    }
    match input {
        DecisionsIRInput::State { .. } => Some("images"),
        DecisionsIRInput::Messages(_) => Some("input_image"),
    }
}

pub fn with_images_where(
    input: &DecisionsIRInput,
    keep: impl Fn(InputImage<'_>) -> bool,
) -> DecisionsIRInput {
    match input {
        DecisionsIRInput::State { state, images } => DecisionsIRInput::State {
            state: state.clone(),
            images: images
                .iter()
                .filter(|image| keep((*image).into()))
                .cloned()
                .collect(),
        },
        DecisionsIRInput::Messages(messages) => messages_with_parts_where(messages, |part| {
            !matches!(part, OpenAIDecisionContentPart::InputImage(image)
                if !keep(InputImage::Url(&image.image_url)))
        }),
    }
}

/// The positions the request's images were given at, counted from 1 with the dropped ones
pub fn kept_image_positions(request: &DecisionsIRRequest) -> Vec<usize> {
    let dropped = &request.dropped_image_positions;
    (1..=input_images(&request.input).len() + dropped.len())
        .filter(|position| !dropped.contains(position))
        .collect()
}

/// The request with only the images `keep` accepts, noting the positions of the others
pub fn with_request_images_where(
    request: &DecisionsIRRequest,
    keep: impl Fn(InputImage<'_>) -> bool,
) -> DecisionsIRRequest {
    let dropped = input_images(&request.input)
        .into_iter()
        .zip(kept_image_positions(request))
        .filter(|(image, _)| !keep(*image))
        .map(|(_, position)| position)
        .chain(request.dropped_image_positions.iter().copied())
        .collect();
    DecisionsIRRequest {
        input: with_images_where(&request.input, keep),
        dropped_image_positions: dropped,
        ..request.clone()
    }
}

pub fn has_json_input(input: &DecisionsIRInput) -> bool {
    matches!(input, DecisionsIRInput::Messages(messages)
        if messages.iter().flat_map(message_parts).any(is_json_part))
}

pub fn without_json_input(input: &DecisionsIRInput) -> DecisionsIRInput {
    match input {
        DecisionsIRInput::State { .. } => input.clone(),
        DecisionsIRInput::Messages(messages) => {
            messages_with_parts_where(messages, |part| !is_json_part(part))
        }
    }
}

pub fn has_file_input(input: &DecisionsIRInput) -> bool {
    matches!(input, DecisionsIRInput::Messages(messages)
        if messages.iter().flat_map(message_parts).any(is_file_part))
}

pub fn without_file_input(input: &DecisionsIRInput) -> DecisionsIRInput {
    match input {
        DecisionsIRInput::State { .. } => input.clone(),
        DecisionsIRInput::Messages(messages) => {
            messages_with_parts_where(messages, |part| !is_file_part(part))
        }
    }
}

/// The distinct `http(s)` image URLs, in the order the input first gives them
pub fn remote_image_urls(input: &DecisionsIRInput) -> Vec<String> {
    let mut seen = HashSet::new();
    input_images(input)
        .into_iter()
        .filter_map(|image| match image {
            InputImage::Url(url) if is_remote(url) => Some(url),
            _ => None,
        })
        .filter(|url| seen.insert(*url))
        .map(str::to_owned)
        .collect()
}

pub fn with_inlined_images(
    input: &DecisionsIRInput,
    data_urls: &HashMap<String, String>,
) -> DecisionsIRInput {
    let inlined = |url: &String| data_urls.get(url).unwrap_or(url).clone();
    match input {
        DecisionsIRInput::State { state, images } => DecisionsIRInput::State {
            state: state.clone(),
            images: images
                .iter()
                .map(|image| match image {
                    DecisionsMedia::Url(url) => DecisionsMedia::Url(inlined(url)),
                    DecisionsMedia::Base64(_) => image.clone(),
                })
                .collect(),
        },
        DecisionsIRInput::Messages(messages) => messages_with_parts(messages, |part| match part {
            OpenAIDecisionContentPart::InputImage(image) => {
                let mut image = image.clone();
                image.image_url = inlined(&image.image_url);
                OpenAIDecisionContentPart::InputImage(image)
            }
            _ => part.clone(),
        }),
    }
}

pub fn without_prompt_cache_breakpoints(input: &DecisionsIRInput) -> DecisionsIRInput {
    match input {
        DecisionsIRInput::State { .. } => input.clone(),
        DecisionsIRInput::Messages(messages) => messages_with_parts(messages, |part| match part {
            OpenAIDecisionContentPart::InputText(text) => {
                let mut text = text.clone();
                text.prompt_cache_breakpoint = None;
                OpenAIDecisionContentPart::InputText(text)
            }
            OpenAIDecisionContentPart::InputImage(image) => {
                let mut image = image.clone();
                image.prompt_cache_breakpoint = None;
                OpenAIDecisionContentPart::InputImage(image)
            }
            OpenAIDecisionContentPart::InputFile(_) | OpenAIDecisionContentPart::InputJson(_) => {
                part.clone()
            }
        }),
    }
}

/// The media type of an embedded image, lowercased and without parameters. A URL that is not a
/// data URL has none
pub fn image_media_type(image: InputImage<'_>) -> Option<String> {
    match image {
        InputImage::Base64(media) => Some(media_type(&media.content_type)),
        InputImage::Url(url) => url
            .get(..DATA_URL_PREFIX.len())
            .filter(|prefix| prefix.eq_ignore_ascii_case(DATA_URL_PREFIX))
            .map(|_| media_type(&url[DATA_URL_PREFIX.len()..])),
    }
}

/// The request as the JSON of the System One wire
pub fn systemone_body(model: &str, request: &DecisionsIRRequest) -> Value {
    serde_json::to_value(ir_to_systemone_request(model, request))
        .expect("System One requests serialize")
}

pub fn ir_to_systemone_request(model: &str, request: &DecisionsIRRequest) -> SystemOneRequest {
    let images = input_images(&request.input);
    SystemOneRequest {
        model: model.to_owned(),
        state: systemone_state(&request.input),
        audio: request.audio.clone(),
        videos: request.videos.clone(),
        documents: (!request.documents.is_empty()).then(|| json!(request.documents)),
        questions: systemone_keys(&request.questions)
            .into_iter()
            .zip(request.questions.iter().map(systemone_question))
            .collect(),
        images: images.into_iter().map(systemone_image).collect(),
        assets: request.assets.clone(),
        extra: Map::new(),
    }
}

pub fn parse_systemone_response(
    payload: Value,
    request: &DecisionsIRRequest,
) -> Result<DecisionsIRResponse, serde_json::Error> {
    serde_json::from_value(payload).map(|response| systemone_response_to_ir(response, request))
}

fn systemone_response_to_ir(
    mut response: SystemOneResponse,
    request: &DecisionsIRRequest,
) -> DecisionsIRResponse {
    let answers = systemone_keys(&request.questions)
        .iter()
        .zip(&request.questions)
        .map(|(key, question)| ir_answer(question, response.answers.swap_remove(key)))
        .collect();
    DecisionsIRResponse {
        model: response.model,
        answers,
        usage: response.usage.map(|usage| DecisionsIRUsage {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            cached_tokens: usage.cached_tokens,
            cache_write_tokens: usage.cache_write_tokens,
            extra: usage.extra,
            ..DecisionsIRUsage::default()
        }),
        extra: response.extra,
        reported_cost: None,
    }
}

pub fn ir_to_systemone_response(
    response: &DecisionsIRResponse,
    request: &DecisionsIRRequest,
) -> SystemOneResponse {
    SystemOneResponse {
        model: response.model.clone(),
        answers: systemone_keys(&request.questions)
            .into_iter()
            .zip(&response.answers)
            .filter_map(|(key, answer)| systemone_answer(answer).map(|answer| (key, answer)))
            .collect(),
        usage: response.usage.as_ref().map(|usage| DecisionsUsage {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            cached_tokens: usage.cached_tokens,
            cache_write_tokens: usage.cache_write_tokens,
            extra: without_keys(&usage.extra, DECISIONS_USAGE_FIELDS),
        }),
        extra: without_keys(&response.extra, SYSTEMONE_RESPONSE_FIELDS),
    }
}

/// A numeric `cost` the provider put in its usage
pub fn usage_reported_cost(response: &DecisionsIRResponse) -> Option<f64> {
    response.usage.as_ref()?.extra.get("cost")?.as_f64()
}

fn lacks_confidence(answer: &DecisionsIRAnswer) -> bool {
    match answer {
        DecisionsIRAnswer::Choice(answer) => answer.confidence.is_none(),
        DecisionsIRAnswer::Score(answer) => answer.confidence.is_none(),
        _ => false,
    }
}

const DECISIONS_USAGE_FIELDS: &[&str] = &[
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "cache_write_tokens",
];
const SYSTEMONE_RESPONSE_FIELDS: &[&str] = &["model", "answers", "usage"];
const NOUL_ANSWER_FIELDS: &[&str] = &["type", "noul"];
const CHOICE_ANSWER_FIELDS: &[&str] = &["type", "choice", "confidence", "probabilities"];
const SCORE_ANSWER_FIELDS: &[&str] = &["type", "score", "confidence", "legend", "probabilities"];
const MULTI_CHOICE_ANSWER_FIELDS: &[&str] = &["type", "multiple", "choices", "probabilities"];
const BOX_ANSWER_FIELDS: &[&str] = &["type", "box", "confidence", "found"];

fn nonempty(value: Option<&str>) -> Option<String> {
    value.filter(|value| !value.is_empty()).map(str::to_owned)
}

fn first_secret(names: &[&str], secrets: &dyn Lookup) -> Option<String> {
    names
        .iter()
        .find_map(|name| secrets.get(name).filter(|value| !value.is_empty()))
}

fn ir_question(name: String, question: SystemOneQuestion) -> DecisionsIRQuestion {
    match question {
        SystemOneQuestion::Noul(NoulQuestion {
            instructions,
            criteria,
            extra,
        }) => DecisionsIRQuestion::Predicate(DecisionsIRPredicateQuestion {
            name: Some(name),
            instructions,
            criteria,
            extra,
        }),
        SystemOneQuestion::Choice(ChoiceQuestion {
            instructions,
            criteria,
            extra,
        }) => DecisionsIRQuestion::Choice(DecisionsIRChoiceQuestion {
            name: Some(name),
            instructions,
            choices: criteria
                .into_iter()
                .map(|(value, description)| DecisionsIRChoiceOption {
                    value: OpenAIChoiceValue::Text(value),
                    description,
                })
                .collect(),
            extra,
        }),
        SystemOneQuestion::Score(ScoreQuestion {
            instructions,
            criteria,
            extra,
        }) => DecisionsIRQuestion::Score(DecisionsIRScoreQuestion {
            name: Some(name),
            instructions,
            levels: criteria
                .into_iter()
                .map(|label| DecisionsIRScoreLevel {
                    label,
                    description: None,
                })
                .collect(),
            extra,
        }),
        SystemOneQuestion::Box(BoxQuestion {
            instructions,
            extra,
        }) => DecisionsIRQuestion::Box(DecisionsIRBoxQuestion {
            name: Some(name),
            instructions,
            extra,
        }),
    }
}

fn message_parts(message: &OpenAIDecisionInputMessage) -> &[OpenAIDecisionContentPart] {
    match &message.content {
        OpenAIDecisionContent::Text(_) => &[],
        OpenAIDecisionContent::Parts(parts) => parts,
    }
}

fn is_json_part(part: &OpenAIDecisionContentPart) -> bool {
    matches!(part, OpenAIDecisionContentPart::InputJson(_))
}

fn is_file_part(part: &OpenAIDecisionContentPart) -> bool {
    matches!(part, OpenAIDecisionContentPart::InputFile(_))
}

pub fn is_remote(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

/// Keeps the parts `keep` accepts, and drops a message left with no parts
fn messages_with_parts_where(
    messages: &[OpenAIDecisionInputMessage],
    keep: impl Fn(&OpenAIDecisionContentPart) -> bool,
) -> DecisionsIRInput {
    DecisionsIRInput::Messages(
        messages
            .iter()
            .filter_map(|message| match &message.content {
                OpenAIDecisionContent::Text(_) => Some(message.clone()),
                OpenAIDecisionContent::Parts(parts) => {
                    let kept: Vec<_> = parts.iter().filter(|part| keep(part)).cloned().collect();
                    (!kept.is_empty()).then(|| OpenAIDecisionInputMessage {
                        content: OpenAIDecisionContent::Parts(kept),
                        ..message.clone()
                    })
                }
            })
            .collect(),
    )
}

fn messages_with_parts(
    messages: &[OpenAIDecisionInputMessage],
    map: impl Fn(&OpenAIDecisionContentPart) -> OpenAIDecisionContentPart,
) -> DecisionsIRInput {
    DecisionsIRInput::Messages(
        messages
            .iter()
            .map(|message| match &message.content {
                OpenAIDecisionContent::Text(_) => message.clone(),
                OpenAIDecisionContent::Parts(parts) => OpenAIDecisionInputMessage {
                    content: OpenAIDecisionContent::Parts(parts.iter().map(&map).collect()),
                    ..message.clone()
                },
            })
            .collect(),
    )
}

fn message_texts(message: &OpenAIDecisionInputMessage) -> Vec<&str> {
    match &message.content {
        OpenAIDecisionContent::Text(text) => vec![text],
        OpenAIDecisionContent::Parts(parts) => parts
            .iter()
            .filter_map(|part| match part {
                OpenAIDecisionContentPart::InputText(text) => Some(text.text.as_str()),
                _ => None,
            })
            .collect(),
    }
}

fn systemone_state(input: &DecisionsIRInput) -> DecisionsJson {
    match input {
        DecisionsIRInput::State { state, .. } => state.clone(),
        DecisionsIRInput::Messages(messages) => DecisionsJson::Text(
            messages
                .iter()
                .flat_map(message_texts)
                .collect::<Vec<_>>()
                .join("\n\n"),
        ),
    }
}

fn media_type(content_type: &str) -> String {
    content_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_lowercase()
}

fn systemone_image(image: InputImage<'_>) -> DecisionsMedia {
    match image {
        InputImage::Base64(media) => DecisionsMedia::Base64(DecisionsBase64Media {
            content_type: media_type(&media.content_type),
            base64: media.base64.clone(),
        }),
        InputImage::Url(url) => DecisionsMedia::Url(match image_media_type(image) {
            Some(media_type) => {
                let data = url.split_once(',').map_or("", |(_, data)| data);
                format!("{DATA_URL_PREFIX}{media_type};base64,{data}")
            }
            None => url.to_owned(),
        }),
    }
}

fn level_criterion(level: &DecisionsIRScoreLevel) -> DecisionsJson {
    match &level.description {
        None => level.label.clone(),
        Some(description) => DecisionsJson::Text(format!("{}: {description}", level.label.text())),
    }
}

fn systemone_question(question: &DecisionsIRQuestion) -> SystemOneQuestion {
    match question {
        DecisionsIRQuestion::Predicate(question) => SystemOneQuestion::Noul(NoulQuestion {
            instructions: question.instructions.clone(),
            criteria: question.criteria.clone(),
            extra: question.extra.clone(),
        }),
        DecisionsIRQuestion::Choice(question) => SystemOneQuestion::Choice(ChoiceQuestion {
            instructions: question.instructions.clone(),
            criteria: question
                .choices
                .iter()
                .map(|option| {
                    (
                        option.value.systemone_key().to_owned(),
                        option.description.clone(),
                    )
                })
                .collect(),
            extra: question.extra.clone(),
        }),
        DecisionsIRQuestion::Score(question) => SystemOneQuestion::Score(ScoreQuestion {
            instructions: question.instructions.clone(),
            criteria: question.levels.iter().map(level_criterion).collect(),
            extra: question.extra.clone(),
        }),
        DecisionsIRQuestion::Box(question) => SystemOneQuestion::Box(BoxQuestion {
            instructions: question.instructions.clone(),
            extra: question.extra.clone(),
        }),
    }
}

fn typed_choice(question: &DecisionsIRChoiceQuestion, key: String) -> OpenAIChoiceValue {
    question
        .choices
        .iter()
        .find(|option| option.value.systemone_key() == key)
        .map_or(OpenAIChoiceValue::Text(key), |option| option.value.clone())
}

fn typed_probabilities(
    question: &DecisionsIRChoiceQuestion,
    probabilities: IndexMap<String, f64>,
) -> Vec<DecisionsIRChoiceProbability> {
    probabilities
        .into_iter()
        .map(|(key, probability)| DecisionsIRChoiceProbability {
            value: typed_choice(question, key),
            probability,
        })
        .collect()
}

fn keyed_probabilities(probabilities: &[DecisionsIRChoiceProbability]) -> IndexMap<String, f64> {
    probabilities
        .iter()
        .map(|item| (item.value.systemone_key().to_owned(), item.probability))
        .collect()
}

fn ir_answer(question: &DecisionsIRQuestion, answer: Option<SystemOneAnswer>) -> DecisionsIRAnswer {
    match (question, answer) {
        (DecisionsIRQuestion::Predicate(_), Some(SystemOneAnswer::Noul(answer))) => {
            DecisionsIRAnswer::Predicate(DecisionsIRPredicateAnswer {
                probability: answer.noul,
                extra: answer.extra,
            })
        }
        (
            DecisionsIRQuestion::Choice(question),
            Some(SystemOneAnswer::Choice(SingleOrMultiChoiceAnswer::Single(answer))),
        ) => DecisionsIRAnswer::Choice(DecisionsIRChoiceAnswer {
            choice: typed_choice(question, answer.choice),
            confidence: answer.confidence,
            probabilities: typed_probabilities(question, answer.probabilities),
            extra: answer.extra,
        }),
        (
            DecisionsIRQuestion::Choice(question),
            Some(SystemOneAnswer::Choice(SingleOrMultiChoiceAnswer::Multiple(answer))),
        ) => DecisionsIRAnswer::MultiChoice(DecisionsIRMultiChoiceAnswer {
            choices: answer
                .choices
                .into_iter()
                .map(|choice| typed_choice(question, choice))
                .collect(),
            probabilities: typed_probabilities(question, answer.probabilities),
            extra: answer.extra,
        }),
        (DecisionsIRQuestion::Score(question), Some(SystemOneAnswer::Score(answer))) => {
            DecisionsIRAnswer::Score(DecisionsIRScoreAnswer {
                score: answer.score,
                confidence: answer.confidence,
                probabilities: question
                    .levels
                    .iter()
                    .enumerate()
                    .filter_map(|(index, level)| {
                        let key = index.to_string();
                        Some(DecisionsIRScoreProbability {
                            value: i64::try_from(index).ok()?,
                            label: answer.legend.get(&key).unwrap_or(&level.label).clone(),
                            probability: *answer.probabilities.get(&key)?,
                        })
                    })
                    .collect(),
                extra: answer.extra,
            })
        }
        (DecisionsIRQuestion::Box(_), Some(SystemOneAnswer::Box(answer))) => {
            DecisionsIRAnswer::Box(DecisionsIRBoxAnswer {
                region: answer.region,
                confidence: answer.confidence.flatten(),
                found: answer.found,
                extra: answer.extra,
            })
        }
        _ => DecisionsIRAnswer::Refusal,
    }
}

fn without_keys(extra: &Map<String, Value>, fields: &[&str]) -> Map<String, Value> {
    extra
        .iter()
        .filter(|(key, _)| !fields.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

fn systemone_answer(answer: &DecisionsIRAnswer) -> Option<SystemOneAnswer> {
    Some(match answer {
        DecisionsIRAnswer::Predicate(answer) => SystemOneAnswer::Noul(NoulAnswer {
            noul: answer.probability,
            extra: without_keys(&answer.extra, NOUL_ANSWER_FIELDS),
        }),
        DecisionsIRAnswer::Choice(answer) => {
            SystemOneAnswer::Choice(SingleOrMultiChoiceAnswer::Single(ChoiceAnswer {
                choice: answer.choice.systemone_key().to_owned(),
                confidence: answer.confidence,
                probabilities: keyed_probabilities(&answer.probabilities),
                extra: without_keys(&answer.extra, CHOICE_ANSWER_FIELDS),
            }))
        }
        DecisionsIRAnswer::MultiChoice(answer) => {
            SystemOneAnswer::Choice(SingleOrMultiChoiceAnswer::Multiple(MultiChoiceAnswer {
                multiple: true,
                choices: answer
                    .choices
                    .iter()
                    .map(|choice| choice.systemone_key().to_owned())
                    .collect(),
                probabilities: keyed_probabilities(&answer.probabilities),
                extra: without_keys(&answer.extra, MULTI_CHOICE_ANSWER_FIELDS),
            }))
        }
        DecisionsIRAnswer::Score(answer) => SystemOneAnswer::Score(ScoreAnswer {
            score: answer.score,
            confidence: answer.confidence,
            legend: answer
                .probabilities
                .iter()
                .map(|item| (item.value.to_string(), item.label.clone()))
                .collect(),
            probabilities: answer
                .probabilities
                .iter()
                .map(|item| (item.value.to_string(), item.probability))
                .collect(),
            extra: without_keys(&answer.extra, SCORE_ANSWER_FIELDS),
        }),
        DecisionsIRAnswer::Box(answer) => SystemOneAnswer::Box(BoxAnswer {
            region: answer.region.clone(),
            confidence: (answer.region.is_some() || answer.confidence.is_some())
                .then_some(answer.confidence),
            found: answer.found,
            extra: without_keys(&answer.extra, BOX_ANSWER_FIELDS),
        }),
        DecisionsIRAnswer::Refusal => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::{fixture, rstest};
    use serde_json::json;

    struct SystemOne;

    impl BaseDecisionsConfig for SystemOne {
        fn api_key_env(&self) -> &'static [&'static str] {
            &["FIRST_KEY", "SECOND_KEY"]
        }
    }

    struct ConfidenceOptional;

    impl BaseDecisionsConfig for ConfidenceOptional {
        fn confidence_optional(&self) -> bool {
            true
        }
    }

    fn request(body: Value) -> DecisionsIRRequest {
        systemone_request_to_ir(serde_json::from_value(body).unwrap())
    }

    fn messages(input: Value) -> DecisionsIRInput {
        DecisionsIRInput::Messages(serde_json::from_value(input).unwrap())
    }

    #[fixture]
    fn questions() -> DecisionsIRRequest {
        request(json!({
            "model": "m",
            "state": "s",
            "questions": {
                "spam": {"type": "noul", "instructions": "Spam?"},
                "tone": {"type": "choice", "criteria": {"calm": null, "angry": "shouting"}},
                "level": {"type": "score", "criteria": ["low", "mid", "high"]},
                "mug": {"type": "box", "instructions": "the mug"},
            },
        }))
    }

    #[rstest]
    fn a_system_one_request_is_sent_on_as_the_caller_wrote_it() {
        let body = json!({
            "model": "m",
            "state": {"ticket": "refund please"},
            "audio": [{"content_type": "audio/wav", "base64": "AAAA"}],
            "questions": {
                "spam": {"type": "noul", "criteria": {"true": "ads", "false": null}, "weight": 2},
                "tone": {"type": "choice", "instructions": "Tone?", "criteria": {"calm": null}},
                "level": {"type": "score", "criteria": ["low", {"level": "high"}]},
            },
            "images": ["https://example.com/a.png"],
            "assets": {"photo": {"type": "image", "format": "png", "data_base64": "AAAA"}},
        });

        let sent = ir_to_systemone_request("m", &request(body.clone()));

        assert_eq!(serde_json::to_value(sent).unwrap(), body);
    }

    #[rstest]
    #[case::text(json!("user-1"), Some("user-1"))]
    #[case::not_text(json!(7), None)]
    fn a_system_one_safety_identifier_is_read_from_the_body(
        #[case] identifier: Value,
        #[case] read: Option<&str>,
    ) {
        let ir = request(
            json!({"model": "m", "state": "s", "questions": {}, "safety_identifier": identifier}),
        );

        assert_eq!(ir.safety_identifier.as_deref(), read);
    }

    #[rstest]
    #[case::data_url("DATA:Image/PNG;charset=x;base64,AAAA", json!("data:image/png;base64,AAAA"))]
    #[case::remote_url("https://example.com/a.png", json!("https://example.com/a.png"))]
    #[case::base64(json!({"content_type": " Image/JPEG; q=1", "base64": "AAAA"}), json!({"content_type": "image/jpeg", "base64": "AAAA"}))]
    fn an_image_is_sent_with_its_bare_lowercase_media_type(
        #[case] image: impl Into<Value>,
        #[case] sent: Value,
    ) {
        let ir =
            request(json!({"model": "m", "state": "s", "questions": {}, "images": [image.into()]}));

        assert_eq!(
            serde_json::to_value(ir_to_systemone_request("m", &ir)).unwrap()["images"],
            json!([sent])
        );
    }

    #[rstest]
    #[case::distinct(&[Some("a"), Some("b")], &["a", "b"])]
    #[case::repeated(&[Some("a"), Some("a")], &["0", "1"])]
    #[case::unnamed(&[Some("a"), None], &["0", "1"])]
    fn questions_are_keyed_by_name_only_when_every_name_is_distinct(
        #[case] names: &[Option<&str>],
        #[case] keys: &[&str],
    ) {
        let questions: Vec<_> = names
            .iter()
            .map(|name| {
                DecisionsIRQuestion::Box(DecisionsIRBoxQuestion {
                    name: name.map(str::to_owned),
                    instructions: DecisionsJson::from("x"),
                    extra: Map::new(),
                })
            })
            .collect();

        assert_eq!(systemone_keys(&questions), keys);
    }

    #[rstest]
    fn messages_become_a_state_of_their_texts() {
        let ir = DecisionsIRRequest {
            input: messages(json!([
                {"role": "system", "content": "Be strict"},
                {"content": [
                    {"type": "input_text", "text": "first"},
                    {"type": "input_image", "image_url": "https://example.com/a.png"},
                    {"type": "input_text", "text": "second"},
                ]},
            ])),
            ..request(json!({"model": "m", "state": "", "questions": {}}))
        };

        let sent = serde_json::to_value(ir_to_systemone_request("m", &ir)).unwrap();

        assert_eq!(sent["state"], json!("Be strict\n\nfirst\n\nsecond"));
        assert_eq!(sent["images"], json!(["https://example.com/a.png"]));
    }

    #[rstest]
    fn openai_questions_are_sent_with_system_one_keys_and_criteria() {
        let ir = DecisionsIRRequest {
            questions: vec![
                DecisionsIRQuestion::Choice(DecisionsIRChoiceQuestion {
                    name: Some("ok".to_owned()),
                    instructions: Some(DecisionsJson::from("Ok?")),
                    choices: vec![
                        DecisionsIRChoiceOption {
                            value: OpenAIChoiceValue::Bool(true),
                            description: Some(DecisionsJson::from("fine")),
                        },
                        DecisionsIRChoiceOption {
                            value: OpenAIChoiceValue::Bool(false),
                            description: None,
                        },
                    ],
                    extra: Map::new(),
                }),
                DecisionsIRQuestion::Score(DecisionsIRScoreQuestion {
                    name: Some("level".to_owned()),
                    instructions: Some(DecisionsJson::from("How bad?")),
                    levels: vec![
                        DecisionsIRScoreLevel {
                            label: DecisionsJson::from("low"),
                            description: Some("barely".to_owned()),
                        },
                        DecisionsIRScoreLevel {
                            label: serde_json::from_value(json!({"high": 1})).unwrap(),
                            description: Some("very".to_owned()),
                        },
                    ],
                    extra: Map::new(),
                }),
            ],
            ..request(json!({"model": "m", "state": "s", "questions": {}}))
        };

        let sent = serde_json::to_value(ir_to_systemone_request("m", &ir)).unwrap();

        assert_eq!(
            sent["questions"],
            json!({
                "ok": {"type": "choice", "instructions": "Ok?", "criteria": {"true": "fine", "false": null}},
                "level": {"type": "score", "instructions": "How bad?", "criteria": ["low: barely", "{\"high\": 1}: very"]},
            })
        );
    }

    #[rstest]
    fn a_response_reads_into_one_answer_per_question_in_question_order(
        questions: DecisionsIRRequest,
    ) {
        let response = parse_systemone_response(
            json!({
                "model": "m",
                "answers": {
                    "mug": {"type": "box", "box": {"top": 0, "bottom": 1, "left": 0, "right": 1}, "confidence": null},
                    "level": {"type": "score", "score": 2, "confidence": 0.9, "legend": ["L", "M", "H"], "probabilities": {"0": 0.1, "2": 0.9}},
                    "tone": {"type": "noul", "noul": 0.5},
                },
            }),
            &questions,
        )
        .unwrap();

        assert_eq!(response.answers[0], DecisionsIRAnswer::Refusal);
        assert_eq!(response.answers[1], DecisionsIRAnswer::Refusal);
        assert_eq!(
            response.answers[2],
            DecisionsIRAnswer::Score(DecisionsIRScoreAnswer {
                score: 2.0,
                confidence: Some(0.9),
                probabilities: vec![
                    DecisionsIRScoreProbability {
                        value: 0,
                        label: DecisionsJson::from("L"),
                        probability: 0.1
                    },
                    DecisionsIRScoreProbability {
                        value: 2,
                        label: DecisionsJson::from("H"),
                        probability: 0.9
                    },
                ],
                extra: Map::new(),
            })
        );
        assert!(matches!(response.answers[3], DecisionsIRAnswer::Box(_)));
    }

    #[rstest]
    fn a_score_label_missing_from_the_legend_is_the_questions_own(questions: DecisionsIRRequest) {
        let response = parse_systemone_response(
            json!({"answers": {"level": {"type": "score", "score": 1, "confidence": 1, "legend": {}, "probabilities": {"1": 1}}}}),
            &questions,
        )
        .unwrap();

        assert!(
            matches!(&response.answers[2], DecisionsIRAnswer::Score(answer)
            if answer.probabilities[0].label == DecisionsJson::from("mid"))
        );
    }

    #[rstest]
    fn a_boolean_choice_answer_reads_back_as_a_boolean() {
        let ir = DecisionsIRRequest {
            questions: vec![DecisionsIRQuestion::Choice(DecisionsIRChoiceQuestion {
                name: Some("ok".to_owned()),
                instructions: None,
                choices: vec![
                    DecisionsIRChoiceOption {
                        value: OpenAIChoiceValue::Bool(true),
                        description: None,
                    },
                    DecisionsIRChoiceOption {
                        value: OpenAIChoiceValue::Bool(false),
                        description: None,
                    },
                ],
                extra: Map::new(),
            })],
            ..request(json!({"model": "m", "state": "s", "questions": {}}))
        };

        let response = parse_systemone_response(
            json!({"answers": {"ok": {"type": "choice", "choice": "false", "confidence": 1, "probabilities": {"true": 0.2, "false": 0.8, "other": 0}}}}),
            &ir,
        )
        .unwrap();

        assert_eq!(
            response.answers[0],
            DecisionsIRAnswer::Choice(DecisionsIRChoiceAnswer {
                choice: OpenAIChoiceValue::Bool(false),
                confidence: Some(1.0),
                probabilities: vec![
                    DecisionsIRChoiceProbability {
                        value: OpenAIChoiceValue::Bool(true),
                        probability: 0.2
                    },
                    DecisionsIRChoiceProbability {
                        value: OpenAIChoiceValue::Bool(false),
                        probability: 0.8
                    },
                    DecisionsIRChoiceProbability {
                        value: OpenAIChoiceValue::Text("other".to_owned()),
                        probability: 0.0
                    },
                ],
                extra: Map::new(),
            })
        );
    }

    #[rstest]
    fn a_response_writes_back_to_callers_as_python_does(questions: DecisionsIRRequest) {
        let payload = json!({
            "model": "m",
            "answers": {
                "spam": {"type": "noul", "noul": 0.25, "why": "ads"},
                "tone": {"type": "choice", "choice": "calm", "confidence": 0.7, "probabilities": {"calm": 0.7, "angry": 0.3}},
                "level": {"type": "score", "score": 1, "confidence": 0.6, "legend": ["low", "mid", "high"], "probabilities": {"1": 0.6}},
            },
            "usage": {"input_tokens": 10, "cached_tokens": 4, "cost": 0.5},
            "trace": "t",
        });
        let response = parse_systemone_response(payload, &questions).unwrap();

        assert_eq!(
            serde_json::to_string(&ir_to_systemone_response(&response, &questions)).unwrap(),
            r#"{"model":"m","answers":{"spam":{"type":"noul","noul":0.25,"why":"ads"},"tone":{"type":"choice","choice":"calm","confidence":0.7,"probabilities":{"calm":0.7,"angry":0.3}},"level":{"type":"score","score":1.0,"confidence":0.6,"legend":{"1":"mid"},"probabilities":{"1":0.6}}},"usage":{"input_tokens":10,"output_tokens":0,"cost":0.5},"trace":"t"}"#
        );
        assert_eq!(response.usage.as_ref().unwrap().cached_tokens, 4);
        assert_eq!(usage_reported_cost(&response), Some(0.5));
    }

    #[rstest]
    #[case::missing(json!({"answers": {}}), None)]
    #[case::text(json!({"answers": {}, "usage": {"cost": "0.5"}}), None)]
    #[case::integer(json!({"answers": {}, "usage": {"cost": 2}}), Some(2.0))]
    fn only_a_numeric_usage_cost_is_reported(#[case] payload: Value, #[case] cost: Option<f64>) {
        let response = parse_systemone_response(
            payload,
            &request(json!({"model": "m", "state": "s", "questions": {}})),
        )
        .unwrap();

        assert_eq!(usage_reported_cost(&response), cost);
    }

    #[rstest]
    #[case::required(&SystemOne as &dyn BaseDecisionsConfig, false)]
    #[case::optional(&ConfidenceOptional as &dyn BaseDecisionsConfig, true)]
    fn a_choice_without_confidence_fails_unless_the_provider_allows_it(
        questions: DecisionsIRRequest,
        #[case] config: &dyn BaseDecisionsConfig,
        #[case] accepted: bool,
    ) {
        let body = br#"{"answers": {"tone": {"type": "choice", "choice": "calm", "probabilities": {"calm": 1}}}}"#;

        let result = config.transform_decisions_response(
            &SentRequest::default(),
            &HeaderMap::new(),
            body,
            &questions,
        );

        assert_eq!(
            result.map(|_| ()).map_err(|error| error.to_string()),
            if accepted {
                Ok(())
            } else {
                Err(DecisionsResponseError::MissingConfidence.to_string())
            }
        );
    }

    #[rstest]
    #[case::not_json(b"oops".as_slice())]
    #[case::unknown_answer_type(br#"{"answers": {"spam": {"type": "maybe"}}}"#.as_slice())]
    fn an_unreadable_response_keeps_the_json_error_as_its_cause(
        questions: DecisionsIRRequest,
        #[case] body: &[u8],
    ) {
        let error = SystemOne
            .transform_decisions_response(
                &SentRequest::default(),
                &HeaderMap::new(),
                body,
                &questions,
            )
            .unwrap_err();

        assert!(matches!(error, DecisionsResponseError::Unreadable(_)));
        assert!(
            std::error::Error::source(&error)
                .is_some_and(|source| source.is::<serde_json::Error>())
        );
    }

    #[rstest]
    #[case::bare("https://api.example.com", "https://api.example.com/v1/systemone")]
    #[case::versioned("https://api.example.com/v1/", "https://api.example.com/v1/systemone")]
    #[case::prefixed("https://example.com/proxy", "https://example.com/proxy/v1/systemone")]
    fn the_url_is_the_path_under_the_unversioned_base(#[case] api_base: &str, #[case] url: &str) {
        assert_eq!(SystemOne.get_complete_url(api_base, "m"), url);
    }

    #[rstest]
    fn the_caller_cannot_override_auth_or_content_type() {
        let key = "<API_KEY>";
        let headers = SystemOne.validate_environment(
            &[
                ("AUTHORIZATION".to_owned(), "theirs".to_owned()),
                ("content-type".to_owned(), "text/plain".to_owned()),
                ("x-trace".to_owned(), "1".to_owned()),
            ],
            Some(key),
        );

        assert_eq!(
            headers,
            [
                ("x-trace".to_owned(), "1".to_owned()),
                ("Authorization".to_owned(), format!("Bearer {key}")),
                ("Content-Type".to_owned(), "application/json".to_owned()),
            ]
        );
    }

    #[rstest]
    #[case::given(Some("given"), Some("given"))]
    #[case::empty_falls_back(Some(""), Some("second"))]
    #[case::missing_falls_back(None, Some("second"))]
    fn the_api_key_falls_back_to_the_first_set_environment_name(
        #[case] api_key: Option<&str>,
        #[case] resolved: Option<&str>,
    ) {
        let secrets = |name: &str| match name {
            "FIRST_KEY" => Some(String::new()),
            "SECOND_KEY" => Some("second".to_owned()),
            _ => None,
        };

        assert_eq!(
            SystemOne.resolve_api_key(api_key, &secrets).as_deref(),
            resolved
        );
    }

    #[rstest]
    #[case::given(Some("key"), None, Some("key"))]
    #[case::placeholder_given(Some(PLACEHOLDER_API_KEY), None, None)]
    #[case::placeholder_in_env(None, Some(PLACEHOLDER_API_KEY), None)]
    #[case::env(None, Some("env"), Some("env"))]
    fn the_placeholder_key_means_no_key(
        #[case] api_key: Option<&str>,
        #[case] env: Option<&'static str>,
        #[case] resolved: Option<&str>,
    ) {
        let secrets = |name: &str| (name == "KEY").then_some(env).flatten().map(str::to_owned);

        assert_eq!(
            resolve_api_key_without_placeholder(api_key, &["KEY"], &secrets).as_deref(),
            resolved
        );
    }

    #[rstest]
    #[case::deployment_on(Some(true), false, true)]
    #[case::deployment_off(Some(false), true, false)]
    #[case::catalog(None, true, true)]
    #[case::neither(None, false, false)]
    fn a_deployment_flag_wins_over_the_catalog(
        #[case] deployment_flag: Option<bool>,
        #[case] in_catalog: bool,
        #[case] supported: bool,
    ) {
        assert_eq!(
            SystemOne.supports_box_questions(deployment_flag, in_catalog, &[]),
            supported
        );
    }

    #[rstest]
    fn remote_images_are_listed_once_in_first_seen_order() {
        let input = messages(json!([
            {"content": [
                {"type": "input_image", "image_url": "https://b.example/x.png"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                {"type": "input_image", "image_url": "HTTP://a.example/y.png"},
                {"type": "input_image", "image_url": "https://b.example/x.png"},
            ]},
        ]));

        assert_eq!(
            remote_image_urls(&input),
            ["https://b.example/x.png", "HTTP://a.example/y.png"]
        );
    }

    #[rstest]
    fn dropping_images_drops_a_message_left_empty() {
        let input = messages(json!([
            {"content": [{"type": "input_image", "image_url": "u"}]},
            {"content": [{"type": "input_text", "text": "t"}, {"type": "input_image", "image_url": "u"}]},
            {"content": "plain"},
        ]));

        assert_eq!(
            with_images_where(&input, |_| false),
            messages(json!([
                {"content": [{"type": "input_text", "text": "t"}]},
                {"content": "plain"},
            ]))
        );
    }

    #[rstest]
    fn json_input_is_found_and_dropped() {
        let input = messages(json!([
            {"content": [{"type": "input_json", "data": {"a": 1}}]},
            {"content": [{"type": "input_text", "text": "t"}]},
        ]));

        assert!(has_json_input(&input));
        assert!(!has_json_input(&without_json_input(&input)));
        assert_eq!(
            without_json_input(&input),
            messages(json!([{"content": [{"type": "input_text", "text": "t"}]}]))
        );
    }

    #[rstest]
    fn inlining_replaces_only_the_fetched_urls() {
        let input = DecisionsIRInput::State {
            state: DecisionsJson::from("s"),
            images: vec![
                DecisionsMedia::Url("https://a.example/x.png".to_owned()),
                DecisionsMedia::Url("https://b.example/y.png".to_owned()),
            ],
        };
        let fetched = HashMap::from([(
            "https://a.example/x.png".to_owned(),
            "data:image/png;base64,AAAA".to_owned(),
        )]);

        assert_eq!(
            input_images(&with_inlined_images(&input, &fetched)),
            [
                InputImage::Url("data:image/png;base64,AAAA"),
                InputImage::Url("https://b.example/y.png"),
            ]
        );
    }

    #[rstest]
    fn prompt_cache_breakpoints_are_removed_from_every_part() {
        let input = messages(json!([{"content": [
            {"type": "input_text", "text": "t", "prompt_cache_breakpoint": {"mode": "explicit"}},
            {"type": "input_image", "image_url": "u", "prompt_cache_breakpoint": {"mode": "explicit"}},
        ]}]));

        assert_eq!(
            without_prompt_cache_breakpoints(&input),
            messages(json!([{"content": [
                {"type": "input_text", "text": "t"},
                {"type": "input_image", "image_url": "u"},
            ]}]))
        );
    }
}
