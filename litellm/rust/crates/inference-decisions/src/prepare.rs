//! Port of `prepare_call`: everything checked and resolved before the provider is called

use std::str::FromStr;
use std::time::Duration;

use litellm_core_utils::{
    decline::Decline, get_llm_provider_logic::get_custom_llm_provider,
    get_provider_specific_headers::get_provider_specific_headers,
};
use litellm_env::Lookup;
use litellm_llms::base_llm::decisions::{
    error::{DecisionsRefusal, RequestFault},
    transformation::{
        BaseDecisionsConfig, UnsupportedDecisionsRequest, has_file_input, has_json_input,
        image_param, input_images, systemone_request_to_ir, with_images_where,
        with_request_images_where, without_file_input, without_json_input,
        without_prompt_cache_breakpoints,
    },
};
use litellm_llms::openai::decisions::transformation::openai_request_to_ir;
use litellm_llms::vertex_ai::common_utils::get_vertex_base_url;
use litellm_llms_types::formats::decisions::{
    DecisionsIRInput, DecisionsIRQuestion, DecisionsIRRequest, DecisionsMedia,
    OpenAIDecisionRequest, OpenAIDecisionRole, SystemOneRequest,
};
use litellm_llms_types::headers::ProviderSpecificHeaders;
use litellm_secret_value::SecretValue;
use serde_json::Value;

use crate::{
    Error,
    credentials::HostCredentials,
    provider::DecisionsProvider,
    refuse,
    types::{CallerFormat, CatalogFacts, DecisionsBody, DecisionsRequest, DeploymentCapabilities},
    validate::{self, unless_dropped},
    vertex::VertexTarget,
};

const DOCUMENTS: &str = "documents";

/// A call that passed every check and knows where it goes
pub(crate) struct PreparedCall {
    pub provider: DecisionsProvider,
    pub config: &'static dyn BaseDecisionsConfig,
    pub format: CallerFormat,
    pub model: String,
    pub requested_model: String,
    pub request: DecisionsIRRequest,
    /// The body before remote images were inlined, when any were
    pub logged_body: Option<Value>,
    pub caller_questions: Vec<DecisionsIRQuestion>,
    pub api_base: String,
    /// The deployment's key, which the host logs
    pub api_key: Option<SecretValue>,
    /// What a credential minted for the call adds to its headers, never logged as the key
    pub auth_headers: Vec<(String, String)>,
    pub vertex: Option<VertexTarget>,
    pub headers: Vec<(String, String)>,
    pub timeout: Option<Duration>,
    pub connect_timeout: Option<Duration>,
    pub drop_params: bool,
    pub pricing: Option<litellm_inference::pricing::PricingIdentity>,
}

impl PreparedCall {
    pub fn provider_name(&self) -> &'static str {
        self.provider.into()
    }

    /// The body the provider is sent
    pub fn provider_body(&self) -> Result<Value, Error> {
        self.config
            .transform_decisions_request(&self.model, &self.request)
            .map_err(|error| self.cannot_serve(error))
    }

    /// The body a host logs in place of one that carries fetched images
    pub fn logged_body(&self) -> Result<Value, Error> {
        self.config
            .logged_request(&self.model, &self.request)
            .map_err(|error| self.cannot_serve(error))
    }

    fn cannot_serve(&self, error: UnsupportedDecisionsRequest) -> Error {
        refuse(DecisionsRefusal::CannotServe {
            provider: self.provider_name().to_owned(),
            reason: error.reason,
        })
    }
}

/// The provider a request goes to and the model it is asked for there. A provider this crate
/// has not ported is declined, so the host can hand the request to Python
pub(crate) fn provider(request: &DecisionsRequest) -> Result<(DecisionsProvider, String), Error> {
    let (provider, model) =
        ported(&request.model, request.custom_llm_provider.as_deref()).map_err(Error::Declined)?;
    if !provider.serves(model, request.catalog.decisions_mode) {
        return Err(Error::Declined(Decline::new("not a decisions model")));
    }
    Ok((provider, model.to_owned()))
}

/// The ported provider `model` goes to and the model it is asked for there, or why it is
/// declined
pub(crate) fn ported<'a>(
    model: &'a str,
    custom_llm_provider: Option<&'a str>,
) -> Result<(DecisionsProvider, &'a str), Decline> {
    let named = get_custom_llm_provider(model, custom_llm_provider)
        .ok_or(Decline::new("decisions provider not resolved"))?;
    let provider = DecisionsProvider::from_str(named.custom_llm_provider)
        .map_err(|_| Decline::new("decisions provider not ported"))?;
    Ok((provider, named.model))
}

pub(crate) async fn prepare(
    request: DecisionsRequest,
    provider: DecisionsProvider,
    upstream_model: String,
    secrets: &(dyn Lookup + Sync),
    host: Option<&dyn HostCredentials>,
) -> Result<PreparedCall, Error> {
    let DecisionsRequest {
        body,
        model: requested_model,
        custom_llm_provider: _,
        api_base,
        api_key,
        extra_headers,
        provider_specific_header,
        timeout,
        connect_timeout,
        caller_drop_params,
        drop_params,
        deployment,
        catalog,
        vertex,
        mut pricing,
    } = request;
    let provider_name: &'static str = provider.into();
    if upstream_model.is_empty() {
        return Err(refuse(DecisionsRefusal::MissingModel));
    }
    let invalid = |fault| refuse(DecisionsRefusal::Invalid(fault));
    let model = provider
        .config(&upstream_model)
        .canonical_model(&upstream_model)
        .map_err(|error| {
            refuse(DecisionsRefusal::Model {
                reason: error.reason,
            })
        })?;
    let headers = with_provider_headers(
        outbound_headers(&extra_headers, drop_params).map_err(invalid)?,
        provider_specific_header.as_ref(),
        provider_name,
    );
    let Caller {
        format,
        config,
        support,
        request: caller_request,
    } = caller(
        body,
        provider.config(&upstream_model),
        &Settings {
            deployment: &deployment,
            catalog: &catalog,
            headers: &headers,
            drop_params,
            caller_drop_params,
        },
    )
    .map_err(invalid)?;
    let vertex = (provider == DecisionsProvider::VertexAi)
        .then(|| VertexTarget::new(&vertex, &catalog.supported_regions, secrets))
        .transpose()?;
    let api_base = match &vertex {
        Some(target) => Some(match api_base.filter(|base| !base.is_empty()) {
            Some(api_base) => api_base,
            None => get_vertex_base_url(&target.location)?,
        }),
        None => api_base,
    };
    if let (Some(target), Some(pricing)) = (&vertex, &mut pricing) {
        pricing.vertex_location = Some(target.location.clone());
    }
    let (api_base, api_key) = config
        .resolve_connection(
            api_base.as_deref(),
            api_key.as_ref().map(SecretValue::expose),
            secrets,
        )
        .map_err(|error| {
            refuse(DecisionsRefusal::Connection {
                reason: error.reason,
            })
        })?;
    let api_base = api_base.ok_or_else(|| {
        refuse(DecisionsRefusal::MissingApiBase {
            message: config.missing_api_base_message(provider_name),
        })
    })?;
    let is_runtime_arn =
        provider == DecisionsProvider::StrandsDecider && api_base.starts_with("arn:");
    if !is_runtime_arn && !is_plain_http_base(&api_base) {
        return Err(match host {
            Some(_) => refuse(DecisionsRefusal::Connection {
                reason: format!("api_base for '{provider_name}' is not a plain http(s) URL"),
            }),
            None => Error::Declined(Decline::new("decisions api_base python reads")),
        });
    }
    let api_key = api_key.map(SecretValue::new);
    let api_key = match (api_key, host) {
        (None, Some(host)) => host.api_key(provider, &api_base).await?,
        (None, None) if config.needs_host_credential(&api_base, secrets) => {
            return Err(Error::Declined(Decline::new(
                "decisions credential minted by python",
            )));
        }
        (api_key, _) => api_key,
    };
    if api_key.is_none() && config.api_key_required() {
        return Err(missing_api_key(config, provider_name));
    }
    let caller_questions = caller_request.questions.clone();
    let provider_request = provider_ir(
        caller_request,
        config,
        &support,
        &headers,
        drop_params,
        provider_name,
        &requested_model,
    )
    .map_err(refuse)?;
    Ok(PreparedCall {
        provider,
        config,
        format,
        model,
        requested_model,
        request: provider_request,
        caller_questions,
        api_base,
        api_key,
        auth_headers: Vec::new(),
        logged_body: None,
        vertex,
        headers,
        timeout,
        connect_timeout,
        drop_params,
        pricing,
    })
}

/// Whether every URL parser reads the same host out of `api_base`. `url` finds one where Python
/// refuses the base, which would send the key to a host the configuration did not name
fn is_plain_http_base(api_base: &str) -> bool {
    let Some((scheme, rest)) = api_base.split_once("://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    ["http", "https"]
        .iter()
        .any(|known| scheme.eq_ignore_ascii_case(known))
        && api_base.bytes().all(|byte| byte.is_ascii_graphic())
        && !authority.is_empty()
        && !authority.contains(['@', '\\'])
        && url::Url::parse(api_base).is_ok()
}

fn missing_api_key(config: &dyn BaseDecisionsConfig, provider: &'static str) -> Error {
    match config.api_key_env().first() {
        Some(environment_variable) => Error::Auth(litellm_auth::Error::MissingApiKey {
            provider,
            environment_variable,
        }),
        None => refuse(DecisionsRefusal::Connection {
            reason: config.missing_api_key_message(provider),
        }),
    }
}

/// The caller's headers. With `drop_params`, a header that is not a valid one is left out
fn outbound_headers(
    headers: &[(String, String)],
    drop_params: bool,
) -> Result<Vec<(String, String)>, RequestFault> {
    headers
        .iter()
        .filter_map(|(name, value)| {
            unless_dropped(validate::header(name, value), drop_params).transpose()
        })
        .collect()
}

/// The caller's headers with the ones the proxy scoped to `provider` over them, as Python merges
/// `{**extra_headers, **forwarded}`
fn with_provider_headers(
    mut headers: Vec<(String, String)>,
    provider_specific_header: Option<&ProviderSpecificHeaders>,
    provider: &str,
) -> Vec<(String, String)> {
    for (name, value) in get_provider_specific_headers(provider_specific_header, provider) {
        let value = match value {
            Value::String(text) => text,
            other => other.to_string(),
        };
        match headers.iter_mut().find(|(existing, _)| *existing == name) {
            Some(header) => header.1 = value,
            None => headers.push((name, value)),
        }
    }
    headers
}

/// What the deployment takes, from its own flags first and the model catalog second
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Support {
    pub box_questions: bool,
    pub audio: bool,
    pub videos: bool,
    pub pdf: bool,
}

impl Support {
    fn resolve(config: &dyn BaseDecisionsConfig, settings: &Settings<'_>) -> Self {
        let Settings {
            deployment,
            catalog,
            headers,
            ..
        } = settings;
        let is_decisions_mode = match &deployment.mode {
            Some(mode) => Some(matches!(mode.as_str(), "decisions" | "evaluation")),
            None => catalog.decisions_mode,
        };
        let media_flag = |flag: Option<bool>| flag.filter(|_| is_decisions_mode != Some(false));
        Self {
            box_questions: config.supports_box_questions(
                deployment.supports_box_questions,
                catalog.supports_box_questions,
                headers,
            ),
            audio: config.supports_audio_input(
                media_flag(deployment.supports_audio_input),
                catalog.supports_audio_input,
            ),
            videos: config.supports_video_input(
                media_flag(deployment.supports_video_input),
                catalog.supports_video_input,
            ),
            pdf: config.supports_pdf_input(
                media_flag(deployment.supports_pdf_input),
                catalog.supports_pdf_input,
            ),
        }
    }
}

/// The caller's request read in its own format, checked, and turned into the IR
struct Caller {
    format: CallerFormat,
    config: &'static dyn BaseDecisionsConfig,
    support: Support,
    request: DecisionsIRRequest,
}

/// What the call's support and checks are read from, beside the body
struct Settings<'a> {
    deployment: &'a DeploymentCapabilities,
    catalog: &'a CatalogFacts,
    headers: &'a [(String, String)],
    drop_params: bool,
    caller_drop_params: bool,
}

fn caller(
    mut body: DecisionsBody,
    provider_config: &'static dyn BaseDecisionsConfig,
    settings: &Settings<'_>,
) -> Result<Caller, RequestFault> {
    let drop_params = settings.drop_params;
    let support = |config| Support::resolve(config, settings);
    let documents = match &mut body {
        DecisionsBody::SystemOne(body) => body.documents.take(),
        DecisionsBody::OpenAi(body) => body.documents.take(),
    };
    let (format, config, support, ir) = match body {
        DecisionsBody::SystemOne(body) => {
            let config = provider_config
                .systemone_config()
                .unwrap_or(provider_config);
            let support = support(config);
            let body = checked_systemone(body, &support, drop_params)?;
            (
                CallerFormat::SystemOne,
                config,
                support,
                systemone_request_to_ir(body),
            )
        }
        DecisionsBody::OpenAi(body) => {
            let config = provider_config;
            let support = support(config);
            let body = checked_openai(body, &support, drop_params)?;
            (
                CallerFormat::OpenAi,
                config,
                support,
                openai_request_to_ir(body),
            )
        }
    };
    let documents = Documents::read(documents, config, &support, drop_params)?;
    let ir = DecisionsIRRequest {
        input: if config.supports_prompt_cache() {
            ir.input
        } else {
            without_prompt_cache_breakpoints(&ir.input)
        },
        documents: documents.pdfs,
        drop_params: settings.caller_drop_params,
        provider_fields: ir
            .provider_fields
            .into_iter()
            .filter(|(name, value)| {
                config.provider_request_fields().contains(&name.as_str()) && !value.is_null()
            })
            .chain(
                documents
                    .provider_field
                    .map(|documents| (DOCUMENTS.to_owned(), documents)),
            )
            .collect(),
        ..ir
    };
    Ok(Caller {
        format,
        config,
        support,
        request: without_malformed_images(ir, drop_params)?,
    })
}

/// The caller's `documents`, as PDFs for a deployment that takes them and as they were sent for a
/// provider that gives the field a meaning of its own
#[derive(Default)]
struct Documents {
    pdfs: Vec<DecisionsMedia>,
    provider_field: Option<Value>,
}

impl Documents {
    fn read(
        sent: Option<Value>,
        config: &dyn BaseDecisionsConfig,
        support: &Support,
        drop_params: bool,
    ) -> Result<Self, RequestFault> {
        let Some(sent) = sent else {
            return Ok(Self::default());
        };
        let is_provider_field = has_documents_of_its_own(config);
        if !support.pdf && drop_params && !is_provider_field {
            return Ok(Self::default());
        }
        match validate::documents(&sent) {
            Ok(pdfs) if support.pdf || !is_provider_field => Ok(Self {
                pdfs,
                provider_field: None,
            }),
            Err(fault) if !is_provider_field => Err(fault),
            _ => Ok(Self {
                pdfs: Vec::new(),
                provider_field: Some(sent),
            }),
        }
    }
}

fn has_documents_of_its_own(config: &dyn BaseDecisionsConfig) -> bool {
    config.provider_request_fields().contains(&DOCUMENTS)
}

/// Whether the route reads `documents` as Python does for a call to `model`: PDFs, or whatever a
/// provider that gives the field its own meaning takes
pub fn reads_documents(
    model: &str,
    custom_llm_provider: Option<&str>,
    documents: Option<&Value>,
) -> bool {
    let is_provider_field = || {
        ported(model, custom_llm_provider)
            .is_ok_and(|(provider, model)| has_documents_of_its_own(provider.config(model)))
    };
    documents.is_none_or(|documents| {
        documents.is_null() || validate::documents(documents).is_ok() || is_provider_field()
    })
}

/// A System One body after its own checks. With `drop_params`, media the deployment does not
/// take and malformed assets are left out instead of refused
fn checked_systemone(
    body: SystemOneRequest,
    support: &Support,
    drop_params: bool,
) -> Result<SystemOneRequest, RequestFault> {
    let assets = body
        .assets
        .into_iter()
        .filter_map(|(reference, asset)| {
            let checked = validate::asset(&reference, &asset).map(|()| (reference, asset));
            unless_dropped(checked, drop_params).transpose()
        })
        .collect::<Result<_, _>>()?;
    let body = SystemOneRequest {
        audio: supported_media(body.audio, support.audio, drop_params),
        videos: supported_media(body.videos, support.videos, drop_params),
        assets,
        ..body
    };
    validate::systemone_request(&body)?;
    Ok(body)
}

/// An OpenAI-format body after its own checks. With `drop_params`, media the deployment does not
/// take is left out instead of refused, and so are the prompt cache settings the API does not list
fn checked_openai(
    body: OpenAIDecisionRequest,
    support: &Support,
    drop_params: bool,
) -> Result<OpenAIDecisionRequest, RequestFault> {
    let body = if drop_params {
        validate::with_known_prompt_cache_settings(body)
    } else {
        body
    };
    let body = OpenAIDecisionRequest {
        audio: supported_media(body.audio, support.audio, drop_params),
        videos: supported_media(body.videos, support.videos, drop_params),
        ..body
    };
    validate::openai_request(&body)?;
    Ok(body)
}

fn supported_media(
    clips: Vec<DecisionsMedia>,
    supported: bool,
    drop_params: bool,
) -> Vec<DecisionsMedia> {
    if drop_params && !supported {
        return Vec::new();
    }
    clips
}

fn without_malformed_images(
    request: DecisionsIRRequest,
    drop_params: bool,
) -> Result<DecisionsIRRequest, RequestFault> {
    let malformed = input_images(&request.input)
        .into_iter()
        .filter(|image| !validate::is_well_formed_image(*image))
        .count();
    if malformed == 0 {
        return Ok(request);
    }
    let well_formed = with_request_images_where(&request, validate::is_well_formed_image);
    if !drop_params || leaves_no_input_or_media(&well_formed) {
        return Err(RequestFault::MalformedImages { count: malformed });
    }
    Ok(well_formed)
}

pub(crate) fn leaves_no_input(input: &DecisionsIRInput) -> bool {
    matches!(input, DecisionsIRInput::Messages(messages) if messages.is_empty())
}

fn leaves_no_input_or_media(request: &DecisionsIRRequest) -> bool {
    leaves_no_input(&request.input)
        && request.audio.is_empty()
        && request.videos.is_empty()
        && request.documents.is_empty()
}

fn has_developer_or_system_message(input: &DecisionsIRInput) -> bool {
    matches!(input, DecisionsIRInput::Messages(messages)
        if messages.iter().any(|message| message.role != OpenAIDecisionRole::User))
}

fn unsupported_params(
    request: &DecisionsIRRequest,
    config: &dyn BaseDecisionsConfig,
    support: &Support,
    headers: &[(String, String)],
) -> Vec<&'static str> {
    let has_box_question = request
        .questions
        .iter()
        .any(|question| matches!(question, DecisionsIRQuestion::Box(_)));
    let refused_image_param = if config.supports_images_in(&request.input, headers) {
        None
    } else {
        image_param(&request.input)
    };
    [
        (
            request.safety_identifier.is_some() && !config.supports_safety_identifier(),
            "safety_identifier",
        ),
        (
            refused_image_param.is_some(),
            refused_image_param.unwrap_or_default(),
        ),
        (
            !request.assets.is_empty() && !config.supports_assets(headers),
            "assets",
        ),
        (has_box_question && !support.box_questions, "box questions"),
        (!request.audio.is_empty() && !support.audio, "audio"),
        (!request.videos.is_empty() && !support.videos, "videos"),
        (!request.documents.is_empty() && !support.pdf, DOCUMENTS),
        (has_file_input(&request.input) && !support.pdf, "input_file"),
        (
            has_developer_or_system_message(&request.input)
                && !config.supports_developer_and_system_messages(),
            "developer and system messages",
        ),
        (
            request.prompt_cache_key.is_some() && !config.supports_prompt_cache(),
            "prompt_cache_key",
        ),
        (
            request.prompt_cache_options.is_some() && !config.supports_prompt_cache(),
            "prompt_cache_options",
        ),
        (
            has_json_input(&request.input) && !config.supports_json_input(),
            "input_json",
        ),
    ]
    .into_iter()
    .filter_map(|(refused, name)| refused.then_some(name))
    .collect()
}

pub(crate) fn supported_input(
    input: &DecisionsIRInput,
    config: &dyn BaseDecisionsConfig,
    headers: &[(String, String)],
    takes_pdf: bool,
) -> DecisionsIRInput {
    let messages = match input {
        DecisionsIRInput::Messages(messages)
            if !config.supports_developer_and_system_messages() =>
        {
            DecisionsIRInput::Messages(
                messages
                    .iter()
                    .filter(|message| message.role == OpenAIDecisionRole::User)
                    .cloned()
                    .collect(),
            )
        }
        _ => input.clone(),
    };
    let supported = if config.supports_json_input() {
        messages
    } else {
        without_json_input(&messages)
    };
    let supported = if takes_pdf {
        supported
    } else {
        without_file_input(&supported)
    };
    if config.supports_images_in(&supported, headers) {
        supported
    } else {
        with_images_where(&supported, |_| false)
    }
}

fn without_refused_safety_identifier(
    request: DecisionsIRRequest,
    config: &dyn BaseDecisionsConfig,
) -> DecisionsIRRequest {
    let takes = |identifier: &String| {
        config.supports_safety_identifier()
            && config
                .safety_identifier_max_length()
                .is_none_or(|most| identifier.chars().count() <= most)
    };
    DecisionsIRRequest {
        safety_identifier: request.safety_identifier.filter(takes),
        ..request
    }
}

fn provider_ir(
    request: DecisionsIRRequest,
    config: &dyn BaseDecisionsConfig,
    support: &Support,
    headers: &[(String, String)],
    drop_params: bool,
    provider: &str,
    model: &str,
) -> Result<DecisionsIRRequest, DecisionsRefusal> {
    let request = if drop_params {
        without_refused_safety_identifier(request, config)
    } else {
        request
    };
    let names = unsupported_params(&request, config, support, headers);
    if names.is_empty() {
        return Ok(request);
    }
    if !drop_params {
        return Err(DecisionsRefusal::UnsupportedParams {
            provider: provider.to_owned(),
            model: model.to_owned(),
            names,
        });
    }
    let supported = DecisionsIRRequest {
        input: supported_input(&request.input, config, headers, support.pdf),
        prompt_cache_key: request
            .prompt_cache_key
            .filter(|_| config.supports_prompt_cache()),
        prompt_cache_options: request
            .prompt_cache_options
            .filter(|_| config.supports_prompt_cache()),
        assets: if config.supports_assets(headers) {
            request.assets
        } else {
            Default::default()
        },
        questions: request
            .questions
            .into_iter()
            .filter(|question| {
                support.box_questions || !matches!(question, DecisionsIRQuestion::Box(_))
            })
            .collect(),
        ..request
    };
    let nothing_left = |missing| DecisionsRefusal::NothingLeftAfterDrop {
        provider: provider.to_owned(),
        model: model.to_owned(),
        names: names.clone(),
        missing,
    };
    if leaves_no_input_or_media(&supported) {
        return Err(nothing_left("input to decide on"));
    }
    if supported.questions.is_empty() {
        return Err(nothing_left("questions to answer"));
    }
    Ok(supported)
}

#[cfg(test)]
mod tests {
    use super::*;

    use litellm_llms::base_llm::decisions::transformation::remote_image_urls;

    use litellm_llms::ErrorDetail;
    use rstest::rstest;
    use serde_json::json;

    use crate::test_support::{openai, prepared, request, systemone};

    const USER_INFO: &str = "user:pw";

    fn refusal(error: Error) -> DecisionsRefusal {
        match error {
            Error::Llm(litellm_llms::Error::InvalidRequest(ErrorDetail::Decisions(refusal))) => {
                refusal
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    fn noul(extra: serde_json::Value) -> DecisionsBody {
        let mut body = json!({
            "model": "judge",
            "state": "s",
            "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
        });
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        systemone(body)
    }

    #[rstest]
    fn with_drop_params_an_invalid_header_is_left_out() {
        let call = prepared(DecisionsRequest {
            extra_headers: vec![
                ("x bad".to_owned(), "1".to_owned()),
                ("x-trace".to_owned(), "7".to_owned()),
            ],
            drop_params: true,
            ..request("hosted_vllm/judge-1", noul(json!({})))
        })
        .unwrap();

        assert_eq!(call.headers, vec![("x-trace".to_owned(), "7".to_owned())]);
    }

    #[rstest]
    #[case::https("https://api.example.com/v1", true)]
    #[case::upper_case_scheme("HTTPS://api.example.com", true)]
    #[case::port_and_query("http://127.0.0.1:8000/v1?x=1", true)]
    #[case::ipv6("http://[::1]:8000", true)]
    #[case::at_sign_in_the_path("https://api.example.com/@cf/run", true)]
    #[case::no_scheme("api.example.com/v1", false)]
    #[case::other_scheme("ftp://api.example.com", false)]
    #[case::credentials(&format!("https://{USER_INFO}@api.example.com"), false)]
    #[case::backslash_in_the_host(r"http://127.0.0.1\.example.com/x", false)]
    #[case::backslash_before_at(r"https://api.example.com\@127.0.0.1", false)]
    #[case::no_host("https:///v1", false)]
    #[case::whitespace("https://api.example.com /v1", false)]
    #[case::control_character("https://api.exa\tmple.com", false)]
    #[case::non_ascii("https://api.ex\u{e4}mple.com", false)]
    #[case::unreadable_port("https://api.example.com:x", false)]
    fn a_base_two_parsers_could_read_apart_is_not_plain(
        #[case] api_base: &str,
        #[case] plain: bool,
    ) {
        assert_eq!(is_plain_http_base(api_base), plain);
    }

    #[rstest]
    #[case::decisions_mode(Some("decisions"), None, true)]
    #[case::evaluation_mode(Some("evaluation"), None, true)]
    #[case::chat_mode(Some("chat"), None, false)]
    #[case::catalog_not_decisions(None, Some(false), false)]
    #[case::catalog_unknown(None, None, true)]
    fn a_deployment_media_flag_counts_only_for_a_decisions_model(
        #[case] mode: Option<&str>,
        #[case] catalog_decisions_mode: Option<bool>,
        #[case] accepted: bool,
    ) {
        let result = prepared(DecisionsRequest {
            deployment: DeploymentCapabilities {
                mode: mode.map(str::to_owned),
                supports_audio_input: Some(true),
                ..DeploymentCapabilities::default()
            },
            catalog: CatalogFacts {
                decisions_mode: catalog_decisions_mode,
                ..CatalogFacts::default()
            },
            ..request(
                "hosted_vllm/judge-1",
                noul(json!({"audio": ["data:audio/wav;base64,AAAA"]})),
            )
        });

        match accepted {
            true => assert_eq!(result.unwrap().request.audio.len(), 1),
            false => assert_eq!(
                refusal(result.err().unwrap()),
                DecisionsRefusal::UnsupportedParams {
                    provider: "hosted_vllm".to_owned(),
                    model: "hosted_vllm/judge-1".to_owned(),
                    names: vec!["audio"],
                }
            ),
        }
    }

    #[rstest]
    fn with_drop_params_media_the_deployment_cannot_take_is_left_out() {
        let call = prepared(DecisionsRequest {
            drop_params: true,
            ..request(
                "hosted_vllm/judge-1",
                noul(json!({
                    "audio": ["data:audio/wav;base64,AAAA"],
                    "videos": ["data:video/mp4;base64,AAAA"],
                })),
            )
        })
        .unwrap();

        assert_eq!(
            (call.request.audio.len(), call.request.videos.len()),
            (0, 0)
        );
    }

    const PDF: &str = "data:application/pdf;base64,JVBERi0=";

    fn messages(part: serde_json::Value, documents: serde_json::Value) -> DecisionsBody {
        openai(json!({
            "model": "judge",
            "input": [{"role": "user", "content": [part]}],
            "questions": [{"type": "predicate", "instructions": "Invoice?"}],
            "documents": documents,
        }))
    }

    #[rstest]
    #[case::documents(json!({"type": "input_text", "text": "a"}), json!([PDF]), vec!["documents"])]
    #[case::input_file(json!({"type": "input_file", "file_data": PDF}), json!(null), vec!["input_file"])]
    #[case::both(json!({"type": "input_file", "file_data": PDF}), json!([PDF]), vec!["documents", "input_file"])]
    fn a_deployment_that_takes_no_pdf_refuses_it_by_name(
        #[case] part: serde_json::Value,
        #[case] documents: serde_json::Value,
        #[case] names: Vec<&'static str>,
    ) {
        let result = prepared(request("openai/gpt-6-luna", messages(part, documents)));

        assert_eq!(
            refusal(result.err().unwrap()),
            DecisionsRefusal::UnsupportedParams {
                provider: "openai".to_owned(),
                model: "openai/gpt-6-luna".to_owned(),
                names,
            }
        );
    }

    #[rstest]
    #[case::deployment_says_yes(Some(true), false, true)]
    #[case::deployment_says_no(Some(false), true, false)]
    #[case::catalog_says_yes(None, true, true)]
    #[case::nobody_says(None, false, false)]
    fn pdf_support_comes_from_the_deployment_then_the_catalog(
        #[case] deployment: Option<bool>,
        #[case] catalog: bool,
        #[case] accepted: bool,
    ) {
        let result = prepared(DecisionsRequest {
            deployment: DeploymentCapabilities {
                supports_pdf_input: deployment,
                ..DeploymentCapabilities::default()
            },
            catalog: CatalogFacts {
                supports_pdf_input: catalog,
                ..CatalogFacts::default()
            },
            ..request("hosted_vllm/judge-1", noul(json!({"documents": [PDF]})))
        });

        assert_eq!(result.is_ok(), accepted);
    }

    #[rstest]
    fn a_dropped_file_leaves_no_input() {
        let result = prepared(DecisionsRequest {
            drop_params: true,
            ..request(
                "openai/gpt-6-luna",
                messages(
                    json!({"type": "input_file", "file_data": PDF}),
                    json!([PDF]),
                ),
            )
        });

        assert!(matches!(
            refusal(result.err().unwrap()),
            DecisionsRefusal::NothingLeftAfterDrop {
                missing: "input to decide on",
                ..
            }
        ));
    }

    #[rstest]
    #[case::pdfs_for_a_deployment_that_takes_them(Some(true), json!([PDF]), 1, None)]
    #[case::none_for_a_deployment_that_takes_them(Some(true), json!([]), 0, None)]
    #[case::its_own_shape(Some(true), json!([{"id": "d1"}]), 0, Some(json!([{"id": "d1"}])))]
    #[case::pdfs_for_one_that_does_not(None, json!([PDF]), 0, Some(json!([PDF])))]
    #[case::none_for_one_that_does_not(None, json!([]), 0, Some(json!([])))]
    #[case::null(None, json!(null), 0, None)]
    fn bivia_documents_are_pdfs_only_for_a_deployment_that_takes_them(
        #[case] supports_pdf_input: Option<bool>,
        #[case] documents: serde_json::Value,
        #[case] pdfs: usize,
        #[case] provider_field: Option<serde_json::Value>,
    ) {
        let call = prepared(DecisionsRequest {
            deployment: DeploymentCapabilities {
                supports_pdf_input,
                ..DeploymentCapabilities::default()
            },
            ..request("bivia/bivia-1", noul(json!({"documents": documents})))
        })
        .unwrap();

        assert_eq!(
            (
                call.request.documents.len(),
                call.request.provider_fields.get("documents")
            ),
            (pdfs, provider_field.as_ref())
        );
    }

    #[rstest]
    #[case::none("gemini/gemini-decision-2", None, true)]
    #[case::null("gemini/gemini-decision-2", Some(json!(null)), true)]
    #[case::pdfs("gemini/gemini-decision-2", Some(json!([PDF])), true)]
    #[case::another_shape("gemini/gemini-decision-2", Some(json!([{"id": "d1"}])), false)]
    #[case::bivia_shape("bivia/bivia-1", Some(json!([{"id": "d1"}])), true)]
    #[case::bivia_shape_through_a_hop("litellm_proxy/judge", Some(json!("d1")), true)]
    #[case::bivia_shape_elsewhere("typesafe/jev-latest", Some(json!("d1")), false)]
    fn documents_of_another_shape_are_read_only_for_a_provider_with_its_own(
        #[case] model: &str,
        #[case] documents: Option<serde_json::Value>,
        #[case] read: bool,
    ) {
        assert_eq!(reads_documents(model, None, documents.as_ref()), read);
    }

    #[rstest]
    #[case::dropped(true, Ok(vec!["https://example.com/a.png".to_owned()]))]
    #[case::refused(false, Err(RequestFault::MalformedImages { count: 1 }))]
    fn a_malformed_image_is_dropped_only_under_drop_params(
        #[case] drop_params: bool,
        #[case] expected: Result<Vec<String>, RequestFault>,
    ) {
        let result = prepared(DecisionsRequest {
            drop_params,
            ..request(
                "hosted_vllm/judge-1",
                noul(json!({"images": ["not an image", "https://example.com/a.png"]})),
            )
        });

        assert_eq!(
            result
                .map(|call| remote_image_urls(&call.request.input))
                .map_err(|error| match refusal(error) {
                    DecisionsRefusal::Invalid(fault) => fault,
                    other => panic!("expected an invalid request, got {other:?}"),
                }),
            expected
        );
    }

    #[rstest]
    #[case::the_longest_key(true, json!({"prompt_cache_key": "é".repeat(64)}), json!({"prompt_cache_key": "é".repeat(64)}))]
    #[case::a_longer_key(true, json!({"prompt_cache_key": "é".repeat(65)}), json!({}))]
    #[case::a_longer_key_sent_as_written(false, json!({"prompt_cache_key": "é".repeat(65)}), json!({"prompt_cache_key": "é".repeat(65)}))]
    #[case::an_unlisted_ttl(true, json!({"prompt_cache_options": {"mode": "explicit", "ttl": "7d"}}), json!({"prompt_cache_options": {"mode": "explicit"}}))]
    #[case::an_unlisted_mode(true, json!({"prompt_cache_options": {"mode": "odd", "ttl": "30m"}}), json!({"prompt_cache_options": {"ttl": "30m"}}))]
    #[case::nothing_listed(true, json!({"prompt_cache_options": {"mode": "odd", "ttl": "7d", "other": 1}}), json!({}))]
    #[case::options_sent_as_written(
        false,
        json!({"prompt_cache_options": {"mode": "odd", "ttl": "7d", "other": 1}}),
        json!({"prompt_cache_options": {"mode": "odd", "ttl": "7d", "other": 1}})
    )]
    #[case::a_breakpoint(
        true,
        json!({"input": [{"role": "user", "content": [{"type": "input_text", "text": "a", "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "7d", "other": 1}}]}]}),
        json!({"input": [{"role": "user", "type": "message", "content": [{"type": "input_text", "text": "a", "prompt_cache_breakpoint": {"mode": "explicit"}}]}]})
    )]
    fn prompt_cache_settings_the_api_does_not_list_are_dropped_only_under_drop_params(
        #[case] drop_params: bool,
        #[case] sent: Value,
        #[case] expected: Value,
    ) {
        let mut body = json!({
            "model": "decider",
            "input": "the ticket",
            "questions": [{"type": "predicate", "instructions": "Is it urgent?"}],
        });
        body.as_object_mut()
            .unwrap()
            .extend(sent.as_object().unwrap().clone());

        let call = prepared(DecisionsRequest {
            drop_params,
            ..request("openai/gpt-decide", openai(body))
        })
        .unwrap();
        let sent = call
            .config
            .transform_decisions_request(&call.model, &call.request)
            .unwrap();

        let cache_settings: serde_json::Map<String, Value> = sent
            .as_object()
            .unwrap()
            .iter()
            .filter(|(name, value)| {
                name.starts_with("prompt_cache") || value.is_array() && *name == "input"
            })
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect();
        assert_eq!(Value::Object(cache_settings), expected);
    }

    #[rstest]
    fn with_drop_params_dropping_every_message_is_refused() {
        let result = prepared(DecisionsRequest {
            drop_params: true,
            ..request(
                "hosted_vllm/judge-1",
                openai(json!({
                    "model": "decider",
                    "input": [{"role": "system", "content": "Be brief"}],
                    "questions": [{"type": "predicate", "instructions": "Is it urgent?"}],
                })),
            )
        });

        assert_eq!(
            refusal(result.err().unwrap()),
            DecisionsRefusal::NothingLeftAfterDrop {
                provider: "hosted_vllm".to_owned(),
                model: "hosted_vllm/judge-1".to_owned(),
                names: vec!["developer and system messages"],
                missing: "input to decide on",
            }
        );
    }
}
