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
        BaseDecisionsConfig, has_json_input, image_param, input_images, systemone_request_to_ir,
        with_images_where, with_request_images_where, without_json_input,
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
    provider::DecisionsProvider,
    refuse,
    types::{CatalogFacts, DecisionsBody, DecisionsRequest, DeploymentCapabilities},
    validate::{self, unless_dropped},
    vertex::VertexTarget,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CallerFormat {
    SystemOne,
    OpenAi,
}

/// A call that passed every check and knows where it goes
pub(crate) struct PreparedCall {
    pub provider: DecisionsProvider,
    pub config: &'static dyn BaseDecisionsConfig,
    pub format: CallerFormat,
    pub model: String,
    pub requested_model: String,
    pub request: DecisionsIRRequest,
    pub caller_questions: Vec<DecisionsIRQuestion>,
    pub api_base: String,
    pub api_key: Option<SecretValue>,
    pub vertex: Option<VertexTarget>,
    pub headers: Vec<(String, String)>,
    pub timeout: Option<Duration>,
    pub drop_params: bool,
    pub pricing: Option<litellm_inference::pricing::PricingIdentity>,
}

impl PreparedCall {
    pub fn provider_name(&self) -> &'static str {
        self.provider.into()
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

pub(crate) fn prepare(
    request: DecisionsRequest,
    provider: DecisionsProvider,
    upstream_model: String,
    secrets: &dyn Lookup,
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
    if api_key.is_none() && config.mints_credential(&api_base, secrets) {
        return Err(Error::Declined(Decline::new(
            "decisions credential minted by python",
        )));
    }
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
        api_key: api_key.map(SecretValue::new),
        vertex,
        headers,
        timeout,
        drop_params,
        pricing,
    })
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
    body: DecisionsBody,
    provider_config: &'static dyn BaseDecisionsConfig,
    settings: &Settings<'_>,
) -> Result<Caller, RequestFault> {
    let drop_params = settings.drop_params;
    let support = |config| Support::resolve(config, settings);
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
    let ir = DecisionsIRRequest {
        input: if config.supports_prompt_cache() {
            ir.input
        } else {
            without_prompt_cache_breakpoints(&ir.input)
        },
        drop_params: settings.caller_drop_params,
        provider_fields: ir
            .provider_fields
            .into_iter()
            .filter(|(name, value)| {
                config.provider_request_fields().contains(&name.as_str()) && !value.is_null()
            })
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
        .iter()
        .filter(|image| !validate::is_well_formed_image(image))
        .count();
    if malformed == 0 {
        return Ok(request);
    }
    let well_formed = with_request_images_where(&request, validate::is_well_formed_image);
    if !drop_params || leaves_no_input(&well_formed.input) {
        return Err(RequestFault::MalformedImages { count: malformed });
    }
    Ok(well_formed)
}

pub(crate) fn leaves_no_input(input: &DecisionsIRInput) -> bool {
    matches!(input, DecisionsIRInput::Messages(messages) if messages.is_empty())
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
    if config.supports_images_in(&supported, headers) {
        supported
    } else {
        with_images_where(&supported, |_| false)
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
        input: supported_input(&request.input, config, headers),
        safety_identifier: request
            .safety_identifier
            .filter(|_| config.supports_safety_identifier()),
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
    if leaves_no_input(&supported.input) {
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

    use litellm_llms::ErrorDetail;
    use rstest::rstest;
    use serde_json::json;

    use crate::test_support::{openai, prepared, request, systemone};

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

    #[rstest]
    #[case::dropped(true, Ok(vec![DecisionsMedia::Url("https://example.com/a.png".to_owned())]))]
    #[case::refused(false, Err(RequestFault::MalformedImages { count: 1 }))]
    fn a_malformed_image_is_dropped_only_under_drop_params(
        #[case] drop_params: bool,
        #[case] expected: Result<Vec<DecisionsMedia>, RequestFault>,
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
                .map(|call| input_images(&call.request.input))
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
