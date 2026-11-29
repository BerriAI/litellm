//! Provider-neutral orchestration for the decisions API.

use std::{sync::Arc, time::Duration};

use litellm_auth::AuthServices;
use litellm_host::interceptors::{Interceptors, RawResponse, RequestContext, WireRequest};
use litellm_llms::{
    base_llm::{
        auth::{AuthScheme, Authenticated, resolve_auth},
        decisions::transformation::BaseDecisionsConfig,
    },
    gemini::decisions::transformation::GEMINI_DECISIONS_CONFIG,
    openai::decisions::transformation::OPENAI_DECISIONS_CONFIG,
};
use litellm_llms_types::formats::decisions::{
    DecisionChoice, DecisionQuestionKind, DecisionScoreLevel, DecisionsIRAnswerKind,
    DecisionsIRInput, DecisionsIRQuestion, DecisionsIRRequest, DecisionsIRResponse,
    DecisionsRequest, SystemOneRequest,
};
use litellm_secrets::source::{SecretSource, Secrets};
use serde_json::{Map, Value, json};

pub use litellm_inference::Error;

/// Executes normalized decisions requests through provider-specific adapters.
#[derive(Clone)]
pub struct DecisionsRoute {
    http: litellm_http::Client,
    auth: Arc<AuthServices>,
    secrets: Arc<dyn SecretSource>,
}

/// One decisions call prepared by the serving route.
pub struct DecisionsCall {
    pub model: String,
    pub custom_llm_provider: Option<String>,
    pub api_key: Option<String>,
    pub api_base: Option<String>,
    pub timeout: Option<Duration>,
    pub request: DecisionsIRRequest,
}

/// The public response shape requested by the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecisionsFormat {
    OpenAi,
    SystemOne,
}

/// Normalizes the OpenAI-style ordered question request.
pub fn normalize_decisions(request: &DecisionsRequest) -> Result<DecisionsIRRequest, Error> {
    validate_extra(&request.extra)?;
    let questions = request
        .questions
        .iter()
        .map(|question| normalize_question(question, None, DecisionsFormat::OpenAi))
        .collect::<Result<Vec<_>, _>>()?;
    if questions.is_empty() {
        return Err(invalid_request("questions", "at least one question"));
    }
    if request
        .audio
        .as_ref()
        .is_some_and(|media| !media.is_empty())
        || request
            .videos
            .as_ref()
            .is_some_and(|media| !media.is_empty())
    {
        return Err(Error::Declined(litellm_core_utils::decline::Decline::new(
            "Rust Decisions does not support audio or video inputs",
        )));
    }
    Ok(DecisionsIRRequest {
        input: DecisionsIRInput::OpenAi(request.input.clone()),
        questions,
        safety_identifier: request.safety_identifier.clone(),
        prompt_cache_key: request.prompt_cache_key.clone(),
        prompt_cache_options: request.prompt_cache_options.clone(),
    })
}

/// Normalizes the systemone state and named question request.
pub fn normalize_systemone(request: &SystemOneRequest) -> Result<DecisionsIRRequest, Error> {
    validate_extra(&request.extra)?;
    if request
        .images
        .as_ref()
        .is_some_and(|media| !media.is_empty())
        || request
            .assets
            .as_ref()
            .is_some_and(|assets| !assets.is_null())
        || request
            .audio
            .as_ref()
            .is_some_and(|media| !media.is_empty())
        || request
            .videos
            .as_ref()
            .is_some_and(|media| !media.is_empty())
    {
        return Err(Error::Declined(litellm_core_utils::decline::Decline::new(
            "Rust Decisions does not support image, audio, or video inputs",
        )));
    }
    let questions = request
        .questions
        .iter()
        .map(|(name, question)| {
            normalize_question(question, Some(name), DecisionsFormat::SystemOne)
        })
        .collect::<Result<Vec<_>, _>>()?;
    if questions.is_empty() {
        return Err(invalid_request("questions", "at least one question"));
    }
    Ok(DecisionsIRRequest {
        input: DecisionsIRInput::SystemOne(request.state.clone()),
        questions,
        safety_identifier: None,
        prompt_cache_key: None,
        prompt_cache_options: None,
    })
}

fn validate_extra(extra: &std::collections::BTreeMap<String, Value>) -> Result<(), Error> {
    extra
        .iter()
        .try_for_each(|(field, value)| match field.as_str() {
            "metadata" | "user" => Ok(()),
            "stream" if value == false => Ok(()),
            "stream" => Err(Error::Declined(litellm_core_utils::decline::Decline::new(
                "Rust Decisions does not support streaming",
            ))),
            _ => Err(invalid_request(
                "unsupported request field",
                "gateway metadata or a supported option",
            )),
        })
}

fn normalize_question(
    value: &Value,
    name: Option<&str>,
    format: DecisionsFormat,
) -> Result<DecisionsIRQuestion, Error> {
    let object = value
        .as_object()
        .ok_or_else(|| invalid_request("question", "an object"))?;
    let kind = match object.get("type").and_then(Value::as_str) {
        Some("predicate" | "noul") => DecisionQuestionKind::Predicate,
        Some("choice") => DecisionQuestionKind::Choice,
        Some("score") => DecisionQuestionKind::Score,
        Some("box") => DecisionQuestionKind::Box,
        _ => {
            return Err(invalid_request(
                "question.type",
                "a supported question type",
            ));
        }
    };
    let question_name = name.map(str::to_owned).or_else(|| {
        object
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_owned)
    });
    let instructions = object.get("instructions").cloned();
    let criteria = object.get("criteria").cloned();
    let choices = match (format, kind) {
        (DecisionsFormat::OpenAi, DecisionQuestionKind::Choice) => object
            .get("choices")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid_request("question.choices", "an array"))?
            .iter()
            .map(|item| {
                let value = item
                    .get("value")
                    .filter(|value| value.is_string() || value.is_boolean())
                    .cloned()
                    .ok_or_else(|| {
                        invalid_request("question.choices.value", "a string or boolean")
                    })?;
                Ok(DecisionChoice {
                    value,
                    description: item.get("description").cloned(),
                })
            })
            .collect::<Result<Vec<_>, Error>>()?,
        (DecisionsFormat::SystemOne, DecisionQuestionKind::Choice) => criteria
            .as_ref()
            .and_then(Value::as_object)
            .ok_or_else(|| invalid_request("question.criteria", "an object"))?
            .iter()
            .map(|(key, description)| DecisionChoice {
                value: Value::String(key.clone()),
                description: Some(description.clone()),
            })
            .collect(),
        _ => Vec::new(),
    };
    let levels = match (format, kind) {
        (DecisionsFormat::OpenAi, DecisionQuestionKind::Score) => object
            .get("levels")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid_request("question.levels", "an array"))?
            .iter()
            .map(|item| {
                Ok(DecisionScoreLevel {
                    label: item
                        .get("label")
                        .cloned()
                        .ok_or_else(|| invalid_request("question.levels.label", "a value"))?,
                    description: item.get("description").cloned(),
                })
            })
            .collect::<Result<Vec<_>, Error>>()?,
        (DecisionsFormat::SystemOne, DecisionQuestionKind::Score) => criteria
            .as_ref()
            .and_then(Value::as_array)
            .ok_or_else(|| invalid_request("question.criteria", "an array"))?
            .iter()
            .cloned()
            .map(|label| DecisionScoreLevel {
                label,
                description: None,
            })
            .collect(),
        _ => Vec::new(),
    };
    if kind == DecisionQuestionKind::Box && instructions.is_none() {
        return Err(invalid_request("question.instructions", "a value"));
    }
    Ok(DecisionsIRQuestion {
        kind,
        name: question_name,
        instructions,
        criteria,
        choices,
        levels,
    })
}

fn invalid_request(subject: &'static str, expected: &'static str) -> Error {
    Error::invalid_request(litellm_llms::ErrorDetail::Expected { subject, expected })
}

/// Renders a normalized response in the caller's request format.
pub fn render_response(
    request: &DecisionsIRRequest,
    response: &DecisionsIRResponse,
    format: DecisionsFormat,
    model: &str,
) -> Value {
    let usage = response.usage.as_ref();
    match format {
        DecisionsFormat::OpenAi => json!({
            "model": model,
            "answers": request.questions.iter().zip(&response.answers).map(|(question, answer)| {
                render_openai_answer(question, &answer.value, answer.name.as_deref())
            }).collect::<Vec<_>>(),
            "usage": {
                "input_tokens": usage.map_or(0, |usage| usage.input_tokens),
                "input_tokens_details": {"cached_tokens": usage.map_or(0, |usage| usage.cached_tokens)},
                "output_tokens": usage.map_or(0, |usage| usage.output_tokens),
                "output_tokens_details": {"reasoning_tokens": usage.map_or(0, |usage| usage.reasoning_tokens)},
                "total_tokens": usage.map_or(0, |usage| usage.input_tokens + usage.output_tokens)
            }
        }),
        DecisionsFormat::SystemOne => {
            let keys = litellm_llms::base_llm::decisions::transformation::question_keys(
                &request.questions,
            );
            let answers = request
                .questions
                .iter()
                .zip(&response.answers)
                .zip(keys)
                .filter_map(|((question, answer), key)| {
                    render_systemone_answer(question, &answer.value).map(|answer| (key, answer))
                })
                .collect::<Map<_, _>>();
            json!({
                "model": model,
                "answers": answers,
                "usage": {
                    "input_tokens": usage.map_or(0, |usage| usage.input_tokens),
                    "output_tokens": usage.map_or(0, |usage| usage.output_tokens)
                }
            })
        }
    }
}

fn render_openai_answer(
    question: &DecisionsIRQuestion,
    answer: &DecisionsIRAnswerKind,
    name: Option<&str>,
) -> Value {
    let mut output = match answer {
        DecisionsIRAnswerKind::Predicate { probability } => {
            json!({"type":"predicate", "probability":probability})
        }
        DecisionsIRAnswerKind::Choice {
            choice,
            confidence,
            probabilities,
        } => json!({
            "type":"choice",
            "choice":choice,
            "confidence":confidence,
            "probabilities":question.choices.iter().filter_map(|option| {
                let key = litellm_llms::base_llm::decisions::transformation::choice_key(&option.value)?;
                Some(json!({"value":option.value, "probability":probabilities.get(&key)?}))
            }).collect::<Vec<_>>()
        }),
        DecisionsIRAnswerKind::Score {
            score,
            confidence,
            probabilities,
            ..
        } => json!({
            "type":"score",
            "score":score,
            "confidence":confidence,
            "probabilities":question.levels.iter().enumerate().filter_map(|(index, level)| {
                Some(json!({"value":index, "label":litellm_llms::base_llm::decisions::transformation::decisions_text(&level.label), "probability":probabilities.get(&index.to_string())?}))
            }).collect::<Vec<_>>()
        }),
        DecisionsIRAnswerKind::Box { value, confidence } => {
            json!({"type":"box", "box":value, "confidence":confidence})
        }
        DecisionsIRAnswerKind::Refusal => json!({"type":"refusal"}),
    };
    if let Some(name) = name {
        output["name"] = Value::String(name.to_owned());
    }
    output
}

fn render_systemone_answer(
    question: &DecisionsIRQuestion,
    answer: &DecisionsIRAnswerKind,
) -> Option<Value> {
    match answer {
        DecisionsIRAnswerKind::Predicate { probability } => {
            Some(json!({"type":"noul", "noul":probability}))
        }
        DecisionsIRAnswerKind::Choice {
            choice,
            confidence,
            probabilities,
        } => Some(json!({
            "type":"choice",
            "choice":litellm_llms::base_llm::decisions::transformation::choice_key(choice).unwrap_or_default(),
            "confidence":confidence,
            "probabilities":probabilities
        })),
        DecisionsIRAnswerKind::Score {
            score,
            confidence,
            legend,
            probabilities,
        } => Some(json!({
            "type":"score",
            "score":score,
            "confidence":confidence,
            "legend":if legend.is_empty() { question.levels.iter().enumerate().map(|(index, level)| (index.to_string(), level.label.clone())).collect::<Map<_, _>>() } else { legend.clone().into_iter().collect() },
            "probabilities":probabilities
        })),
        DecisionsIRAnswerKind::Box { value, confidence } => {
            Some(json!({"type":"box", "box":value, "confidence":confidence}))
        }
        DecisionsIRAnswerKind::Refusal => None,
    }
}

impl DecisionsRoute {
    pub fn new(
        http: litellm_http::Client,
        auth: Arc<AuthServices>,
        secrets: Arc<dyn SecretSource>,
    ) -> Self {
        Self {
            http,
            auth,
            secrets,
        }
    }

    pub async fn execute(
        &self,
        call: DecisionsCall,
        interceptors: &impl Interceptors<Error>,
    ) -> Result<DecisionsIRResponse, Error> {
        let explicit = call
            .custom_llm_provider
            .as_deref()
            .filter(|value| !value.is_empty())
            .map(str::to_owned);
        let provider = explicit
            .or_else(|| {
                call.model
                    .split_once('/')
                    .map(|(provider, _)| provider.to_owned())
            })
            .unwrap_or_else(|| "openai".to_owned());
        let model = call
            .model
            .split_once('/')
            .filter(|(prefix, _)| *prefix == provider)
            .map_or_else(|| call.model.clone(), |(_, model)| model.to_owned());
        let config: &dyn BaseDecisionsConfig = match provider.as_str() {
            "openai" => &OPENAI_DECISIONS_CONFIG,
            "gemini" => &GEMINI_DECISIONS_CONFIG,
            _ => {
                return Err(Error::Declined(litellm_core_utils::decline::Decline::new(
                    "Rust Decisions provider",
                )));
            }
        };
        let secrets = self
            .secrets
            .resolve(config.secret_names(call.api_key.as_deref(), call.api_base.as_deref()))
            .await?;
        execute(self, call, &provider, &model, config, secrets, interceptors).await
    }
}

async fn execute(
    route: &DecisionsRoute,
    call: DecisionsCall,
    provider: &str,
    model: &str,
    config: &dyn BaseDecisionsConfig,
    secrets: Secrets,
    interceptors: &impl Interceptors<Error>,
) -> Result<DecisionsIRResponse, Error> {
    let lookup = |name: &str| secrets.get(name);
    let environment =
        config.validate_environment(call.api_key.as_deref(), call.api_base.as_deref(), &lookup)?;
    let url = config.get_complete_url(call.api_base.as_deref(), &lookup);
    let body = config.transform_decisions_request(model, &call.request)?;
    let context = RequestContext {
        model: model.to_owned(),
        custom_llm_provider: provider.to_owned(),
        optional_params: serde_json::Value::Object(serde_json::Map::new()),
        secret_fields: Vec::new(),
        api_key: match &environment.auth {
            AuthScheme::Credential { secret, .. } => Some(secret.clone()),
            _ => None,
        },
        host_transport: false,
    };
    let authenticated = resolve_auth(&route.auth, environment, &|_| None).await?;
    let wire = interceptors
        .before_provider_request(
            WireRequest {
                url,
                headers: authenticated.headers,
                body,
            },
            context,
        )
        .await?;
    let outbound = litellm_inference::outbound::outbound_request(
        Authenticated {
            headers: wire.headers,
            signer: authenticated.signer,
        },
        &wire.url,
        &wire.body,
        Some(call.timeout.unwrap_or(Duration::from_secs(600))),
    )?;
    let response = litellm_inference::outbound::send(outbound, &route.http).await?;
    let status = response.status().as_u16();
    if !response.status().is_success() {
        let body = response.text().await.map_err(litellm_http::Error::from)?;
        return Err(litellm_http::Error::upstream(status, body).into());
    }
    let body = response.text().await.map_err(litellm_http::Error::from)?;
    let raw = RawResponse::new(body.clone());
    interceptors
        .after_provider_response(raw)
        .await
        .map_err(Error::post_call)?;
    let payload = serde_json::from_str(&body).map_err(|error| {
        Error::invalid_response(litellm_llms::ErrorDetail::invalid(
            "Decisions response JSON",
            error,
        ))
    })?;
    config
        .transform_decisions_response(payload, &call.request, model)
        .map_err(Error::from)
        .map_err(Error::after_send)
}

const PROVIDERS: [&str; 2] = ["openai", "gemini"];

/// Whether the route has a Rust decisions adapter for the deployment's provider.
pub fn serves(model: &str, custom_llm_provider: Option<&str>) -> bool {
    let provider = custom_llm_provider
        .filter(|provider| !provider.is_empty())
        .or_else(|| model.split_once('/').map(|(provider, _)| provider))
        .unwrap_or("openai");
    PROVIDERS.contains(&provider)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::{normalize_decisions, normalize_systemone};
    use litellm_llms_types::formats::decisions::{
        DecisionsIRInput, DecisionsRequest, SystemOneRequest,
    };

    #[rstest]
    #[case::stream_true(
        r#"{"model":"m","input":"x","questions":[{"type":"predicate"}],"stream":true}"#
    )]
    #[case::unsupported_option(
        r#"{"model":"m","input":"x","questions":[{"type":"predicate"}],"max_output_tokens":20}"#
    )]
    fn rejects_unimplemented_decision_options(#[case] body: &str) {
        let request: DecisionsRequest = serde_json::from_str(body).unwrap();

        assert!(normalize_decisions(&request).is_err());
    }

    #[rstest]
    fn allows_gateway_metadata_and_preserves_input_variants() {
        let decisions: DecisionsRequest = serde_json::from_value(json!({
            "model":"m", "input":[{"role":"user","content":"message"}],
            "questions":[{"type":"predicate"}], "metadata":{"trace":"id"}
        }))
        .unwrap();
        assert!(matches!(
            normalize_decisions(&decisions).unwrap().input,
            DecisionsIRInput::OpenAi(_)
        ));

        let systemone: SystemOneRequest = serde_json::from_value(json!({
            "model":"m", "state":["first","second"],
            "questions":{"q":{"type":"noul"}}, "metadata":{"trace":"id"}
        }))
        .unwrap();
        assert!(matches!(
            normalize_systemone(&systemone).unwrap().input,
            DecisionsIRInput::SystemOne(_)
        ));
    }
}
