//! The OpenAI Decisions format: the `/v1/decisions` request and response, and the OpenAI
//! provider that receives it as is

use std::collections::{BTreeSet, HashMap};

use serde_json::{Map, Value};

use litellm_env::Lookup;
use litellm_llms_types::formats::decisions::{
    DecisionsIRAnswer, DecisionsIRBoxAnswer, DecisionsIRBoxQuestion, DecisionsIRChoiceAnswer,
    DecisionsIRChoiceOption, DecisionsIRChoiceProbability, DecisionsIRChoiceQuestion,
    DecisionsIRInput, DecisionsIRPredicateAnswer, DecisionsIRPredicateQuestion,
    DecisionsIRQuestion, DecisionsIRRequest, DecisionsIRResponse, DecisionsIRScoreAnswer,
    DecisionsIRScoreLevel, DecisionsIRScoreProbability, DecisionsIRScoreQuestion, DecisionsIRUsage,
    DecisionsJson, DecisionsMedia, OpenAIBoxAnswer, OpenAIBoxQuestion, OpenAIChoiceAnswer,
    OpenAIChoiceOption, OpenAIChoiceProbability, OpenAIChoiceQuestion, OpenAIDecisionAnswer,
    OpenAIDecisionContent, OpenAIDecisionContentPart, OpenAIDecisionInput,
    OpenAIDecisionInputImage, OpenAIDecisionInputMessage, OpenAIDecisionInputText,
    OpenAIDecisionInputTokensDetails, OpenAIDecisionMessageKind, OpenAIDecisionOutputTokensDetails,
    OpenAIDecisionPromptCacheOptions, OpenAIDecisionQuestion, OpenAIDecisionRequest,
    OpenAIDecisionResponse, OpenAIDecisionRole, OpenAIDecisionUsage, OpenAIPredicateAnswer,
    OpenAIPredicateQuestion, OpenAIRefusalAnswer, OpenAIScoreAnswer, OpenAIScoreLevel,
    OpenAIScoreProbability, OpenAIScoreQuestion,
};

use crate::base_llm::decisions::transformation::{
    BaseDecisionsConfig, DecisionsResponseError, HostCredential, UnsupportedDecisionsRequest,
};

const OPENAI_API_BASE: &str = "https://api.openai.com";
const SINGLE_OPTION: &str =
    "OpenAI needs at least 2 choices or levels on every choice or score question";
const NO_MEDIA: &str = "audio/video input is not supported by this Decisions provider";

pub struct OpenAiDecisionsConfig;

pub const OPENAI_DECISIONS_CONFIG: OpenAiDecisionsConfig = OpenAiDecisionsConfig;

impl BaseDecisionsConfig for OpenAiDecisionsConfig {
    fn path(&self) -> &'static str {
        "/v1/decisions"
    }

    fn api_key_env(&self) -> &'static [&'static str] {
        &["OPENAI_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["OPENAI_BASE_URL", "OPENAI_API_BASE"]
    }

    fn supports_safety_identifier(&self) -> bool {
        true
    }

    fn safety_identifier_max_length(&self) -> Option<usize> {
        Some(128)
    }

    fn supports_prompt_cache(&self) -> bool {
        true
    }

    fn supports_developer_and_system_messages(&self) -> bool {
        true
    }

    fn supports_images(&self) -> bool {
        true
    }

    fn supports_json_input(&self) -> bool {
        true
    }

    fn get_default_api_base(&self, _secrets: &dyn Lookup) -> Option<String> {
        Some(OPENAI_API_BASE.to_owned())
    }

    fn host_credential(&self) -> Option<HostCredential> {
        Some(HostCredential::ApiKey)
    }

    fn supports_audio_input(&self, _deployment_flag: Option<bool>, _in_catalog: bool) -> bool {
        false
    }

    fn supports_video_input(&self, _deployment_flag: Option<bool>, _in_catalog: bool) -> bool {
        false
    }

    fn supports_pdf_input(&self, _deployment_flag: Option<bool>, _in_catalog: bool) -> bool {
        false
    }

    fn transform_decisions_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, UnsupportedDecisionsRequest> {
        openai_request_body(self.request_model(model), request)
    }

    fn parse_response(
        &self,
        payload: Value,
        request: &DecisionsIRRequest,
    ) -> Result<DecisionsIRResponse, DecisionsResponseError> {
        openai_response_to_ir(serde_json::from_value(payload)?, request)
    }
}

pub fn openai_input_to_ir(input: OpenAIDecisionInput) -> DecisionsIRInput {
    match input {
        OpenAIDecisionInput::Text(text) => DecisionsIRInput::State {
            state: DecisionsJson::Text(text),
            images: Vec::new(),
        },
        OpenAIDecisionInput::Messages(messages) => DecisionsIRInput::Messages(messages),
    }
}

pub fn openai_request_to_ir(request: OpenAIDecisionRequest) -> DecisionsIRRequest {
    DecisionsIRRequest {
        input: openai_input_to_ir(request.input),
        questions: request.questions.into_iter().map(ir_question).collect(),
        safety_identifier: request.safety_identifier,
        prompt_cache_key: request.prompt_cache_key,
        prompt_cache_options: request.prompt_cache_options.filter(has_any_option),
        assets: Default::default(),
        audio: request.audio,
        videos: request.videos,
        documents: Vec::new(),
        drop_params: false,
        dropped_image_positions: BTreeSet::new(),
        provider_fields: request.extra,
    }
}

/// The OpenAI wire body for `model`, or why OpenAI cannot take the request
pub fn ir_to_openai_request(
    model: &str,
    request: &DecisionsIRRequest,
) -> Result<OpenAIDecisionRequest, UnsupportedDecisionsRequest> {
    if !request.audio.is_empty() || !request.videos.is_empty() {
        return Err(unsupported(NO_MEDIA));
    }
    if request.questions.iter().any(has_one_option) {
        return Err(unsupported(SINGLE_OPTION));
    }
    Ok(OpenAIDecisionRequest {
        model: model.to_owned(),
        input: openai_input(&request.input),
        questions: request.questions.iter().map(openai_question).collect(),
        safety_identifier: request.safety_identifier.clone(),
        prompt_cache_key: request.prompt_cache_key.clone(),
        prompt_cache_options: request.prompt_cache_options.clone(),
        audio: Vec::new(),
        videos: Vec::new(),
        documents: None,
        extra: Map::new(),
    })
}

/// The OpenAI wire body for `model` as JSON, or why OpenAI cannot take the request
pub fn openai_request_body(
    model: &str,
    request: &DecisionsIRRequest,
) -> Result<Value, UnsupportedDecisionsRequest> {
    ir_to_openai_request(model, request).map(openai_request_json)
}

/// An OpenAI wire body as JSON
pub fn openai_request_json(body: OpenAIDecisionRequest) -> Value {
    serde_json::to_value(body).expect("OpenAI Decisions requests serialize")
}

pub fn openai_response_to_ir(
    response: OpenAIDecisionResponse,
    request: &DecisionsIRRequest,
) -> Result<DecisionsIRResponse, DecisionsResponseError> {
    let details = &response.usage.input_tokens_details;
    let usage = DecisionsIRUsage {
        input_tokens: response.usage.input_tokens,
        output_tokens: response.usage.output_tokens,
        cached_tokens: details.cached_tokens,
        cache_write_tokens: details.cache_write_tokens,
        cache_write_tokens_details: details.cache_write_tokens_details.clone(),
        reasoning_tokens: response.usage.output_tokens_details.reasoning_tokens,
        extra: Map::new(),
    };
    let answers = answers_in_question_order(&request.questions, response.answers)?;
    Ok(DecisionsIRResponse {
        model: Some(response.model),
        answers: request
            .questions
            .iter()
            .zip(answers)
            .map(|(question, answer)| ir_answer(question, answer))
            .collect(),
        usage: Some(usage),
        extra: Map::new(),
        reported_cost: None,
    })
}

/// The `/v1/decisions` response, with the provider fields named in `evidence_fields` kept
pub fn ir_to_openai_response(
    response: &DecisionsIRResponse,
    request: &DecisionsIRRequest,
    requested_model: &str,
    evidence_fields: &[&str],
) -> OpenAIDecisionResponse {
    let usage = response.usage.clone().unwrap_or_default();
    OpenAIDecisionResponse {
        model: response
            .model
            .clone()
            .unwrap_or_else(|| requested_model.to_owned()),
        answers: request
            .questions
            .iter()
            .zip(&response.answers)
            .map(|(question, answer)| openai_answer(question, answer))
            .collect(),
        usage: OpenAIDecisionUsage {
            input_tokens: usage.input_tokens,
            input_tokens_details: OpenAIDecisionInputTokensDetails {
                cached_tokens: usage.cached_tokens,
                cache_write_tokens: usage.cache_write_tokens,
                cache_write_tokens_details: usage.cache_write_tokens_details,
            },
            output_tokens: usage.output_tokens,
            output_tokens_details: OpenAIDecisionOutputTokensDetails {
                reasoning_tokens: usage.reasoning_tokens,
            },
            total_tokens: usage.input_tokens.saturating_add(usage.output_tokens),
        },
        extra: response
            .extra
            .iter()
            .filter(|(name, _)| evidence_fields.contains(&name.as_str()))
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect(),
    }
}

fn unsupported(reason: &str) -> UnsupportedDecisionsRequest {
    UnsupportedDecisionsRequest {
        reason: reason.to_owned(),
    }
}

fn has_any_option(options: &OpenAIDecisionPromptCacheOptions) -> bool {
    options.mode.is_some() || options.ttl.is_some() || !options.extra.is_empty()
}

fn ir_question(question: OpenAIDecisionQuestion) -> DecisionsIRQuestion {
    match question {
        OpenAIDecisionQuestion::Predicate(OpenAIPredicateQuestion { name, instructions }) => {
            DecisionsIRQuestion::Predicate(DecisionsIRPredicateQuestion {
                name,
                instructions: Some(DecisionsJson::Text(instructions)),
                criteria: None,
                extra: Map::new(),
            })
        }
        OpenAIDecisionQuestion::Choice(OpenAIChoiceQuestion {
            name,
            instructions,
            choices,
        }) => DecisionsIRQuestion::Choice(DecisionsIRChoiceQuestion {
            name,
            instructions: Some(DecisionsJson::Text(instructions)),
            choices: choices
                .into_iter()
                .map(|option| DecisionsIRChoiceOption {
                    value: option.value,
                    description: option.description.map(DecisionsJson::Text),
                })
                .collect(),
            extra: Map::new(),
        }),
        OpenAIDecisionQuestion::Score(OpenAIScoreQuestion {
            name,
            instructions,
            levels,
        }) => DecisionsIRQuestion::Score(DecisionsIRScoreQuestion {
            name,
            instructions: Some(DecisionsJson::Text(instructions)),
            levels: levels
                .into_iter()
                .map(|level| DecisionsIRScoreLevel {
                    label: DecisionsJson::Text(level.label),
                    description: level.description,
                })
                .collect(),
            extra: Map::new(),
        }),
        OpenAIDecisionQuestion::Box(OpenAIBoxQuestion { name, instructions }) => {
            DecisionsIRQuestion::Box(DecisionsIRBoxQuestion {
                name,
                instructions: DecisionsJson::Text(instructions),
                extra: Map::new(),
            })
        }
    }
}

fn text(value: Option<&DecisionsJson>) -> Option<String> {
    value.map(DecisionsJson::text)
}

fn predicate_instructions(question: &DecisionsIRPredicateQuestion) -> String {
    let criteria = question
        .criteria
        .iter()
        .flatten()
        .filter_map(|(answer, rule)| {
            Some(format!(
                "Answer {} when: {}",
                <&'static str>::from(*answer),
                rule.as_ref()?.text()
            ))
        });
    let instructions = text(question.instructions.as_ref())
        .into_iter()
        .chain(criteria)
        .collect::<Vec<_>>()
        .join("\n\n");
    if instructions.is_empty() {
        return "Is this true of the input?".to_owned();
    }
    instructions
}

fn openai_question(question: &DecisionsIRQuestion) -> OpenAIDecisionQuestion {
    match question {
        DecisionsIRQuestion::Predicate(question) => {
            OpenAIDecisionQuestion::Predicate(OpenAIPredicateQuestion {
                name: question.name.clone(),
                instructions: predicate_instructions(question),
            })
        }
        DecisionsIRQuestion::Choice(question) => {
            OpenAIDecisionQuestion::Choice(OpenAIChoiceQuestion {
                name: question.name.clone(),
                instructions: text(question.instructions.as_ref())
                    .unwrap_or_else(|| "Which choice best fits the input?".to_owned()),
                choices: question
                    .choices
                    .iter()
                    .map(|option| OpenAIChoiceOption {
                        value: option.value.clone(),
                        description: text(option.description.as_ref()),
                    })
                    .collect(),
            })
        }
        DecisionsIRQuestion::Score(question) => {
            OpenAIDecisionQuestion::Score(OpenAIScoreQuestion {
                name: question.name.clone(),
                instructions: text(question.instructions.as_ref())
                    .unwrap_or_else(|| "Which level best fits the input?".to_owned()),
                levels: question
                    .levels
                    .iter()
                    .map(|level| OpenAIScoreLevel {
                        label: level.label.text(),
                        description: level.description.clone(),
                    })
                    .collect(),
            })
        }
        DecisionsIRQuestion::Box(question) => OpenAIDecisionQuestion::Box(OpenAIBoxQuestion {
            name: question.name.clone(),
            instructions: question.instructions.text(),
        }),
    }
}

fn image_url(image: &DecisionsMedia) -> String {
    match image {
        DecisionsMedia::Url(url) => url.clone(),
        DecisionsMedia::Base64(media) => {
            format!("data:{};base64,{}", media.content_type, media.base64)
        }
    }
}

fn openai_input(input: &DecisionsIRInput) -> OpenAIDecisionInput {
    match input {
        DecisionsIRInput::State { state, images } if images.is_empty() => {
            OpenAIDecisionInput::Text(state.text())
        }
        DecisionsIRInput::State { state, images } => {
            let parts = images
                .iter()
                .map(|image| {
                    OpenAIDecisionContentPart::InputImage(OpenAIDecisionInputImage {
                        image_url: image_url(image),
                        detail: None,
                        prompt_cache_breakpoint: None,
                    })
                })
                .chain([OpenAIDecisionContentPart::InputText(
                    OpenAIDecisionInputText {
                        text: state.text(),
                        prompt_cache_breakpoint: None,
                    },
                )])
                .collect();
            OpenAIDecisionInput::Messages(vec![OpenAIDecisionInputMessage {
                role: OpenAIDecisionRole::User,
                kind: OpenAIDecisionMessageKind::Message,
                content: OpenAIDecisionContent::Parts(parts),
            }])
        }
        DecisionsIRInput::Messages(messages) => OpenAIDecisionInput::Messages(messages.clone()),
    }
}

fn has_one_option(question: &DecisionsIRQuestion) -> bool {
    match question {
        DecisionsIRQuestion::Choice(question) => question.choices.len() < 2,
        DecisionsIRQuestion::Score(question) => question.levels.len() < 2,
        _ => false,
    }
}

/// Lines answers up with their questions: by position when the names agree, by name otherwise
fn answers_in_question_order(
    questions: &[DecisionsIRQuestion],
    answers: Vec<OpenAIDecisionAnswer>,
) -> Result<Vec<Option<OpenAIDecisionAnswer>>, DecisionsResponseError> {
    let question_names: Vec<Option<&str>> =
        questions.iter().map(DecisionsIRQuestion::name).collect();
    let answer_names: Vec<Option<String>> = answers.iter().map(answer_name).collect();
    let answer_names: Vec<Option<&str>> = answer_names.iter().map(Option::as_deref).collect();
    if answer_names.len() <= question_names.len()
        && answer_names == question_names[..answer_names.len()]
    {
        let padding = questions.len() - answers.len();
        return Ok(answers
            .into_iter()
            .map(Some)
            .chain(std::iter::repeat_n(None, padding))
            .collect());
    }
    if let Some(unknown) = answer_names
        .iter()
        .find(|name| !question_names.contains(name))
    {
        return Err(DecisionsResponseError::UnaskedAnswer {
            name: unknown.map(str::to_owned),
        });
    }
    let count = |names: &[Option<&str>], name: &Option<&str>| {
        names.iter().filter(|other| *other == name).count()
    };
    if let Some(ambiguous) = answer_names
        .iter()
        .find(|name| count(&answer_names, name) > 1 || count(&question_names, name) > 1)
    {
        return Err(DecisionsResponseError::AmbiguousAnswers {
            name: ambiguous.map(str::to_owned),
        });
    }
    let mut by_name: HashMap<Option<String>, OpenAIDecisionAnswer> = answers
        .into_iter()
        .map(|answer| (answer_name(&answer), answer))
        .collect();
    Ok(question_names
        .iter()
        .map(|name| by_name.remove(&name.map(str::to_owned)))
        .collect())
}

fn answer_name(answer: &OpenAIDecisionAnswer) -> Option<String> {
    match answer {
        OpenAIDecisionAnswer::Predicate(answer) => answer.name.clone(),
        OpenAIDecisionAnswer::Choice(answer) => answer.name.clone(),
        OpenAIDecisionAnswer::Score(answer) => answer.name.clone(),
        OpenAIDecisionAnswer::Box(answer) => answer.name.clone(),
        OpenAIDecisionAnswer::Refusal(answer) => answer.name.clone(),
    }
}

fn level_label(
    question: &DecisionsIRScoreQuestion,
    probability: &OpenAIScoreProbability,
) -> DecisionsJson {
    usize::try_from(probability.value)
        .ok()
        .and_then(|index| question.levels.get(index))
        .map_or_else(
            || DecisionsJson::Text(probability.label.clone()),
            |level| level.label.clone(),
        )
}

fn ir_answer(
    question: &DecisionsIRQuestion,
    answer: Option<OpenAIDecisionAnswer>,
) -> DecisionsIRAnswer {
    match (question, answer) {
        (DecisionsIRQuestion::Predicate(_), Some(OpenAIDecisionAnswer::Predicate(answer))) => {
            DecisionsIRAnswer::Predicate(DecisionsIRPredicateAnswer {
                probability: answer.probability,
                extra: Map::new(),
            })
        }
        (DecisionsIRQuestion::Choice(_), Some(OpenAIDecisionAnswer::Choice(answer))) => {
            DecisionsIRAnswer::Choice(DecisionsIRChoiceAnswer {
                choice: answer.choice,
                confidence: answer.confidence,
                probabilities: answer
                    .probabilities
                    .into_iter()
                    .map(|item| DecisionsIRChoiceProbability {
                        value: item.value,
                        probability: item.probability,
                    })
                    .collect(),
                extra: Map::new(),
            })
        }
        (DecisionsIRQuestion::Score(question), Some(OpenAIDecisionAnswer::Score(answer))) => {
            DecisionsIRAnswer::Score(DecisionsIRScoreAnswer {
                score: answer.score,
                confidence: answer.confidence,
                probabilities: answer
                    .probabilities
                    .iter()
                    .map(|item| DecisionsIRScoreProbability {
                        value: item.value,
                        label: level_label(question, item),
                        probability: item.probability,
                    })
                    .collect(),
                extra: Map::new(),
            })
        }
        (DecisionsIRQuestion::Box(_), Some(OpenAIDecisionAnswer::Box(answer))) => {
            DecisionsIRAnswer::Box(DecisionsIRBoxAnswer {
                region: answer.region,
                confidence: answer.confidence,
                found: answer.found,
                extra: Map::new(),
            })
        }
        _ => DecisionsIRAnswer::Refusal,
    }
}

fn openai_answer(
    question: &DecisionsIRQuestion,
    answer: &DecisionsIRAnswer,
) -> OpenAIDecisionAnswer {
    let name = question.name().map(str::to_owned);
    match (question, answer) {
        (DecisionsIRQuestion::Predicate(_), DecisionsIRAnswer::Predicate(answer)) => {
            OpenAIDecisionAnswer::Predicate(OpenAIPredicateAnswer {
                name,
                probability: answer.probability,
            })
        }
        (DecisionsIRQuestion::Choice(question), DecisionsIRAnswer::Choice(answer)) => {
            let probabilities: HashMap<&str, f64> = answer
                .probabilities
                .iter()
                .map(|item| (item.value.systemone_key(), item.probability))
                .collect();
            OpenAIDecisionAnswer::Choice(OpenAIChoiceAnswer {
                name,
                choice: answer.choice.clone(),
                probabilities: question
                    .choices
                    .iter()
                    .filter_map(|option| {
                        Some(OpenAIChoiceProbability {
                            value: option.value.clone(),
                            probability: *probabilities.get(option.value.systemone_key())?,
                        })
                    })
                    .collect(),
                confidence: answer.confidence,
            })
        }
        (DecisionsIRQuestion::Score(question), DecisionsIRAnswer::Score(answer)) => {
            let probabilities: HashMap<i64, f64> = answer
                .probabilities
                .iter()
                .map(|item| (item.value, item.probability))
                .collect();
            OpenAIDecisionAnswer::Score(OpenAIScoreAnswer {
                name,
                score: answer.score,
                probabilities: question
                    .levels
                    .iter()
                    .enumerate()
                    .filter_map(|(index, level)| {
                        let index = i64::try_from(index).ok()?;
                        Some(OpenAIScoreProbability {
                            value: index,
                            label: level.label.text(),
                            probability: *probabilities.get(&index)?,
                        })
                    })
                    .collect(),
                confidence: answer.confidence,
            })
        }
        (DecisionsIRQuestion::Box(_), DecisionsIRAnswer::Box(answer)) => {
            OpenAIDecisionAnswer::Box(OpenAIBoxAnswer {
                name,
                region: answer.region.clone(),
                confidence: answer.confidence,
                found: answer.found,
            })
        }
        _ => OpenAIDecisionAnswer::Refusal(OpenAIRefusalAnswer { name }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;
    use serde_json::json;

    use crate::base_llm::decisions::transformation::systemone_request_to_ir;

    fn openai(body: Value) -> DecisionsIRRequest {
        openai_request_to_ir(serde_json::from_value(body).unwrap())
    }

    fn systemone(body: Value) -> DecisionsIRRequest {
        systemone_request_to_ir(serde_json::from_value(body).unwrap())
    }

    fn openai_body(request: &DecisionsIRRequest) -> Result<Value, UnsupportedDecisionsRequest> {
        OPENAI_DECISIONS_CONFIG.transform_decisions_request("gpt", request)
    }

    #[rstest]
    fn an_openai_request_is_sent_on_as_the_caller_wrote_it() {
        let body = json!({
            "model": "gpt",
            "input": [{"role": "developer", "type": "message", "content": "Be strict"}],
            "questions": [
                {"type": "predicate", "name": "spam", "instructions": "Spam?"},
                {"type": "choice", "instructions": "Tone?", "choices": [{"value": true, "description": "calm"}, {"value": "angry"}]},
                {"type": "score", "name": "level", "instructions": "How bad?", "levels": [{"label": "low"}, {"label": "high", "description": "very"}]},
                {"type": "box", "instructions": "the mug"},
            ],
            "safety_identifier": "user-1",
            "prompt_cache_key": "k",
            "prompt_cache_options": {"mode": "explicit", "ttl": "30m"},
        });

        assert_eq!(openai_body(&openai(body.clone())).unwrap(), body);
    }

    #[rstest]
    fn empty_prompt_cache_options_are_dropped() {
        let request = openai(json!({
            "model": "gpt",
            "input": "x",
            "questions": [{"type": "predicate", "instructions": "?"}],
            "prompt_cache_options": {},
        }));

        assert_eq!(request.prompt_cache_options, None);
    }

    #[rstest]
    fn a_system_one_request_becomes_openai_questions() {
        let request = systemone(json!({
            "model": "m",
            "state": {"ticket": "refund"},
            "images": [{"content_type": "image/png", "base64": "AAAA"}],
            "questions": {
                "spam": {"type": "noul", "instructions": "Spam?", "criteria": {"true": "ads", "false": null}},
                "bare": {"type": "noul", "criteria": {"false": {"rule": 1}}},
                "tone": {"type": "choice", "criteria": {"calm": {"note": "quiet"}, "angry": null}},
                "level": {"type": "score", "instructions": "How bad?", "criteria": ["low", {"level": "high"}]},
            },
        }));

        assert_eq!(
            openai_body(&request).unwrap(),
            json!({
                "model": "gpt",
                "input": [{"role": "user", "type": "message", "content": [
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                    {"type": "input_text", "text": "{\"ticket\": \"refund\"}"},
                ]}],
                "questions": [
                    {"type": "predicate", "name": "spam", "instructions": "Spam?\n\nAnswer true when: ads"},
                    {"type": "predicate", "name": "bare", "instructions": "Answer false when: {\"rule\": 1}"},
                    {"type": "choice", "name": "tone", "instructions": "Which choice best fits the input?", "choices": [
                        {"value": "calm", "description": "{\"note\": \"quiet\"}"},
                        {"value": "angry"},
                    ]},
                    {"type": "score", "name": "level", "instructions": "How bad?", "levels": [{"label": "low"}, {"label": "{\"level\": \"high\"}"}]},
                ],
            })
        );
    }

    #[rstest]
    #[case::one_choice(json!({"type": "choice", "criteria": {"only": null}}))]
    #[case::one_level(json!({"type": "score", "criteria": ["only"]}))]
    fn a_question_with_one_option_is_refused(#[case] question: Value) {
        let request = systemone(json!({"model": "m", "state": "s", "questions": {"q": question}}));

        assert_eq!(openai_body(&request).unwrap_err().reason, SINGLE_OPTION);
    }

    #[rstest]
    fn audio_is_refused() {
        let request = systemone(json!({
            "model": "m",
            "state": "s",
            "audio": ["data:audio/wav;base64,AAAA"],
            "questions": {"q": {"type": "noul", "instructions": "?"}},
        }));

        assert_eq!(openai_body(&request).unwrap_err().reason, NO_MEDIA);
    }

    fn named(names: &[Option<&str>]) -> DecisionsIRRequest {
        DecisionsIRRequest {
            questions: names
                .iter()
                .map(|name| {
                    DecisionsIRQuestion::Predicate(DecisionsIRPredicateQuestion {
                        name: name.map(str::to_owned),
                        instructions: None,
                        criteria: None,
                        extra: Map::new(),
                    })
                })
                .collect(),
            ..systemone(json!({"model": "m", "state": "s", "questions": {}}))
        }
    }

    fn answers(names: &[Option<&str>]) -> Value {
        json!({
            "model": "gpt",
            "answers": names
                .iter()
                .enumerate()
                .map(|(index, name)| json!({"type": "predicate", "name": name, "probability": index as f64 / 10.0}))
                .collect::<Vec<_>>(),
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        })
    }

    fn probabilities(response: &DecisionsIRResponse) -> Vec<Option<f64>> {
        response
            .answers
            .iter()
            .map(|answer| match answer {
                DecisionsIRAnswer::Predicate(answer) => Some(answer.probability),
                _ => None,
            })
            .collect()
    }

    #[rstest]
    #[case::in_order(&[Some("a"), Some("b")], &[Some("a"), Some("b")], vec![Some(0.0), Some(0.1)])]
    #[case::fewer(&[Some("a"), Some("b")], &[Some("a")], vec![Some(0.0), None])]
    #[case::reordered(&[Some("a"), Some("b")], &[Some("b"), Some("a")], vec![Some(0.1), Some(0.0)])]
    #[case::unnamed_in_order(&[None, None], &[None, None], vec![Some(0.0), Some(0.1)])]
    fn answers_line_up_with_their_questions(
        #[case] questions: &[Option<&str>],
        #[case] answered: &[Option<&str>],
        #[case] read: Vec<Option<f64>>,
    ) {
        let response = OPENAI_DECISIONS_CONFIG
            .parse_response(answers(answered), &named(questions))
            .unwrap();

        assert_eq!(probabilities(&response), read);
    }

    #[rstest]
    #[case::unknown(&[Some("a")], &[Some("z")], DecisionsResponseError::UnaskedAnswer { name: Some("z".to_owned()) })]
    #[case::repeated_answer(&[Some("a"), Some("b")], &[Some("b"), Some("b")], DecisionsResponseError::AmbiguousAnswers { name: Some("b".to_owned()) })]
    #[case::repeated_question(&[Some("a"), Some("a"), Some("b")], &[Some("b"), Some("a")], DecisionsResponseError::AmbiguousAnswers { name: Some("a".to_owned()) })]
    fn answers_that_cannot_be_lined_up_are_refused(
        #[case] questions: &[Option<&str>],
        #[case] answered: &[Option<&str>],
        #[case] expected: DecisionsResponseError,
    ) {
        let error = OPENAI_DECISIONS_CONFIG
            .parse_response(answers(answered), &named(questions))
            .unwrap_err();

        assert_eq!(error.to_string(), expected.to_string());
    }

    #[rstest]
    fn a_system_one_answer_writes_back_in_the_openai_format() {
        let request = systemone(json!({
            "model": "m",
            "state": "s",
            "questions": {
                "ok": {"type": "choice", "criteria": {"yes": null, "no": null}},
                "level": {"type": "score", "criteria": ["low", {"l": "high"}]},
                "gone": {"type": "noul", "instructions": "?"},
            },
        }));
        let response = crate::base_llm::decisions::transformation::parse_systemone_response(
            json!({
                "model": "upstream",
                "answers": {
                    "ok": {"type": "choice", "choice": "no", "confidence": 0.9, "probabilities": {"no": 0.9, "yes": 0.1}},
                    "level": {"type": "score", "score": 1, "confidence": 0.8, "legend": ["L", "H"], "probabilities": {"1": 0.8}},
                },
                "usage": {"input_tokens": 3, "output_tokens": 2, "cached_tokens": 1},
                "citations": ["c"],
                "internal": 1,
            }),
            &request,
        )
        .unwrap();

        assert_eq!(
            serde_json::to_value(ir_to_openai_response(
                &response,
                &request,
                "m",
                &["citations"]
            ))
            .unwrap(),
            json!({
                "model": "upstream",
                "answers": [
                    {"type": "choice", "name": "ok", "choice": "no", "probabilities": [
                        {"value": "yes", "probability": 0.1},
                        {"value": "no", "probability": 0.9},
                    ], "confidence": 0.9},
                    {"type": "score", "name": "level", "score": 1.0, "probabilities": [
                        {"value": 1, "label": "{\"l\": \"high\"}", "probability": 0.8},
                    ], "confidence": 0.8},
                    {"type": "refusal", "name": "gone"},
                ],
                "usage": {
                    "input_tokens": 3,
                    "input_tokens_details": {"cached_tokens": 1, "cache_write_tokens": 0},
                    "output_tokens": 2,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 5,
                },
                "citations": ["c"],
            })
        );
    }

    #[rstest]
    #[case::sum(3, 2, 5)]
    #[case::more_than_a_count_holds(u64::MAX, 1, u64::MAX)]
    fn the_total_adds_the_input_and_output_tokens(
        #[case] input_tokens: u64,
        #[case] output_tokens: u64,
        #[case] total: u64,
    ) {
        let request = systemone(json!({"model": "m", "state": "s", "questions": {}}));
        let response = DecisionsIRResponse {
            usage: Some(DecisionsIRUsage {
                input_tokens,
                output_tokens,
                ..DecisionsIRUsage::default()
            }),
            model: None,
            answers: Vec::new(),
            extra: Map::new(),
            reported_cost: None,
        };

        assert_eq!(
            ir_to_openai_response(&response, &request, "m", &[])
                .usage
                .total_tokens,
            total
        );
    }

    #[rstest]
    #[case::given(Some("https://mine"), None, "https://mine")]
    #[case::base_url_env(None, Some("OPENAI_BASE_URL"), "https://env")]
    #[case::api_base_env(None, Some("OPENAI_API_BASE"), "https://env")]
    #[case::default(None, None, OPENAI_API_BASE)]
    fn the_api_base_follows_openais_environment(
        #[case] api_base: Option<&str>,
        #[case] env_name: Option<&'static str>,
        #[case] resolved: &str,
    ) {
        let secrets = |name: &str| (Some(name) == env_name).then(|| "https://env".to_owned());

        assert_eq!(
            OPENAI_DECISIONS_CONFIG
                .resolve_api_base(api_base, &secrets)
                .as_deref(),
            Some(resolved)
        );
    }

    #[rstest]
    #[case::given(
        Some("https://given"),
        Some("https://base-url"),
        Some("https://api-base"),
        "https://given"
    )]
    #[case::base_url_before_api_base(
        None,
        Some("https://base-url"),
        Some("https://api-base"),
        "https://base-url"
    )]
    #[case::api_base_alone(None, None, Some("https://api-base"), "https://api-base")]
    #[case::default(None, None, None, OPENAI_API_BASE)]
    fn the_api_base_prefers_openai_base_url(
        #[case] api_base: Option<&str>,
        #[case] base_url_env: Option<&'static str>,
        #[case] api_base_env: Option<&'static str>,
        #[case] resolved: &str,
    ) {
        let secrets = |name: &str| {
            match name {
                "OPENAI_BASE_URL" => base_url_env,
                "OPENAI_API_BASE" => api_base_env,
                _ => None,
            }
            .map(str::to_owned)
        };

        assert_eq!(
            OPENAI_DECISIONS_CONFIG
                .resolve_api_base(api_base, &secrets)
                .as_deref(),
            Some(resolved)
        );
    }
}
