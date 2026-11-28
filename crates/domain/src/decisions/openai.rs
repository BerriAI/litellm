//! The OpenAI Decisions format: `input` and a list of 1 to 128 questions of kind `predicate`,
//! `choice`, `score` or `box`, answered by a list in the same order.

use std::collections::BTreeSet;

use serde_json::{Map, Value, json};

use super::ir::{
    BoxGeometry, ChoiceOption, ChoiceProbability, ChoiceValue, Input, IrAnswer, IrQuestion,
    IrRequest, IrResponse, IrUsage, Json, Media, MediaKind, Message, MessageContent, Part,
    ScoreLevel, ScoreProbability, text,
};
use super::systemone::{box_json, nullable_f64, parse_box, parse_media_list};
use super::{
    DecisionsError, UnsupportedRequest, as_array, as_f64, as_i64, as_object, as_str, float_json,
    forbid_unknown, invalid, join, opt_string, optional, required,
};

pub const MAX_QUESTIONS: usize = 128;
const MAX_CHOICES: usize = 255;
const MAX_LEVELS: usize = 10;
const MAX_AUDIO: usize = 4;
const MAX_VIDEOS: usize = 2;
const NO_MEDIA: UnsupportedRequest = UnsupportedRequest {
    reason: "audio/video input is not supported by this Decisions provider",
};
const SINGLE_OPTION: UnsupportedRequest = UnsupportedRequest {
    reason: "OpenAI needs at least 2 choices or levels on every choice or score question",
};

#[derive(Debug, Clone, PartialEq)]
pub enum OpenAiQuestion {
    Predicate {
        name: Option<String>,
        instructions: String,
    },
    Choice {
        name: Option<String>,
        instructions: String,
        choices: Vec<(ChoiceValue, Option<String>)>,
    },
    Score {
        name: Option<String>,
        instructions: String,
        levels: Vec<(String, Option<String>)>,
    },
    Box {
        name: Option<String>,
        instructions: String,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct OpenAiRequest {
    pub input: Input,
    pub questions: Vec<OpenAiQuestion>,
    pub audio: Vec<Media>,
    pub videos: Vec<Media>,
    pub safety_identifier: Option<String>,
}

fn parse_part(value: &Value, path: &str) -> Result<Part, DecisionsError> {
    let map = as_object(value, path)?;
    match as_str(required(map, "type", path)?, &join(path, "type"))? {
        "input_text" => {
            forbid_unknown(map, &["type", "text"], path)?;
            Ok(Part::Text(
                as_str(required(map, "text", path)?, &join(path, "text"))?.to_owned(),
            ))
        }
        "input_image" => {
            forbid_unknown(map, &["type", "image_url", "detail"], path)?;
            Ok(Part::Image {
                url: as_str(required(map, "image_url", path)?, &join(path, "image_url"))?
                    .to_owned(),
                detail: opt_string(map, "detail", path)?,
            })
        }
        _ => Err(invalid(
            &join(path, "type"),
            "must be input_text or input_image",
        )),
    }
}

fn parse_message(value: &Value, path: &str) -> Result<Message, DecisionsError> {
    let map = as_object(value, path)?;
    forbid_unknown(map, &["role", "type", "content"], path)?;
    for (key, expected) in [("role", "user"), ("type", "message")] {
        if let Some(found) = optional(map, key)
            && found.as_str() != Some(expected)
        {
            return Err(invalid(&join(path, key), format!("must be `{expected}`")));
        }
    }
    let content_path = join(path, "content");
    let content = match required(map, "content", path)? {
        Value::String(content) => MessageContent::Text(content.clone()),
        other => MessageContent::Parts(
            as_array(other, &content_path)?
                .iter()
                .enumerate()
                .map(|(index, part)| parse_part(part, &join(&content_path, &index.to_string())))
                .collect::<Result<_, _>>()?,
        ),
    };
    Ok(Message { content })
}

fn parse_input(value: &Value) -> Result<Input, DecisionsError> {
    match value {
        Value::String(state) => Ok(Input::State {
            state: Value::String(state.clone()),
            images: Vec::new(),
        }),
        other => Ok(Input::Messages(
            as_array(other, "input")?
                .iter()
                .enumerate()
                .map(|(index, message)| parse_message(message, &join("input", &index.to_string())))
                .collect::<Result<_, _>>()?,
        )),
    }
}

fn parse_choice(
    value: &Value,
    path: &str,
) -> Result<(ChoiceValue, Option<String>), DecisionsError> {
    let map = as_object(value, path)?;
    forbid_unknown(map, &["value", "description"], path)?;
    let choice = match required(map, "value", path)? {
        Value::String(text) => ChoiceValue::Text(text.clone()),
        Value::Bool(flag) => ChoiceValue::Flag(*flag),
        _ => {
            return Err(invalid(
                &join(path, "value"),
                "must be a string or a boolean",
            ));
        }
    };
    Ok((choice, opt_string(map, "description", path)?))
}

fn parse_level(value: &Value, path: &str) -> Result<(String, Option<String>), DecisionsError> {
    let map = as_object(value, path)?;
    forbid_unknown(map, &["label", "description"], path)?;
    let label = as_str(required(map, "label", path)?, &join(path, "label"))?.to_owned();
    Ok((label, opt_string(map, "description", path)?))
}

fn parse_list<T>(
    map: &Map<String, Value>,
    key: &str,
    path: &str,
    bounds: (usize, usize),
    item: fn(&Value, &str) -> Result<T, DecisionsError>,
) -> Result<Vec<T>, DecisionsError> {
    let list_path = join(path, key);
    let items = as_array(required(map, key, path)?, &list_path)?;
    if items.len() < bounds.0 || items.len() > bounds.1 {
        return Err(invalid(
            &list_path,
            format!("must have {} to {} items", bounds.0, bounds.1),
        ));
    }
    items
        .iter()
        .enumerate()
        .map(|(index, entry)| item(entry, &join(&list_path, &index.to_string())))
        .collect()
}

fn parse_question(value: &Value, path: &str) -> Result<OpenAiQuestion, DecisionsError> {
    let map = as_object(value, path)?;
    let kind = as_str(required(map, "type", path)?, &join(path, "type"))?;
    let name = opt_string(map, "name", path)?;
    let instructions = || -> Result<String, DecisionsError> {
        Ok(as_str(
            required(map, "instructions", path)?,
            &join(path, "instructions"),
        )?
        .to_owned())
    };
    match kind {
        "predicate" => {
            forbid_unknown(map, &["type", "name", "instructions"], path)?;
            Ok(OpenAiQuestion::Predicate {
                name,
                instructions: instructions()?,
            })
        }
        "box" => {
            forbid_unknown(map, &["type", "name", "instructions"], path)?;
            Ok(OpenAiQuestion::Box {
                name,
                instructions: instructions()?,
            })
        }
        "choice" => {
            forbid_unknown(map, &["type", "name", "instructions", "choices"], path)?;
            let choices = parse_list(map, "choices", path, (2, MAX_CHOICES), parse_choice)?;
            let keys: BTreeSet<String> = choices.iter().map(|(value, _)| value.key()).collect();
            if keys.len() != choices.len() {
                return Err(invalid(
                    &join(path, "choices"),
                    "Choice values must be unique, and a boolean cannot share its text with a string choice",
                ));
            }
            Ok(OpenAiQuestion::Choice {
                name,
                instructions: instructions()?,
                choices,
            })
        }
        "score" => {
            forbid_unknown(map, &["type", "name", "instructions", "levels"], path)?;
            Ok(OpenAiQuestion::Score {
                name,
                instructions: instructions()?,
                levels: parse_list(map, "levels", path, (2, MAX_LEVELS), parse_level)?,
            })
        }
        _ => Err(invalid(
            &join(path, "type"),
            "must be predicate, choice, score or box",
        )),
    }
}

/// Reads an OpenAI Decisions request body (without `model`). Keys it does not know are not an error.
pub fn parse(body: &Value) -> Result<OpenAiRequest, DecisionsError> {
    let map = as_object(body, "")?;
    let questions = parse_list(map, "questions", "", (1, MAX_QUESTIONS), parse_question)?;
    Ok(OpenAiRequest {
        input: parse_input(required(map, "input", "")?)?,
        questions,
        audio: parse_media_list(map, "audio", MediaKind::Audio, MAX_AUDIO)?,
        videos: parse_media_list(map, "videos", MediaKind::Video, MAX_VIDEOS)?,
        safety_identifier: opt_string(map, "safety_identifier", "")?,
    })
}

fn question_to_ir(question: &OpenAiQuestion) -> IrQuestion {
    let no_extra = Map::new();
    match question {
        OpenAiQuestion::Predicate { name, instructions } => IrQuestion::Predicate {
            name: name.clone(),
            instructions: Some(Value::String(instructions.clone())),
            criteria: None,
            extra: no_extra,
        },
        OpenAiQuestion::Choice {
            name,
            instructions,
            choices,
        } => IrQuestion::Choice {
            name: name.clone(),
            instructions: Some(Value::String(instructions.clone())),
            choices: choices
                .iter()
                .map(|(value, description)| ChoiceOption {
                    value: value.clone(),
                    description: description.clone().map(Value::String),
                })
                .collect(),
            extra: no_extra,
        },
        OpenAiQuestion::Score {
            name,
            instructions,
            levels,
        } => IrQuestion::Score {
            name: name.clone(),
            instructions: Some(Value::String(instructions.clone())),
            levels: levels
                .iter()
                .map(|(label, description)| ScoreLevel {
                    label: Value::String(label.clone()),
                    description: description.clone(),
                })
                .collect(),
            extra: no_extra,
        },
        OpenAiQuestion::Box { name, instructions } => IrQuestion::Box {
            name: name.clone(),
            instructions: Value::String(instructions.clone()),
            extra: no_extra,
        },
    }
}

pub fn to_ir(request: &OpenAiRequest) -> IrRequest {
    IrRequest {
        input: request.input.clone(),
        questions: request.questions.iter().map(question_to_ir).collect(),
        safety_identifier: request.safety_identifier.clone(),
        assets: std::collections::BTreeMap::new(),
        audio: request.audio.clone(),
        videos: request.videos.clone(),
    }
}

fn named(name: &Option<String>, mut map: Map<String, Value>) -> Value {
    if let Some(name) = name {
        map.insert("name".to_owned(), Value::String(name.clone()));
    }
    Value::Object(map)
}

fn object(entries: Vec<(&str, Value)>) -> Map<String, Value> {
    entries
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value))
        .collect()
}

fn instructions_or(value: &Option<Json>, default: &str) -> Value {
    Value::String(value.as_ref().map_or_else(|| default.to_owned(), text))
}

fn predicate_instructions(instructions: &Option<Json>, rules: &[(bool, Option<Json>)]) -> String {
    let parts = instructions
        .iter()
        .map(text)
        .chain(rules.iter().filter_map(|(answer, rule)| {
            rule.as_ref()
                .map(|rule| format!("Answer {answer} when: {}", text(rule)))
        }))
        .collect::<Vec<_>>()
        .join("\n\n");
    if parts.is_empty() {
        "Is this true of the input?".to_owned()
    } else {
        parts
    }
}

fn question_json(question: &IrQuestion) -> Value {
    match question {
        IrQuestion::Predicate {
            name,
            instructions,
            criteria,
            ..
        } => named(
            name,
            object(vec![
                ("type", json!("predicate")),
                (
                    "instructions",
                    json!(predicate_instructions(
                        instructions,
                        criteria
                            .as_ref()
                            .map_or(&[][..], |criteria| criteria.0.as_slice())
                    )),
                ),
            ]),
        ),
        IrQuestion::Choice {
            name,
            instructions,
            choices,
            ..
        } => named(
            name,
            object(vec![
                ("type", json!("choice")),
                (
                    "instructions",
                    instructions_or(instructions, "Which choice best fits the input?"),
                ),
                (
                    "choices",
                    Value::Array(
                        choices
                            .iter()
                            .map(|option| {
                                Value::Object(object(
                                    [("value", option.value.to_json())]
                                        .into_iter()
                                        .chain(
                                            option
                                                .description
                                                .iter()
                                                .map(|d| ("description", json!(text(d)))),
                                        )
                                        .collect(),
                                ))
                            })
                            .collect(),
                    ),
                ),
            ]),
        ),
        IrQuestion::Score {
            name,
            instructions,
            levels,
            ..
        } => named(
            name,
            object(vec![
                ("type", json!("score")),
                (
                    "instructions",
                    instructions_or(instructions, "Which level best fits the input?"),
                ),
                (
                    "levels",
                    Value::Array(
                        levels
                            .iter()
                            .map(|level| {
                                Value::Object(object(
                                    [("label", json!(text(&level.label)))]
                                        .into_iter()
                                        .chain(
                                            level
                                                .description
                                                .iter()
                                                .map(|d| ("description", json!(d))),
                                        )
                                        .collect(),
                                ))
                            })
                            .collect(),
                    ),
                ),
            ]),
        ),
        IrQuestion::Box {
            name, instructions, ..
        } => named(
            name,
            object(vec![
                ("type", json!("box")),
                ("instructions", json!(text(instructions))),
            ]),
        ),
    }
}

fn image_url(image: &Media) -> String {
    match image {
        Media::Url(url) => url.clone(),
        Media::Base64 {
            content_type,
            base64,
        } => format!("data:{content_type};base64,{base64}"),
    }
}

fn part_json(part: &Part) -> Value {
    match part {
        Part::Text(content) => json!({ "type": "input_text", "text": content }),
        Part::Image { url, detail } => Value::Object(object(
            [("type", json!("input_image")), ("image_url", json!(url))]
                .into_iter()
                .chain(detail.iter().map(|detail| ("detail", json!(detail))))
                .collect(),
        )),
    }
}

fn message_json(content: &MessageContent) -> Value {
    let content = match content {
        MessageContent::Text(content) => json!(content),
        MessageContent::Parts(parts) => Value::Array(parts.iter().map(part_json).collect()),
    };
    json!({ "role": "user", "type": "message", "content": content })
}

fn input_json(input: &Input) -> Value {
    match input {
        Input::State { state, images } if !images.is_empty() => {
            let parts = images
                .iter()
                .map(|image| Part::Image {
                    url: image_url(image),
                    detail: None,
                })
                .chain(std::iter::once(Part::Text(text(state))))
                .collect();
            Value::Array(vec![message_json(&MessageContent::Parts(parts))])
        }
        Input::State { state, .. } => Value::String(text(state)),
        Input::Messages(messages) => Value::Array(
            messages
                .iter()
                .map(|message| message_json(&message.content))
                .collect(),
        ),
    }
}

fn has_single_option(question: &IrQuestion) -> bool {
    match question {
        IrQuestion::Choice { choices, .. } => choices.len() < 2,
        IrQuestion::Score { levels, .. } => levels.len() < 2,
        IrQuestion::Predicate { .. } | IrQuestion::Box { .. } => false,
    }
}

/// The body an OpenAI Decisions provider is sent for `request`, or why it cannot be sent.
pub fn from_ir(model: &str, request: &IrRequest) -> Result<Value, UnsupportedRequest> {
    if !request.audio.is_empty() || !request.videos.is_empty() {
        return Err(NO_MEDIA);
    }
    if request.questions.iter().any(has_single_option) {
        return Err(SINGLE_OPTION);
    }
    let mut body = object(vec![
        ("model", json!(model)),
        ("input", input_json(&request.input)),
        (
            "questions",
            Value::Array(request.questions.iter().map(question_json).collect()),
        ),
    ]);
    if let Some(identifier) = &request.safety_identifier {
        body.insert("safety_identifier".to_owned(), json!(identifier));
    }
    Ok(Value::Object(body))
}

#[derive(Debug, Clone, PartialEq)]
pub enum OpenAiAnswer {
    Predicate {
        name: Option<String>,
        probability: f64,
    },
    Choice {
        name: Option<String>,
        choice: ChoiceValue,
        probabilities: Vec<ChoiceProbability>,
        confidence: f64,
    },
    Score {
        name: Option<String>,
        score: f64,
        probabilities: Vec<ScoreProbability>,
        confidence: f64,
    },
    Box {
        name: Option<String>,
        geometry: BoxGeometry,
        confidence: Option<f64>,
    },
    Refusal {
        name: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct OpenAiUsage {
    pub input_tokens: i64,
    pub cached_tokens: i64,
    pub cache_write_tokens: i64,
    pub output_tokens: i64,
    pub reasoning_tokens: i64,
    pub total_tokens: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OpenAiResponse {
    pub model: String,
    pub answers: Vec<OpenAiAnswer>,
    pub usage: OpenAiUsage,
}

fn nullable_name(map: &Map<String, Value>, path: &str) -> Result<Option<String>, DecisionsError> {
    match required(map, "name", path)? {
        Value::Null => Ok(None),
        other => as_str(other, &join(path, "name")).map(|name| Some(name.to_owned())),
    }
}

fn parse_choice_value(value: &Value, path: &str) -> Result<ChoiceValue, DecisionsError> {
    match value {
        Value::String(text) => Ok(ChoiceValue::Text(text.clone())),
        Value::Bool(flag) => Ok(ChoiceValue::Flag(*flag)),
        _ => Err(invalid(path, "must be a string or a boolean")),
    }
}

fn parse_choice_probability(
    value: &Value,
    path: &str,
) -> Result<ChoiceProbability, DecisionsError> {
    let map = as_object(value, path)?;
    Ok(ChoiceProbability {
        value: parse_choice_value(required(map, "value", path)?, &join(path, "value"))?,
        probability: as_f64(
            required(map, "probability", path)?,
            &join(path, "probability"),
        )?,
    })
}

fn parse_score_probability(value: &Value, path: &str) -> Result<ScoreProbability, DecisionsError> {
    let map = as_object(value, path)?;
    Ok(ScoreProbability {
        value: as_i64(required(map, "value", path)?, &join(path, "value"))?,
        label: Value::String(
            as_str(required(map, "label", path)?, &join(path, "label"))?.to_owned(),
        ),
        probability: as_f64(
            required(map, "probability", path)?,
            &join(path, "probability"),
        )?,
    })
}

fn parse_items<T>(
    map: &Map<String, Value>,
    key: &str,
    path: &str,
    item: fn(&Value, &str) -> Result<T, DecisionsError>,
) -> Result<Vec<T>, DecisionsError> {
    let list_path = join(path, key);
    as_array(required(map, key, path)?, &list_path)?
        .iter()
        .enumerate()
        .map(|(index, entry)| item(entry, &join(&list_path, &index.to_string())))
        .collect()
}

fn parse_answer(value: &Value, path: &str) -> Result<OpenAiAnswer, DecisionsError> {
    let map = as_object(value, path)?;
    let name = nullable_name(map, path)?;
    let number = |key: &str| as_f64(required(map, key, path)?, &join(path, key));
    match as_str(required(map, "type", path)?, &join(path, "type"))? {
        "predicate" => Ok(OpenAiAnswer::Predicate {
            name,
            probability: number("probability")?,
        }),
        "choice" => Ok(OpenAiAnswer::Choice {
            name,
            choice: parse_choice_value(required(map, "choice", path)?, &join(path, "choice"))?,
            probabilities: parse_items(map, "probabilities", path, parse_choice_probability)?,
            confidence: number("confidence")?,
        }),
        "score" => Ok(OpenAiAnswer::Score {
            name,
            score: number("score")?,
            probabilities: parse_items(map, "probabilities", path, parse_score_probability)?,
            confidence: number("confidence")?,
        }),
        "box" => Ok(OpenAiAnswer::Box {
            name,
            geometry: parse_box(required(map, "box", path)?, &join(path, "box"))?,
            confidence: nullable_f64(map, "confidence", path)?,
        }),
        "refusal" => Ok(OpenAiAnswer::Refusal { name }),
        _ => Err(invalid(
            &join(path, "type"),
            "must be predicate, choice, score, box or refusal",
        )),
    }
}

fn parse_usage(value: &Value) -> Result<OpenAiUsage, DecisionsError> {
    let map = as_object(value, "usage")?;
    let count = |key: &str| as_i64(required(map, key, "usage")?, &join("usage", key));
    let detail = |group: &str, key: &str| -> Result<i64, DecisionsError> {
        let path = join("usage", group);
        match optional(map, group) {
            None => Ok(0),
            Some(group) => as_object(group, &path)?
                .get(key)
                .map_or(Ok(0), |value| as_i64(value, &join(&path, key))),
        }
    };
    Ok(OpenAiUsage {
        input_tokens: count("input_tokens")?,
        cached_tokens: detail("input_tokens_details", "cached_tokens")?,
        cache_write_tokens: detail("input_tokens_details", "cache_write_tokens")?,
        output_tokens: count("output_tokens")?,
        reasoning_tokens: detail("output_tokens_details", "reasoning_tokens")?,
        total_tokens: count("total_tokens")?,
    })
}

/// Reads an OpenAI Decisions provider's response.
pub fn parse_response(payload: &Value) -> Result<OpenAiResponse, DecisionsError> {
    let map = as_object(payload, "")?;
    Ok(OpenAiResponse {
        model: as_str(required(map, "model", "")?, "model")?.to_owned(),
        answers: parse_items(map, "answers", "", parse_answer)?,
        usage: parse_usage(required(map, "usage", "")?)?,
    })
}

fn level_label(levels: &[ScoreLevel], probability: &ScoreProbability) -> Json {
    usize::try_from(probability.value)
        .ok()
        .and_then(|index| levels.get(index))
        .map_or_else(|| probability.label.clone(), |level| level.label.clone())
}

fn answer_to_ir(question: &IrQuestion, answer: Option<&OpenAiAnswer>) -> IrAnswer {
    match (question, answer) {
        (IrQuestion::Predicate { .. }, Some(OpenAiAnswer::Predicate { probability, .. })) => {
            IrAnswer::Predicate {
                probability: *probability,
                extra: Map::new(),
            }
        }
        (
            IrQuestion::Choice { .. },
            Some(OpenAiAnswer::Choice {
                choice,
                probabilities,
                confidence,
                ..
            }),
        ) => IrAnswer::Choice {
            choice: choice.clone(),
            confidence: *confidence,
            probabilities: probabilities.clone(),
            extra: Map::new(),
        },
        (
            IrQuestion::Score { levels, .. },
            Some(OpenAiAnswer::Score {
                score,
                probabilities,
                confidence,
                ..
            }),
        ) => IrAnswer::Score {
            score: *score,
            confidence: *confidence,
            probabilities: probabilities
                .iter()
                .map(|item| ScoreProbability {
                    value: item.value,
                    label: level_label(levels, item),
                    probability: item.probability,
                })
                .collect(),
            extra: Map::new(),
        },
        (
            IrQuestion::Box { .. },
            Some(OpenAiAnswer::Box {
                geometry,
                confidence,
                ..
            }),
        ) => IrAnswer::Box {
            geometry: geometry.clone(),
            confidence: *confidence,
            extra: Map::new(),
        },
        _ => IrAnswer::Refusal,
    }
}

/// What an OpenAI Decisions provider answered, per question of `request`, by position. A question
/// with no answer at its position, or with an answer of another kind, is a refusal.
pub fn response_to_ir(response: &OpenAiResponse, request: &IrRequest) -> IrResponse {
    IrResponse {
        model: Some(response.model.clone()),
        answers: request
            .questions
            .iter()
            .enumerate()
            .map(|(index, question)| answer_to_ir(question, response.answers.get(index)))
            .collect(),
        usage: Some(IrUsage {
            input_tokens: response.usage.input_tokens,
            output_tokens: response.usage.output_tokens,
            cached_tokens: response.usage.cached_tokens,
            cache_write_tokens: response.usage.cache_write_tokens,
            reasoning_tokens: response.usage.reasoning_tokens,
            extra: Map::new(),
        }),
        extra: Map::new(),
    }
}

fn choice_answer(
    name: &Option<String>,
    choices: &[ChoiceOption],
    choice: &ChoiceValue,
    confidence: f64,
    probabilities: &[ChoiceProbability],
) -> OpenAiAnswer {
    OpenAiAnswer::Choice {
        name: name.clone(),
        choice: choice.clone(),
        probabilities: choices
            .iter()
            .filter_map(|option| {
                let key = option.value.key();
                probabilities
                    .iter()
                    .rev()
                    .find(|item| item.value.key() == key)
                    .map(|item| ChoiceProbability {
                        value: option.value.clone(),
                        probability: item.probability,
                    })
            })
            .collect(),
        confidence,
    }
}

fn score_answer(
    name: &Option<String>,
    levels: &[ScoreLevel],
    score: f64,
    confidence: f64,
    probabilities: &[ScoreProbability],
) -> OpenAiAnswer {
    OpenAiAnswer::Score {
        name: name.clone(),
        score,
        probabilities: levels
            .iter()
            .enumerate()
            .filter_map(|(index, level)| {
                let value = i64::try_from(index).ok()?;
                let item = probabilities
                    .iter()
                    .rev()
                    .find(|item| item.value == value)?;
                Some(ScoreProbability {
                    value,
                    label: Value::String(text(&level.label)),
                    probability: item.probability,
                })
            })
            .collect(),
        confidence,
    }
}

fn answer_from_ir(question: &IrQuestion, answer: &IrAnswer) -> OpenAiAnswer {
    match (question, answer) {
        (IrQuestion::Predicate { name, .. }, IrAnswer::Predicate { probability, .. }) => {
            OpenAiAnswer::Predicate {
                name: name.clone(),
                probability: *probability,
            }
        }
        (
            IrQuestion::Choice { name, choices, .. },
            IrAnswer::Choice {
                choice,
                confidence,
                probabilities,
                ..
            },
        ) => choice_answer(name, choices, choice, *confidence, probabilities),
        (
            IrQuestion::Score { name, levels, .. },
            IrAnswer::Score {
                score,
                confidence,
                probabilities,
                ..
            },
        ) => score_answer(name, levels, *score, *confidence, probabilities),
        (
            IrQuestion::Box { name, .. },
            IrAnswer::Box {
                geometry,
                confidence,
                ..
            },
        ) => OpenAiAnswer::Box {
            name: name.clone(),
            geometry: geometry.clone(),
            confidence: *confidence,
        },
        (question, _) => OpenAiAnswer::Refusal {
            name: question.name().map(str::to_owned),
        },
    }
}

/// The response an OpenAI Decisions caller gets: one answer per question of `request`, in the
/// caller's order, a refusal where the provider did not answer.
pub fn response_from_ir(
    response: &IrResponse,
    request: &IrRequest,
    requested_model: &str,
) -> Result<OpenAiResponse, DecisionsError> {
    if response.answers.len() != request.questions.len() {
        return Err(DecisionsError::AnswerCount {
            questions: request.questions.len(),
            answers: response.answers.len(),
        });
    }
    let usage = response.usage.clone().unwrap_or_default();
    Ok(OpenAiResponse {
        model: response
            .model
            .clone()
            .unwrap_or_else(|| requested_model.to_owned()),
        answers: request
            .questions
            .iter()
            .zip(&response.answers)
            .map(|(question, answer)| answer_from_ir(question, answer))
            .collect(),
        usage: OpenAiUsage {
            input_tokens: usage.input_tokens,
            cached_tokens: usage.cached_tokens,
            cache_write_tokens: usage.cache_write_tokens,
            output_tokens: usage.output_tokens,
            reasoning_tokens: usage.reasoning_tokens,
            total_tokens: usage.input_tokens + usage.output_tokens,
        },
    })
}

fn answer_json(answer: &OpenAiAnswer) -> Value {
    let name = |name: &Option<String>| name.as_ref().map_or(Value::Null, |name| json!(name));
    match answer {
        OpenAiAnswer::Predicate {
            name: n,
            probability,
        } => {
            json!({ "type": "predicate", "name": name(n), "probability": float_json(*probability) })
        }
        OpenAiAnswer::Choice {
            name: n,
            choice,
            probabilities,
            confidence,
        } => json!({
            "type": "choice",
            "name": name(n),
            "choice": choice.to_json(),
            "probabilities": probabilities.iter().map(|item| {
                json!({ "value": item.value.to_json(), "probability": float_json(item.probability) })
            }).collect::<Vec<_>>(),
            "confidence": float_json(*confidence),
        }),
        OpenAiAnswer::Score {
            name: n,
            score,
            probabilities,
            confidence,
        } => json!({
            "type": "score",
            "name": name(n),
            "score": float_json(*score),
            "probabilities": probabilities.iter().map(|item| {
                json!({ "value": item.value, "label": item.label, "probability": float_json(item.probability) })
            }).collect::<Vec<_>>(),
            "confidence": float_json(*confidence),
        }),
        OpenAiAnswer::Box {
            name: n,
            geometry,
            confidence,
        } => json!({
            "type": "box",
            "name": name(n),
            "box": box_json(geometry),
            "confidence": confidence.map_or(Value::Null, float_json),
        }),
        OpenAiAnswer::Refusal { name: n } => json!({ "type": "refusal", "name": name(n) }),
    }
}

impl OpenAiResponse {
    pub fn to_json(&self) -> Value {
        json!({
            "model": self.model,
            "answers": self.answers.iter().map(answer_json).collect::<Vec<_>>(),
            "usage": {
                "input_tokens": self.usage.input_tokens,
                "input_tokens_details": {
                    "cached_tokens": self.usage.cached_tokens,
                    "cache_write_tokens": self.usage.cache_write_tokens,
                },
                "output_tokens": self.usage.output_tokens,
                "output_tokens_details": { "reasoning_tokens": self.usage.reasoning_tokens },
                "total_tokens": self.usage.total_tokens,
            },
        })
    }
}
