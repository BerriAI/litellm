//! The SystemOne format: `state` and a map of named questions of kind `noul`, `choice`, `score` or
//! `box`, answered by a map under the same names.

use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

use super::ir::{
    Asset, BoxGeometry, ChoiceOption, ChoiceProbability, ChoiceValue, Criteria, Input, IrAnswer,
    IrQuestion, IrRequest, IrResponse, IrUsage, Json, Media, MediaKind, Message, MessageContent,
    Part, ScoreLevel, ScoreProbability, check_asset_reference, image_media_type, systemone_keys,
    text,
};
use super::{
    DecisionsError, as_array, as_f64, as_i64, as_object, as_str, extras, float_json,
    forbid_unknown, invalid, join, merged, opt_string, opt_text_json, optional, required,
    text_json,
};

const MAX_CHOICES: usize = 255;
const MAX_LEVELS: usize = 10;
const MAX_AUDIO: usize = 4;
const MAX_VIDEOS: usize = 2;

#[derive(Debug, Clone, PartialEq)]
pub enum SystemOneQuestion {
    Noul {
        instructions: Option<Json>,
        criteria: Option<Criteria>,
        extra: Map<String, Value>,
    },
    Choice {
        instructions: Option<Json>,
        criteria: Vec<(String, Option<Json>)>,
        extra: Map<String, Value>,
    },
    Score {
        instructions: Option<Json>,
        criteria: Vec<Json>,
        extra: Map<String, Value>,
    },
    Box {
        instructions: Json,
        extra: Map<String, Value>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct SystemOneRequest {
    pub state: Json,
    pub questions: Vec<(String, SystemOneQuestion)>,
    pub images: Vec<Media>,
    pub assets: BTreeMap<String, Asset>,
    pub audio: Vec<Media>,
    pub videos: Vec<Media>,
}

fn parse_criteria(
    map: &Map<String, Value>,
    path: &str,
) -> Result<Option<Criteria>, DecisionsError> {
    let Some(value) = optional(map, "criteria") else {
        return Ok(None);
    };
    let path = join(path, "criteria");
    let rules = as_object(value, &path)?;
    forbid_unknown(rules, &["true", "false"], &path)?;
    let read = |key: &str, flag: bool| -> Result<Option<(bool, Option<Json>)>, DecisionsError> {
        rules
            .get(key)
            .map(|rule| optional_rule(rule, &join(&path, key)).map(|rule| (flag, rule)))
            .transpose()
    };
    let entries = [read("true", true)?, read("false", false)?];
    Ok(Some(Criteria(entries.into_iter().flatten().collect())))
}

fn optional_rule(value: &Value, path: &str) -> Result<Option<Json>, DecisionsError> {
    if value.is_null() {
        return Ok(None);
    }
    text_json(value, path).map(Some)
}

fn parse_choice_criteria(
    map: &Map<String, Value>,
    path: &str,
) -> Result<Vec<(String, Option<Json>)>, DecisionsError> {
    let rules = as_object(required(map, "criteria", path)?, &join(path, "criteria"))?;
    let path = join(path, "criteria");
    if rules.is_empty() || rules.len() > MAX_CHOICES {
        return Err(invalid(&path, "must have 1 to 255 choices"));
    }
    rules
        .iter()
        .map(|(label, rule)| Ok((label.clone(), optional_rule(rule, &join(&path, label))?)))
        .collect()
}

fn parse_score_criteria(map: &Map<String, Value>, path: &str) -> Result<Vec<Json>, DecisionsError> {
    let levels = as_array(required(map, "criteria", path)?, &join(path, "criteria"))?;
    let path = join(path, "criteria");
    if levels.is_empty() || levels.len() > MAX_LEVELS {
        return Err(invalid(&path, "must have 1 to 10 levels"));
    }
    levels
        .iter()
        .enumerate()
        .map(|(index, level)| text_json(level, &join(&path, &index.to_string())))
        .collect()
}

fn parse_question(value: &Value, path: &str) -> Result<SystemOneQuestion, DecisionsError> {
    let map = as_object(value, path)?;
    let kind = as_str(required(map, "type", path)?, &join(path, "type"))?;
    let known = ["type", "instructions", "criteria"];
    let extra = extras(map, &known);
    match kind {
        "noul" => {
            let instructions = opt_text_json(map, "instructions", path)?;
            let criteria = parse_criteria(map, path)?;
            if instructions.is_none() && criteria.is_none() {
                return Err(invalid(
                    path,
                    "A noul question requires instructions or criteria",
                ));
            }
            Ok(SystemOneQuestion::Noul {
                instructions,
                criteria,
                extra,
            })
        }
        "choice" => Ok(SystemOneQuestion::Choice {
            instructions: opt_text_json(map, "instructions", path)?,
            criteria: parse_choice_criteria(map, path)?,
            extra,
        }),
        "score" => Ok(SystemOneQuestion::Score {
            instructions: opt_text_json(map, "instructions", path)?,
            criteria: parse_score_criteria(map, path)?,
            extra,
        }),
        "box" => Ok(SystemOneQuestion::Box {
            instructions: text_json(
                required(map, "instructions", path)?,
                &join(path, "instructions"),
            )?,
            extra,
        }),
        _ => Err(invalid(
            &join(path, "type"),
            "must be noul, choice, score or box",
        )),
    }
}

fn parse_questions(
    map: &Map<String, Value>,
) -> Result<Vec<(String, SystemOneQuestion)>, DecisionsError> {
    let questions = as_object(required(map, "questions", "")?, "questions")?;
    if questions.is_empty() {
        return Err(invalid("questions", "must have at least one question"));
    }
    questions
        .iter()
        .map(|(name, question)| {
            let path = join("questions", name);
            if name.is_empty() {
                return Err(invalid("questions", "a question name must not be empty"));
            }
            Ok((name.clone(), parse_question(question, &path)?))
        })
        .collect()
}

pub(super) fn parse_media_list(
    map: &Map<String, Value>,
    key: &str,
    kind: MediaKind,
    max: usize,
) -> Result<Vec<Media>, DecisionsError> {
    let Some(value) = optional(map, key) else {
        return Ok(Vec::new());
    };
    let items = as_array(value, key)?;
    if items.len() > max {
        return Err(invalid(key, format!("must have at most {max} items")));
    }
    items
        .iter()
        .enumerate()
        .map(|(index, item)| Media::parse(item, &join(key, &index.to_string()), kind))
        .collect()
}

fn parse_assets(map: &Map<String, Value>) -> Result<BTreeMap<String, Asset>, DecisionsError> {
    let Some(value) = optional(map, "assets") else {
        return Ok(BTreeMap::new());
    };
    as_object(value, "assets")?
        .iter()
        .map(|(reference, asset)| {
            let path = join("assets", reference);
            check_asset_reference(reference, &path)?;
            Ok((reference.clone(), Asset::parse(asset, &path)?))
        })
        .collect()
}

/// Reads a SystemOne request body (without `model`). Keys it does not know are not an error.
pub fn parse(body: &Value) -> Result<SystemOneRequest, DecisionsError> {
    let map = as_object(body, "")?;
    Ok(SystemOneRequest {
        state: text_json(required(map, "state", "")?, "state")?,
        questions: parse_questions(map)?,
        images: parse_media_list(map, "images", MediaKind::Image, usize::MAX)?,
        assets: parse_assets(map)?,
        audio: parse_media_list(map, "audio", MediaKind::Audio, MAX_AUDIO)?,
        videos: parse_media_list(map, "videos", MediaKind::Video, MAX_VIDEOS)?,
    })
}

fn question_to_ir(name: &str, question: &SystemOneQuestion) -> IrQuestion {
    let name = Some(name.to_owned());
    match question {
        SystemOneQuestion::Noul {
            instructions,
            criteria,
            extra,
        } => IrQuestion::Predicate {
            name,
            instructions: instructions.clone(),
            criteria: criteria.clone(),
            extra: extra.clone(),
        },
        SystemOneQuestion::Choice {
            instructions,
            criteria,
            extra,
        } => IrQuestion::Choice {
            name,
            instructions: instructions.clone(),
            choices: criteria
                .iter()
                .map(|(label, description)| ChoiceOption {
                    value: ChoiceValue::Text(label.clone()),
                    description: description.clone(),
                })
                .collect(),
            extra: extra.clone(),
        },
        SystemOneQuestion::Score {
            instructions,
            criteria,
            extra,
        } => IrQuestion::Score {
            name,
            instructions: instructions.clone(),
            levels: criteria
                .iter()
                .map(|label| ScoreLevel {
                    label: label.clone(),
                    description: None,
                })
                .collect(),
            extra: extra.clone(),
        },
        SystemOneQuestion::Box {
            instructions,
            extra,
        } => IrQuestion::Box {
            name,
            instructions: instructions.clone(),
            extra: extra.clone(),
        },
    }
}

pub fn to_ir(request: &SystemOneRequest) -> IrRequest {
    IrRequest {
        input: Input::State {
            state: request.state.clone(),
            images: request.images.clone(),
        },
        questions: request
            .questions
            .iter()
            .map(|(name, question)| question_to_ir(name, question))
            .collect(),
        safety_identifier: None,
        assets: request.assets.clone(),
        audio: request.audio.clone(),
        videos: request.videos.clone(),
    }
}

fn message_texts(message: &Message) -> Vec<&str> {
    match &message.content {
        MessageContent::Text(content) => vec![content.as_str()],
        MessageContent::Parts(parts) => parts
            .iter()
            .filter_map(|part| match part {
                Part::Text(content) => Some(content.as_str()),
                Part::Image { .. } => None,
            })
            .collect(),
    }
}

fn state_of(input: &Input) -> Json {
    match input {
        Input::State { state, .. } => state.clone(),
        Input::Messages(messages) => Value::String(
            messages
                .iter()
                .flat_map(message_texts)
                .collect::<Vec<_>>()
                .join("\n\n"),
        ),
    }
}

pub(super) fn input_images(input: &Input) -> Vec<Media> {
    match input {
        Input::State { images, .. } => images.clone(),
        Input::Messages(messages) => messages
            .iter()
            .filter_map(|message| match &message.content {
                MessageContent::Text(_) => None,
                MessageContent::Parts(parts) => Some(parts),
            })
            .flatten()
            .filter_map(|part| match part {
                Part::Image { url, .. } => Some(Media::Url(url.clone())),
                Part::Text(_) => None,
            })
            .collect(),
    }
}

fn image_json(image: &Media) -> Value {
    let Some(media) = image_media_type(image) else {
        return image.clip_json();
    };
    match image {
        Media::Base64 { base64, .. } => json!({ "content_type": media, "base64": base64 }),
        Media::Url(url) => {
            let payload = url.split_once(',').map_or("", |(_, payload)| payload);
            Value::String(format!("data:{media};base64,{payload}"))
        }
    }
}

fn level_criterion(level: &ScoreLevel) -> Json {
    match &level.description {
        None => level.label.clone(),
        Some(description) => Value::String(format!("{}: {description}", text(&level.label))),
    }
}

fn optional_entry(key: &str, value: &Option<Json>) -> Vec<(String, Value)> {
    value
        .iter()
        .map(|value| (key.to_owned(), value.clone()))
        .collect()
}

fn criteria_json(criteria: &Criteria) -> Value {
    Value::Object(
        criteria
            .0
            .iter()
            .map(|(flag, rule)| (flag.to_string(), rule.clone().unwrap_or(Value::Null)))
            .collect(),
    )
}

fn question_json(question: &IrQuestion) -> Value {
    let (kind, mut entries, extra) = match question {
        IrQuestion::Predicate {
            instructions,
            criteria,
            extra,
            ..
        } => (
            "noul",
            [
                optional_entry("instructions", instructions),
                criteria
                    .iter()
                    .map(|criteria| ("criteria".to_owned(), criteria_json(criteria)))
                    .collect(),
            ]
            .concat(),
            extra,
        ),
        IrQuestion::Choice {
            instructions,
            choices,
            extra,
            ..
        } => (
            "choice",
            [
                optional_entry("instructions", instructions),
                vec![(
                    "criteria".to_owned(),
                    Value::Object(
                        choices
                            .iter()
                            .map(|option| {
                                (
                                    option.value.key(),
                                    option.description.clone().unwrap_or(Value::Null),
                                )
                            })
                            .collect(),
                    ),
                )],
            ]
            .concat(),
            extra,
        ),
        IrQuestion::Score {
            instructions,
            levels,
            extra,
            ..
        } => (
            "score",
            [
                optional_entry("instructions", instructions),
                vec![(
                    "criteria".to_owned(),
                    Value::Array(levels.iter().map(level_criterion).collect()),
                )],
            ]
            .concat(),
            extra,
        ),
        IrQuestion::Box {
            instructions,
            extra,
            ..
        } => (
            "box",
            vec![("instructions".to_owned(), instructions.clone())],
            extra,
        ),
    };
    entries.insert(0, ("type".to_owned(), Value::String(kind.to_owned())));
    let mut map: Map<String, Value> = entries.into_iter().collect();
    map.extend(
        extra
            .iter()
            .map(|(key, value)| (key.clone(), value.clone())),
    );
    Value::Object(map)
}

/// The body a SystemOne provider is sent for `request`.
pub fn from_ir(model: &str, request: &IrRequest) -> Value {
    let mut body = Map::new();
    body.insert("model".to_owned(), Value::String(model.to_owned()));
    body.insert("state".to_owned(), state_of(&request.input));
    for (key, clips) in [("audio", &request.audio), ("videos", &request.videos)] {
        if !clips.is_empty() {
            body.insert(
                key.to_owned(),
                Value::Array(clips.iter().map(Media::clip_json).collect()),
            );
        }
    }
    body.insert(
        "questions".to_owned(),
        Value::Object(
            systemone_keys(&request.questions)
                .into_iter()
                .zip(request.questions.iter().map(question_json))
                .collect(),
        ),
    );
    let images = input_images(&request.input);
    if !images.is_empty() {
        body.insert(
            "images".to_owned(),
            Value::Array(images.iter().map(image_json).collect()),
        );
    }
    if !request.assets.is_empty() {
        body.insert(
            "assets".to_owned(),
            Value::Object(
                request
                    .assets
                    .iter()
                    .map(|(reference, asset)| (reference.clone(), asset.to_json()))
                    .collect(),
            ),
        );
    }
    Value::Object(body)
}

#[derive(Debug, Clone, PartialEq)]
pub enum SystemOneAnswer {
    Noul {
        noul: f64,
        extra: Map<String, Value>,
    },
    Choice {
        choice: String,
        confidence: f64,
        probabilities: BTreeMap<String, f64>,
        extra: Map<String, Value>,
    },
    Score {
        score: f64,
        confidence: f64,
        legend: BTreeMap<String, Json>,
        probabilities: BTreeMap<String, f64>,
        extra: Map<String, Value>,
    },
    Box {
        geometry: BoxGeometry,
        confidence: Option<f64>,
        extra: Map<String, Value>,
    },
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct SystemOneUsage {
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cached_tokens: i64,
    pub cache_write_tokens: i64,
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SystemOneResponse {
    pub model: Option<String>,
    pub answers: BTreeMap<String, SystemOneAnswer>,
    pub usage: Option<SystemOneUsage>,
    pub extra: Map<String, Value>,
}

pub(super) fn parse_box(value: &Value, path: &str) -> Result<BoxGeometry, DecisionsError> {
    let map = as_object(value, path)?;
    let side = |key: &str| as_f64(required(map, key, path)?, &join(path, key));
    Ok(BoxGeometry {
        top: side("top")?,
        bottom: side("bottom")?,
        left: side("left")?,
        right: side("right")?,
        extra: extras(map, &["top", "bottom", "left", "right"]),
    })
}

pub(super) fn box_json(geometry: &BoxGeometry) -> Value {
    Value::Object(merged(
        &geometry.extra,
        vec![
            ("top", float_json(geometry.top)),
            ("bottom", float_json(geometry.bottom)),
            ("left", float_json(geometry.left)),
            ("right", float_json(geometry.right)),
        ],
    ))
}

fn float_map(value: &Value, path: &str) -> Result<BTreeMap<String, f64>, DecisionsError> {
    as_object(value, path)?
        .iter()
        .map(|(key, item)| Ok((key.clone(), as_f64(item, &join(path, key))?)))
        .collect()
}

fn parse_legend(value: &Value, path: &str) -> Result<BTreeMap<String, Json>, DecisionsError> {
    match value {
        Value::Array(labels) => labels
            .iter()
            .enumerate()
            .map(|(index, label)| {
                let key = index.to_string();
                as_str(label, &join(path, &key)).map(|label| (key, Value::String(label.to_owned())))
            })
            .collect(),
        other => as_object(other, path)?
            .iter()
            .map(|(key, label)| Ok((key.clone(), text_json(label, &join(path, key))?)))
            .collect(),
    }
}

fn parse_answer(value: &Value, path: &str) -> Result<SystemOneAnswer, DecisionsError> {
    let map = as_object(value, path)?;
    let kind = as_str(required(map, "type", path)?, &join(path, "type"))?;
    let number = |key: &str| as_f64(required(map, key, path)?, &join(path, key));
    match kind {
        "noul" => Ok(SystemOneAnswer::Noul {
            noul: number("noul")?,
            extra: extras(map, &["type", "noul"]),
        }),
        "choice" => Ok(SystemOneAnswer::Choice {
            choice: as_str(required(map, "choice", path)?, &join(path, "choice"))?.to_owned(),
            confidence: number("confidence")?,
            probabilities: float_map(
                required(map, "probabilities", path)?,
                &join(path, "probabilities"),
            )?,
            extra: extras(map, &["type", "choice", "confidence", "probabilities"]),
        }),
        "score" => Ok(SystemOneAnswer::Score {
            score: number("score")?,
            confidence: number("confidence")?,
            legend: parse_legend(required(map, "legend", path)?, &join(path, "legend"))?,
            probabilities: float_map(
                required(map, "probabilities", path)?,
                &join(path, "probabilities"),
            )?,
            extra: extras(
                map,
                &["type", "score", "confidence", "legend", "probabilities"],
            ),
        }),
        "box" => Ok(SystemOneAnswer::Box {
            geometry: parse_box(required(map, "box", path)?, &join(path, "box"))?,
            confidence: nullable_f64(map, "confidence", path)?,
            extra: extras(map, &["type", "box", "confidence"]),
        }),
        _ => Err(invalid(
            &join(path, "type"),
            "must be noul, choice, score or box",
        )),
    }
}

pub(super) fn nullable_f64(
    map: &Map<String, Value>,
    key: &str,
    path: &str,
) -> Result<Option<f64>, DecisionsError> {
    let value = required(map, key, path)?;
    if value.is_null() {
        return Ok(None);
    }
    as_f64(value, &join(path, key)).map(Some)
}

fn parse_usage(value: &Value) -> Result<SystemOneUsage, DecisionsError> {
    let map = as_object(value, "usage")?;
    let count =
        |key: &str| optional(map, key).map_or(Ok(0), |value| as_i64(value, &join("usage", key)));
    Ok(SystemOneUsage {
        input_tokens: count("input_tokens")?,
        output_tokens: count("output_tokens")?,
        cached_tokens: count("cached_tokens")?,
        cache_write_tokens: count("cache_write_tokens")?,
        extra: extras(
            map,
            &[
                "input_tokens",
                "output_tokens",
                "cached_tokens",
                "cache_write_tokens",
            ],
        ),
    })
}

/// Reads a SystemOne provider's response. A score legend sent as a list is read as a map keyed by
/// the level's position.
pub fn parse_response(payload: &Value) -> Result<SystemOneResponse, DecisionsError> {
    let map = as_object(payload, "")?;
    let answers = as_object(required(map, "answers", "")?, "answers")?
        .iter()
        .map(|(name, answer)| Ok((name.clone(), parse_answer(answer, &join("answers", name))?)))
        .collect::<Result<_, DecisionsError>>()?;
    Ok(SystemOneResponse {
        model: opt_string(map, "model", "")?,
        answers,
        usage: optional(map, "usage").map(parse_usage).transpose()?,
        extra: extras(map, &["model", "answers", "usage"]),
    })
}

fn choice_to_ir(
    question: &[ChoiceOption],
    choice: &str,
    probabilities: &BTreeMap<String, f64>,
) -> (ChoiceValue, Vec<ChoiceProbability>) {
    let typed: BTreeMap<String, &ChoiceValue> = question
        .iter()
        .map(|option| (option.value.key(), &option.value))
        .collect();
    let typed_value = |key: &str| {
        typed.get(key).map_or_else(
            || ChoiceValue::Text(key.to_owned()),
            |value| (*value).clone(),
        )
    };
    (
        typed_value(choice),
        probabilities
            .iter()
            .map(|(key, probability)| ChoiceProbability {
                value: typed_value(key),
                probability: *probability,
            })
            .collect(),
    )
}

fn answer_to_ir(question: &IrQuestion, answer: Option<&SystemOneAnswer>) -> IrAnswer {
    match (question, answer) {
        (IrQuestion::Predicate { .. }, Some(SystemOneAnswer::Noul { noul, extra })) => {
            IrAnswer::Predicate {
                probability: *noul,
                extra: extra.clone(),
            }
        }
        (
            IrQuestion::Choice { choices, .. },
            Some(SystemOneAnswer::Choice {
                choice,
                confidence,
                probabilities,
                extra,
            }),
        ) => {
            let (choice, probabilities) = choice_to_ir(choices, choice, probabilities);
            IrAnswer::Choice {
                choice,
                confidence: *confidence,
                probabilities,
                extra: extra.clone(),
            }
        }
        (
            IrQuestion::Score { levels, .. },
            Some(SystemOneAnswer::Score {
                score,
                confidence,
                legend,
                probabilities,
                extra,
            }),
        ) => IrAnswer::Score {
            score: *score,
            confidence: *confidence,
            probabilities: levels
                .iter()
                .enumerate()
                .filter_map(|(index, level)| {
                    let key = index.to_string();
                    let probability = *probabilities.get(&key)?;
                    Some(ScoreProbability {
                        value: i64::try_from(index).ok()?,
                        label: legend.get(&key).unwrap_or(&level.label).clone(),
                        probability,
                    })
                })
                .collect(),
            extra: extra.clone(),
        },
        (
            IrQuestion::Box { .. },
            Some(SystemOneAnswer::Box {
                geometry,
                confidence,
                extra,
            }),
        ) => IrAnswer::Box {
            geometry: geometry.clone(),
            confidence: *confidence,
            extra: extra.clone(),
        },
        _ => IrAnswer::Refusal,
    }
}

/// What a SystemOne provider answered, per question of `request`. A question with no answer under
/// its key, or with an answer of another kind, is a refusal.
pub fn response_to_ir(response: &SystemOneResponse, request: &IrRequest) -> IrResponse {
    IrResponse {
        model: response.model.clone(),
        answers: systemone_keys(&request.questions)
            .iter()
            .zip(&request.questions)
            .map(|(key, question)| answer_to_ir(question, response.answers.get(key)))
            .collect(),
        usage: response.usage.as_ref().map(|usage| IrUsage {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            cached_tokens: usage.cached_tokens,
            cache_write_tokens: usage.cache_write_tokens,
            reasoning_tokens: 0,
            extra: usage.extra.clone(),
        }),
        extra: response.extra.clone(),
    }
}

fn answer_from_ir(answer: &IrAnswer) -> Option<SystemOneAnswer> {
    match answer {
        IrAnswer::Predicate { probability, extra } => Some(SystemOneAnswer::Noul {
            noul: *probability,
            extra: extra.clone(),
        }),
        IrAnswer::Choice {
            choice,
            confidence,
            probabilities,
            extra,
        } => Some(SystemOneAnswer::Choice {
            choice: choice.key(),
            confidence: *confidence,
            probabilities: probabilities
                .iter()
                .map(|item| (item.value.key(), item.probability))
                .collect(),
            extra: extra.clone(),
        }),
        IrAnswer::Score {
            score,
            confidence,
            probabilities,
            extra,
        } => Some(SystemOneAnswer::Score {
            score: *score,
            confidence: *confidence,
            legend: probabilities
                .iter()
                .map(|item| (item.value.to_string(), item.label.clone()))
                .collect(),
            probabilities: probabilities
                .iter()
                .map(|item| (item.value.to_string(), item.probability))
                .collect(),
            extra: extra.clone(),
        }),
        IrAnswer::Box {
            geometry,
            confidence,
            extra,
        } => Some(SystemOneAnswer::Box {
            geometry: geometry.clone(),
            confidence: *confidence,
            extra: extra.clone(),
        }),
        IrAnswer::Refusal => None,
    }
}

/// The response a SystemOne caller gets: answers under the keys of `request`'s questions. A
/// refusal has no key, so no answer is made up for it.
pub fn response_from_ir(
    response: &IrResponse,
    request: &IrRequest,
) -> Result<SystemOneResponse, DecisionsError> {
    if response.answers.len() != request.questions.len() {
        return Err(DecisionsError::AnswerCount {
            questions: request.questions.len(),
            answers: response.answers.len(),
        });
    }
    Ok(SystemOneResponse {
        model: response.model.clone(),
        answers: systemone_keys(&request.questions)
            .into_iter()
            .zip(response.answers.iter())
            .filter_map(|(key, answer)| answer_from_ir(answer).map(|answer| (key, answer)))
            .collect(),
        usage: response.usage.as_ref().map(|usage| SystemOneUsage {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            cached_tokens: usage.cached_tokens,
            cache_write_tokens: usage.cache_write_tokens,
            extra: usage.extra.clone(),
        }),
        extra: response.extra.clone(),
    })
}

fn answer_json(answer: &SystemOneAnswer) -> Value {
    let entries = match answer {
        SystemOneAnswer::Noul { noul, extra } => (
            extra,
            vec![("type", json!("noul")), ("noul", float_json(*noul))],
        ),
        SystemOneAnswer::Choice {
            choice,
            confidence,
            probabilities,
            extra,
        } => (
            extra,
            vec![
                ("type", json!("choice")),
                ("choice", json!(choice)),
                ("confidence", float_json(*confidence)),
                ("probabilities", float_map_json(probabilities)),
            ],
        ),
        SystemOneAnswer::Score {
            score,
            confidence,
            legend,
            probabilities,
            extra,
        } => (
            extra,
            vec![
                ("type", json!("score")),
                ("score", float_json(*score)),
                ("confidence", float_json(*confidence)),
                (
                    "legend",
                    Value::Object(
                        legend
                            .iter()
                            .map(|(key, label)| (key.clone(), label.clone()))
                            .collect(),
                    ),
                ),
                ("probabilities", float_map_json(probabilities)),
            ],
        ),
        SystemOneAnswer::Box {
            geometry,
            confidence,
            extra,
        } => (
            extra,
            vec![
                ("type", json!("box")),
                ("box", box_json(geometry)),
                ("confidence", confidence.map_or(Value::Null, float_json)),
            ],
        ),
    };
    Value::Object(merged(entries.0, entries.1))
}

fn float_map_json(map: &BTreeMap<String, f64>) -> Value {
    Value::Object(
        map.iter()
            .map(|(key, value)| (key.clone(), float_json(*value)))
            .collect(),
    )
}

impl SystemOneResponse {
    /// The JSON a caller receives. The cache token counts are not part of it.
    pub fn to_json(&self) -> Value {
        let usage = self.usage.as_ref().map_or(Value::Null, |usage| {
            Value::Object(merged(
                &usage.extra,
                vec![
                    ("input_tokens", json!(usage.input_tokens)),
                    ("output_tokens", json!(usage.output_tokens)),
                ],
            ))
        });
        Value::Object(merged(
            &self.extra,
            vec![
                (
                    "model",
                    self.model.as_ref().map_or(Value::Null, |m| json!(m)),
                ),
                (
                    "answers",
                    Value::Object(
                        self.answers
                            .iter()
                            .map(|(name, answer)| (name.clone(), answer_json(answer)))
                            .collect(),
                    ),
                ),
                ("usage", usage),
            ],
        ))
    }
}
