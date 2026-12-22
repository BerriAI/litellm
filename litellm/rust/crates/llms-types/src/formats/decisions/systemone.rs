use indexmap::IndexMap;
use litellm_python_compat::pydantic::ValidatedU64;
use serde::{Deserialize, de::Error as _};
use serde_json::{Map, Value};

use super::{
    json::DecisionsJson,
    media::{DecisionsAsset, DecisionsBox, DecisionsMedia, null_as_empty},
};

/// The two keys a noul question's criteria may describe
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Copy, Eq, Hash, strum::IntoStaticStr)]
#[serde(rename_all = "lowercase")]
pub enum NoulCriterion {
    #[strum(serialize = "true")]
    True,
    #[strum(serialize = "false")]
    False,
}

pub type NoulCriteria = IndexMap<NoulCriterion, Option<DecisionsJson>>;

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct NoulQuestion {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<DecisionsJson>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criteria: Option<NoulCriteria>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct ChoiceQuestion {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<DecisionsJson>,
    pub criteria: IndexMap<String, Option<DecisionsJson>>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct ScoreQuestion {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<DecisionsJson>,
    pub criteria: Vec<DecisionsJson>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct BoxQuestion {
    pub instructions: DecisionsJson,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum SystemOneQuestion {
    Noul(NoulQuestion),
    Choice(ChoiceQuestion),
    Score(ScoreQuestion),
    Box(BoxQuestion),
}

/// A System One request, as callers send it to `/v1/systemone` and as providers receive it
#[macro_rules_attribute::apply(crate::wire_type)]
pub struct SystemOneRequest {
    pub model: String,
    pub state: DecisionsJson,
    #[serde(
        default,
        deserialize_with = "null_as_empty",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub audio: Vec<DecisionsMedia>,
    #[serde(
        default,
        deserialize_with = "null_as_empty",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub videos: Vec<DecisionsMedia>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub documents: Option<Value>,
    pub questions: IndexMap<String, SystemOneQuestion>,
    #[serde(
        default,
        deserialize_with = "null_as_empty",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub images: Vec<DecisionsMedia>,
    #[serde(
        default,
        deserialize_with = "null_as_empty",
        skip_serializing_if = "IndexMap::is_empty"
    )]
    pub assets: IndexMap<String, DecisionsAsset>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct NoulAnswer {
    pub noul: f64,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct ChoiceAnswer {
    pub choice: String,
    #[serde(default)]
    pub confidence: Option<f64>,
    pub probabilities: IndexMap<String, f64>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// The answer to a choice question asked with `multiple`, which names every choice picked
#[macro_rules_attribute::apply(crate::wire_type)]
pub struct MultiChoiceAnswer {
    pub multiple: bool,
    pub choices: Vec<String>,
    pub probabilities: IndexMap<String, f64>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct ScoreAnswer {
    pub score: f64,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(deserialize_with = "legend_by_index")]
    pub legend: IndexMap<String, DecisionsJson>,
    pub probabilities: IndexMap<String, f64>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct BoxAnswer {
    /// Null when the model finds no such object in the image
    #[serde(rename = "box", deserialize_with = "Option::deserialize")]
    pub region: Option<DecisionsBox>,
    /// The key may be missing only beside a null box
    #[serde(
        default,
        deserialize_with = "serde_with::rust::double_option::deserialize",
        skip_serializing_if = "Option::is_none"
    )]
    pub confidence: Option<Option<f64>>,
    /// How likely the object is in the image at all
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub found: Option<f64>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum SystemOneAnswer {
    Noul(NoulAnswer),
    #[serde(deserialize_with = "choice_answer")]
    Choice(SingleOrMultiChoiceAnswer),
    Score(ScoreAnswer),
    #[serde(deserialize_with = "box_answer")]
    Box(BoxAnswer),
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(untagged)]
pub enum SingleOrMultiChoiceAnswer {
    Multiple(MultiChoiceAnswer),
    Single(ChoiceAnswer),
}

fn choice_answer<'de, D>(deserializer: D) -> Result<SingleOrMultiChoiceAnswer, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let answer = Value::deserialize(deserializer)?;
    match answer.get("multiple") {
        Some(Value::Bool(true)) => {
            serde_json::from_value(answer).map(SingleOrMultiChoiceAnswer::Multiple)
        }
        _ => serde_json::from_value(answer).map(SingleOrMultiChoiceAnswer::Single),
    }
    .map_err(D::Error::custom)
}

fn box_answer<'de, D>(deserializer: D) -> Result<BoxAnswer, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let answer = BoxAnswer::deserialize(deserializer)?;
    if answer.region.is_some() && answer.confidence.is_none() {
        return Err(D::Error::custom(
            "a box answer with a box needs a confidence",
        ));
    }
    Ok(answer)
}

/// A legend given as a list of labels, as Python's `_normalize_answer` reads it: a map keyed by
/// level index
fn legend_by_index<'de, D>(deserializer: D) -> Result<IndexMap<String, DecisionsJson>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Legend {
        Labels(Vec<String>),
        Map(IndexMap<String, DecisionsJson>),
    }

    Ok(match Legend::deserialize(deserializer)? {
        Legend::Map(legend) => legend,
        Legend::Labels(labels) => labels
            .into_iter()
            .enumerate()
            .map(|(index, label)| (index.to_string(), DecisionsJson::Text(label)))
            .collect(),
    })
}

/// Token counts. The cache counts are read from providers but never written to callers
#[serde_with::serde_as]
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Default)]
pub struct DecisionsUsage {
    #[serde(default)]
    #[serde_as(deserialize_as = "ValidatedU64")]
    pub input_tokens: u64,
    #[serde(default)]
    #[serde_as(deserialize_as = "ValidatedU64")]
    pub output_tokens: u64,
    #[serde(default, skip_serializing)]
    #[serde_as(deserialize_as = "ValidatedU64")]
    pub cached_tokens: u64,
    #[serde(default, skip_serializing)]
    #[serde_as(deserialize_as = "ValidatedU64")]
    pub cache_write_tokens: u64,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// A System One response: one answer per question name, a refused question left out
#[macro_rules_attribute::apply(crate::wire_type)]
pub struct SystemOneResponse {
    #[serde(default)]
    pub model: Option<String>,
    pub answers: IndexMap<String, SystemOneAnswer>,
    #[serde(default)]
    pub usage: Option<DecisionsUsage>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;
    use serde_json::json;

    #[rstest]
    #[case::noul(json!({"type": "noul", "instructions": "Is it spam?", "criteria": {"true": "ads", "false": null}, "weight": 2}))]
    #[case::choice(json!({"type": "choice", "instructions": {"ask": "which"}, "criteria": {"a": null, "b": "the b one"}}))]
    #[case::score(json!({"type": "score", "criteria": ["low", {"level": "high"}]}))]
    #[case::box_question(json!({"type": "box", "instructions": "the mug in `photo`"}))]
    fn a_question_reads_and_writes_back_unchanged(#[case] question: Value) {
        let read: SystemOneQuestion = serde_json::from_value(question.clone()).unwrap();

        assert_eq!(serde_json::to_value(read).unwrap(), question);
    }

    #[rstest]
    #[case::text(json!("1000"), Some(1000))]
    #[case::whole_float(json!(1000.0), Some(1000))]
    #[case::separated(json!("1_000"), Some(1000))]
    #[case::past_i64(json!(9_223_372_036_854_775_808_u64), Some(9_223_372_036_854_775_808))]
    #[case::fraction(json!(2.5), None)]
    #[case::exponent_text(json!("1e3"), None)]
    #[case::null(json!(null), None)]
    fn a_token_count_reads_as_pydantic_reads_an_int(
        #[case] count: Value,
        #[case] expected: Option<u64>,
    ) {
        let read = serde_json::from_value::<DecisionsUsage>(json!({"input_tokens": count}));

        assert_eq!(read.ok().map(|usage| usage.input_tokens), expected);
    }

    #[rstest]
    fn a_noul_criterion_other_than_true_or_false_is_refused() {
        let read = serde_json::from_value::<SystemOneQuestion>(
            json!({"type": "noul", "criteria": {"maybe": "x"}}),
        );

        assert!(read.is_err());
    }

    #[rstest]
    #[case::number_state(json!({"model": "m", "state": 1, "questions": {}}))]
    #[case::null_state(json!({"model": "m", "state": null, "questions": {}}))]
    #[case::boolean_state(json!({"model": "m", "state": true, "questions": {}}))]
    #[case::number_instructions(json!({"model": "m", "state": "s", "questions": {"q": {"type": "noul", "instructions": 1}}}))]
    #[case::null_box_instructions(json!({"model": "m", "state": "s", "questions": {"q": {"type": "box", "instructions": null}}}))]
    #[case::number_noul_criterion(json!({"model": "m", "state": "s", "questions": {"q": {"type": "noul", "criteria": {"true": 1}}}}))]
    #[case::number_choice_criterion(json!({"model": "m", "state": "s", "questions": {"q": {"type": "choice", "criteria": {"a": 2.5}}}}))]
    #[case::null_score_criterion(json!({"model": "m", "state": "s", "questions": {"q": {"type": "score", "criteria": ["low", null]}}}))]
    fn a_number_boolean_or_null_where_python_wants_decisions_json_is_refused(
        #[case] request: Value,
    ) {
        assert!(serde_json::from_value::<SystemOneRequest>(request).is_err());
    }

    #[rstest]
    #[case::missing(json!({"model": "m", "state": "s", "questions": {}}))]
    #[case::null(json!({"model": "m", "state": "s", "questions": {}, "audio": null, "videos": null, "images": null, "assets": null}))]
    fn null_or_missing_media_mean_none(#[case] request: Value) {
        let read: SystemOneRequest = serde_json::from_value(request).unwrap();

        assert_eq!(
            serde_json::to_value(read).unwrap(),
            json!({"model": "m", "state": "s", "questions": {}})
        );
    }

    #[rstest]
    #[case::labels(json!(["low", "high"]), json!({"0": "low", "1": "high"}))]
    #[case::map(json!({"2": {"level": "high"}}), json!({"2": {"level": "high"}}))]
    fn a_score_legend_reads_as_a_map_by_level_index(#[case] legend: Value, #[case] read: Value) {
        let answer: SystemOneAnswer = serde_json::from_value(
            json!({"type": "score", "score": 1, "legend": legend, "probabilities": {}}),
        )
        .unwrap();

        assert_eq!(serde_json::to_value(answer).unwrap()["legend"], read);
    }

    #[rstest]
    #[case::object_label(json!([{"level": "high"}]))]
    #[case::number_label(json!([1]))]
    #[case::number_value(json!({"0": 1}))]
    fn a_score_legend_python_refuses_is_refused(#[case] legend: Value) {
        let read = serde_json::from_value::<SystemOneAnswer>(
            json!({"type": "score", "score": 1, "legend": legend, "probabilities": {}}),
        );

        assert!(read.is_err());
    }

    #[rstest]
    #[case::yes(NoulCriterion::True, "true")]
    #[case::no(NoulCriterion::False, "false")]
    fn a_noul_criterion_names_itself_as_it_is_written(
        #[case] criterion: NoulCriterion,
        #[case] name: &str,
    ) {
        assert_eq!(<&'static str>::from(criterion), name);
        assert_eq!(serde_json::to_value(criterion).unwrap(), json!(name));
    }

    #[rstest]
    fn a_request_writes_its_keys_in_python_order() {
        let request: SystemOneRequest = serde_json::from_value(json!({
            "assets": {"photo": {"format": "png", "data_base64": "AAAA"}},
            "images": ["https://example.com/a.png"],
            "questions": {"spam": {"type": "noul", "instructions": "Spam?"}},
            "videos": ["data:video/mp4;base64,AAAA"],
            "audio": [{"content_type": "audio/wav", "base64": "AAAA"}],
            "state": "hello",
            "model": "m",
        }))
        .unwrap();

        let keys: Vec<String> = serde_json::to_value(request)
            .unwrap()
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect();

        assert_eq!(
            keys,
            [
                "model",
                "state",
                "audio",
                "videos",
                "questions",
                "images",
                "assets"
            ]
        );
    }

    #[rstest]
    fn a_response_writes_what_python_writes() {
        let response: SystemOneResponse = serde_json::from_value(json!({
            "x": 1,
            "answers": {
                "a": {"type": "choice", "choice": "b", "probabilities": {"b": 1.0}, "z": 2},
                "s": {"type": "score", "score": 1, "legend": {"0": "x"}, "probabilities": {"0": 1}},
            },
            "usage": {"input_tokens": 1, "cached_tokens": 3, "cost": 0.1},
        }))
        .unwrap();

        assert_eq!(
            serde_json::to_string(&response).unwrap(),
            r#"{"model":null,"answers":{"a":{"type":"choice","choice":"b","confidence":null,"probabilities":{"b":1.0},"z":2},"s":{"type":"score","score":1.0,"confidence":null,"legend":{"0":"x"},"probabilities":{"0":1.0}}},"usage":{"input_tokens":1,"output_tokens":0,"cost":0.1},"x":1}"#
        );
    }

    #[rstest]
    #[case::null_confidence(json!({"type": "box", "box": {"top": 0.0, "bottom": 1.0, "left": 0.0, "right": 1.0}, "confidence": null}))]
    #[case::found(json!({"type": "box", "box": {"top": 0.0, "bottom": 1.0, "left": 0.0, "right": 1.0}, "confidence": 0.5, "found": 0.9}))]
    #[case::nothing_found(json!({"type": "box", "box": null, "found": 0.03}))]
    #[case::one_choice(json!({"type": "choice", "choice": "a", "confidence": 0.5, "probabilities": {"a": 1.0}, "multiple": false}))]
    #[case::many_choices(json!({"type": "choice", "multiple": true, "choices": ["a", "b"], "probabilities": {"a": 0.8, "b": 0.6}, "note": "x"}))]
    #[case::no_choice(json!({"type": "choice", "multiple": true, "choices": [], "probabilities": {}}))]
    fn an_answer_reads_and_writes_back_unchanged(#[case] answer: Value) {
        let read: SystemOneAnswer = serde_json::from_value(answer.clone()).unwrap();

        assert_eq!(serde_json::to_value(read).unwrap(), answer);
    }

    #[rstest]
    #[case::box_without_confidence(json!({"type": "box", "box": {"top": 0, "bottom": 1, "left": 0, "right": 1}}))]
    #[case::no_box_key(json!({"type": "box", "found": 0.9}))]
    #[case::multiple_without_choices(json!({"type": "choice", "multiple": true, "choice": "a", "confidence": 0.5, "probabilities": {}}))]
    #[case::multiple_as_text(json!({"type": "choice", "multiple": "true", "choices": ["a"], "probabilities": {}}))]
    fn an_answer_python_refuses_is_refused(#[case] answer: Value) {
        assert!(serde_json::from_value::<SystemOneAnswer>(answer).is_err());
    }
}
