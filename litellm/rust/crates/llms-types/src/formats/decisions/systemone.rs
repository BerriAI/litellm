use indexmap::IndexMap;
use serde::Deserialize;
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
    #[serde(rename = "box")]
    pub region: DecisionsBox,
    /// Required, though it may be null, as in Python's `BoxAnswer`
    #[serde(deserialize_with = "Option::deserialize")]
    pub confidence: Option<f64>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum SystemOneAnswer {
    Noul(NoulAnswer),
    Choice(ChoiceAnswer),
    Score(ScoreAnswer),
    Box(BoxAnswer),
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
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Default)]
pub struct DecisionsUsage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default, skip_serializing)]
    pub cached_tokens: u64,
    #[serde(default, skip_serializing)]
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
    #[case::missing(json!({"type": "box", "box": {"top": 0, "bottom": 1, "left": 0, "right": 1}}), false)]
    #[case::null(json!({"type": "box", "box": {"top": 0, "bottom": 1, "left": 0, "right": 1}, "confidence": null}), true)]
    fn a_box_answer_needs_its_confidence_key(#[case] answer: Value, #[case] reads: bool) {
        assert_eq!(
            serde_json::from_value::<SystemOneAnswer>(answer).is_ok(),
            reads
        );
    }
}
