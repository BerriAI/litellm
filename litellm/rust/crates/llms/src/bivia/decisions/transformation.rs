//! Articul8 Bivia Decisions: System One with Bivia's shapes for the state, questions and media,
//! its own request options beside them, and abstained answers left out of the reply

use serde_json::{Value, json};

use litellm_env::Lookup;
use litellm_llms_types::formats::decisions::{
    DecisionsIRRequest, DecisionsJson, DecisionsMedia, NoulQuestion, ScoreQuestion,
    SystemOneQuestion,
};

use crate::base_llm::decisions::transformation::{
    BaseDecisionsConfig, UnsupportedDecisionsRequest, ir_to_systemone_request,
};

const DEFAULT_API_BASE: &str = "https://api.articul8.ai/bivia";
const DATA_URL_PREFIX: &str = "data:";
/// The request options Bivia takes beside the Decisions fields, sent on as they are
pub const PROVIDER_REQUEST_FIELDS: [&str; 3] = ["mode", "documents", "signals"];

pub struct BiviaDecisionsConfig;

pub const BIVIA_DECISIONS_CONFIG: BiviaDecisionsConfig = BiviaDecisionsConfig;

impl BaseDecisionsConfig for BiviaDecisionsConfig {
    fn api_key_env(&self) -> &'static [&'static str] {
        &["A8_API_KEY", "BIVIA_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["BIVIA_API_BASE"]
    }

    fn supports_images(&self) -> bool {
        true
    }

    fn max_images(&self) -> Option<usize> {
        Some(16)
    }

    fn max_image_bytes(&self) -> Option<usize> {
        Some(25 * 1024 * 1024)
    }

    fn provider_request_fields(&self) -> &'static [&'static str] {
        &PROVIDER_REQUEST_FIELDS
    }

    fn get_default_api_base(&self, _secrets: &dyn Lookup) -> Option<String> {
        Some(DEFAULT_API_BASE.to_owned())
    }

    fn supports_assets(&self, _headers: &[(String, String)]) -> bool {
        true
    }

    fn transform_decisions_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, UnsupportedDecisionsRequest> {
        let mut systemone = ir_to_systemone_request(model, request);
        let questions = std::mem::take(&mut systemone.questions);
        let images = std::mem::take(&mut systemone.images);
        let audio = std::mem::take(&mut systemone.audio);
        systemone.state = bivia_text(&systemone.state).into();
        let mut body = request.provider_fields.clone();
        if let Value::Object(fields) =
            serde_json::to_value(systemone).expect("System One requests serialize")
        {
            body.extend(fields);
        }
        body.insert(
            "questions".to_owned(),
            questions
                .into_iter()
                .map(|(name, question)| (name, bivia_question(question)))
                .collect(),
        );
        for (field, media, default_mime) in [
            ("images", images, "image/png"),
            ("audio", audio, "audio/wav"),
        ] {
            if !media.is_empty() {
                let refs = media.iter().map(|item| media_ref(item, default_mime));
                body.insert(field.to_owned(), refs.collect());
            }
        }
        Ok(body.into())
    }

    fn unwrap_response(&self, mut payload: Value) -> Value {
        let Some(answers) = payload.get_mut("answers").and_then(Value::as_object_mut) else {
            return payload;
        };
        answers.retain(|_, answer| !is_abstained(answer));
        if let Some(usage) = payload.get_mut("usage").and_then(Value::as_object_mut)
            && let Some(billable) = usage
                .get("billable_tokens")
                .and_then(Value::as_u64)
                .filter(|billable| *billable > 0)
        {
            usage.insert("input_tokens".to_owned(), billable.into());
        }
        payload
    }
}

fn bivia_text(value: &DecisionsJson) -> String {
    match value {
        DecisionsJson::Text(text) => text.clone(),
        other => serde_json::to_string(other).expect("JSON values serialize"),
    }
}

fn bivia_question(question: SystemOneQuestion) -> Value {
    let levels = match &question {
        SystemOneQuestion::Score(ScoreQuestion {
            criteria, extra, ..
        }) if !extra.contains_key("levels") => Some(json!(criteria)),
        _ => None,
    };
    let question = match question {
        SystemOneQuestion::Noul(question) => SystemOneQuestion::Noul(with_criteria_line(question)),
        other => other,
    };
    let mut question = serde_json::to_value(question).expect("System One questions serialize");
    if let (Some(levels), Some(fields)) = (levels, question.as_object_mut()) {
        fields.shift_remove("criteria");
        fields.insert("levels".to_owned(), levels);
    }
    question
}

/// Bivia reads a noul question's `instructions` alone, so its criteria go there too
fn with_criteria_line(question: NoulQuestion) -> NoulQuestion {
    let line = question
        .criteria
        .iter()
        .flatten()
        .filter_map(|(criterion, meaning)| {
            let name: &str = criterion.into();
            Some(format!("{name}: {}", bivia_text(meaning.as_ref()?)))
        })
        .collect::<Vec<_>>()
        .join("; ");
    if line.is_empty() {
        return question;
    }
    let instructions = match question.instructions.as_ref().map(bivia_text) {
        Some(text) if !text.trim().is_empty() => format!("{text}\n{line}"),
        _ => line,
    };
    NoulQuestion {
        instructions: Some(instructions.into()),
        ..question
    }
}

fn media_ref(media: &DecisionsMedia, default_mime: &str) -> Value {
    match media {
        DecisionsMedia::Base64(media) => {
            json!({"b64": standard_base64(&media.base64), "mime": media.content_type})
        }
        DecisionsMedia::Url(url) => match data_url(url) {
            Some(data_url) => {
                let (header, data) = data_url.split_once(',').unwrap_or((data_url, ""));
                let mime = header.split(';').next().unwrap_or_default().trim();
                let mime = if mime.is_empty() { default_mime } else { mime };
                json!({"b64": standard_base64(data), "mime": mime.to_lowercase()})
            }
            None => json!({"url": url}),
        },
    }
}

fn data_url(url: &str) -> Option<&str> {
    let (prefix, rest) = url.split_at_checked(DATA_URL_PREFIX.len())?;
    prefix.eq_ignore_ascii_case(DATA_URL_PREFIX).then_some(rest)
}

fn standard_base64(data: &str) -> String {
    data.replace('-', "+").replace('_', "/")
}

fn is_abstained(answer: &Value) -> bool {
    let is_true = |name: &str| answer.get(name) == Some(&Value::Bool(true));
    let is_null = |name: &&str| answer.get(*name).is_none_or(Value::is_null);
    let required: &[&str] = match answer.get("type").and_then(Value::as_str) {
        Some("choice") => &["choice", "confidence"],
        Some("score") => &["score", "confidence"],
        Some("box") => &["box"],
        Some("noul") => &["noul"],
        _ => &[],
    };
    is_true("abstain") || is_true("abstained") || required.iter().any(is_null)
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;

    #[rstest]
    #[case::a_noul(json!({"type": "noul", "noul": 0.5}), true)]
    #[case::a_noul_of_null(json!({"type": "noul", "noul": null}), false)]
    #[case::marked_abstain(json!({"type": "noul", "noul": 0.5, "abstain": true}), false)]
    #[case::marked_abstained(json!({"type": "noul", "noul": 0.5, "abstained": true}), false)]
    #[case::marked_by_a_number(json!({"type": "noul", "noul": 0.5, "abstain": 1}), true)]
    #[case::a_choice_with_no_confidence(json!({"type": "choice", "choice": "a"}), false)]
    #[case::a_score_with_no_score(json!({"type": "score", "confidence": 0.5}), false)]
    #[case::a_box_with_no_confidence(json!({"type": "box", "box": {"top": 0.1}}), true)]
    #[case::a_box_with_no_box(json!({"type": "box", "confidence": 0.5}), false)]
    fn an_answer_that_abstains_is_left_out(#[case] answer: Value, #[case] kept: bool) {
        let response = BIVIA_DECISIONS_CONFIG.unwrap_response(json!({"answers": {"q": answer}}));

        assert_eq!(response["answers"].get("q").is_some(), kept);
    }

    #[rstest]
    #[case::tokens(json!(1000), 1000)]
    #[case::none(json!(0), 5)]
    #[case::negative(json!(-1), 5)]
    #[case::a_boolean(json!(true), 5)]
    #[case::a_float(json!(7.0), 5)]
    fn the_billable_tokens_are_the_input(#[case] billable: Value, #[case] input_tokens: u64) {
        let response = BIVIA_DECISIONS_CONFIG.unwrap_response(json!({
            "answers": {},
            "usage": {"input_tokens": 5, "billable_tokens": billable},
        }));

        assert_eq!(
            response["usage"],
            json!({"input_tokens": input_tokens, "billable_tokens": billable})
        );
    }
}
