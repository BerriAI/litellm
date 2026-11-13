//! The JSON verdict envelope shared by hosted guardrail APIs (§8.20.9): an `action` word plus
//! optional reason, rewritten texts and detection labels. Anything that is not exactly one of
//! the known words is a failure, never an allow, and no matched text is ever copied out.

use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::GuardrailInput;
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, EntityCount,
    GuardrailEdits, Score, TextEdit, Verdict,
};
use serde_json::{Map, Value};

pub const MAX_REASON_CHARS: usize = 512;
const DEFAULT_REASON: &str = "blocked by guardrail";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    None,
    Blocked,
    Intervened,
}

impl Action {
    fn parse(word: &str) -> Option<Action> {
        match word {
            "NONE" => Some(Action::None),
            "BLOCKED" => Some(Action::Blocked),
            "GUARDRAIL_INTERVENED" => Some(Action::Intervened),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VerdictEnvelope {
    pub action: Action,
    pub blocked_reason: Option<String>,
    pub texts: Option<Vec<String>>,
    pub detection: Detection,
}

fn labels(map: &Map<String, Value>, key: &str) -> Vec<DetectionLabel> {
    map.get(key)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter_map(|label| DetectionLabel::new(label).ok())
        .collect()
}

fn entities(map: &Map<String, Value>) -> Vec<EntityCount> {
    map.get("entities")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
        .filter_map(|entity| {
            let entity_type = DetectionLabel::new(entity.get("type")?.as_str()?).ok()?;
            let count = entity
                .get("count")
                .and_then(Value::as_u64)
                .and_then(|count| u32::try_from(count).ok())
                .unwrap_or(1);
            Some(EntityCount { entity_type, count })
        })
        .collect()
}

fn texts(map: &Map<String, Value>) -> Result<Option<Vec<String>>, DriverFailure> {
    let Some(value) = map.get("texts").filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let items = value.as_array().ok_or(DriverFailure::Error)?;
    items
        .iter()
        .map(|item| item.as_str().map(str::to_owned).ok_or(DriverFailure::Error))
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

pub fn parse(body: &Value) -> Result<VerdictEnvelope, DriverFailure> {
    let map = body.as_object().ok_or(DriverFailure::Error)?;
    let action = map
        .get("action")
        .and_then(Value::as_str)
        .and_then(Action::parse)
        .ok_or(DriverFailure::Error)?;
    let blocked_reason = map
        .get("blocked_reason")
        .and_then(Value::as_str)
        .map(|reason| reason.chars().take(MAX_REASON_CHARS).collect());
    let score = map
        .get("score")
        .and_then(Value::as_f64)
        .and_then(|score| Score::new(score as f32));
    Ok(VerdictEnvelope {
        action,
        blocked_reason,
        texts: texts(map)?,
        detection: Detection {
            categories: labels(map, "categories"),
            score,
            entities: entities(map),
        },
    })
}

impl VerdictEnvelope {
    fn has_detection(&self) -> bool {
        let d = &self.detection;
        !d.categories.is_empty() || d.score.is_some() || !d.entities.is_empty()
    }

    /// `texts` of an intervention must line up with the input texts one to one, so an edit can
    /// only land on a position the input already has.
    pub fn into_verdict(
        self,
        guardrail: &str,
        input: &GuardrailInput,
    ) -> Result<Verdict, DriverFailure> {
        let detection = self.has_detection().then(|| self.detection.clone());
        match self.action {
            Action::None => Ok(Verdict::Allow),
            Action::Blocked => Ok(Verdict::Block(Blocked {
                guardrail: guardrail.to_owned(),
                reason: self
                    .blocked_reason
                    .unwrap_or_else(|| DEFAULT_REASON.to_owned()),
                categories: self.detection.categories,
                detection,
                presentation: BlockPresentation::Error {
                    status: BlockStatus::BadRequest,
                },
            })),
            Action::Intervened => {
                let answered = self.texts.ok_or(DriverFailure::Error)?;
                if answered.len() != input.texts.len() {
                    return Err(DriverFailure::Error);
                }
                let edits: Vec<TextEdit> = input
                    .texts
                    .iter()
                    .zip(answered)
                    .filter(|(original, new)| original.text != *new)
                    .map(|(original, new)| TextEdit {
                        path: original.path.clone(),
                        span: None,
                        replacement: new,
                    })
                    .collect();
                if edits.is_empty() {
                    return Ok(Verdict::Flag(self.detection));
                }
                Ok(Verdict::Modify(GuardrailEdits {
                    texts: edits,
                    ..GuardrailEdits::default()
                }))
            }
        }
    }
}
