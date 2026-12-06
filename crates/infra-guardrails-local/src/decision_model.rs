//! `decision_model` (§8.20.10): a decisions model of the gateway answers named yes/no checks
//! about the texts and tool calls of a request or response, and the call is blocked when a
//! `block` check reaches its threshold. The decisions call goes through the request's
//! `ModelCaller`, so it is admitted, routed and billed under the caller's scopes and hard budgets,
//! and is never guardrailed itself.
//!
//! A text longer than `chunk_chars` is split into overlapping chunks that each get a call, so
//! long inputs are screened whole, and the calls of one instance never exceed
//! `max_concurrent_decision_calls` at once. A check whose answer is missing, not a probability or
//! not for that check counts as unanswered and blocks when its action is `block`. A failed call
//! never allows: the reference implementation's `unreachable_fallback = fail_open` is not offered,
//! and the instance's own failure policy decides what a failed call becomes. Streaming
//! sampling comes from the framework (`stream_policy`, `sampling_rate`), not from this driver.
//! `max_input_chars` is the framework's bound on what reaches a driver, so the chunk size has
//! its own key, `chunk_chars`.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::{BoxFuture, join_all};
use litellm_domain::decisions::openai::MAX_QUESTIONS;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::GuardrailInput;
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, Score, Verdict,
};
use litellm_domain::ids::GuardrailId;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, Metering, ModeSet, ModelCallError,
    ModelCaller, PredicateQuestion, ResolvedGuardrail,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use tokio::sync::Semaphore;

use crate::llm_judge::failure_of;

const DEFAULT_THRESHOLD: f64 = 0.7;
const DEFAULT_CHUNK_CHARS: usize = 24_000;
const DEFAULT_CONCURRENCY: usize = 8;
const MAX_CONCURRENCY: usize = 1_024;
const OVERLAP_CHARS: usize = 2_000;
const BLOCKED_REASON: &str = "Violated decision model guardrail policy";

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Action {
    #[default]
    Block,
    Log,
}

fn default_threshold() -> f64 {
    DEFAULT_THRESHOLD
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckWire {
    name: String,
    instructions: String,
    #[serde(default = "default_threshold")]
    threshold: f64,
    #[serde(default)]
    action: Action,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    decision_model: String,
    checks: Vec<CheckWire>,
    chunk_chars: Option<usize>,
    max_concurrent_decision_calls: Option<usize>,
}

struct Check {
    name: String,
    instructions: String,
    threshold: f64,
    action: Action,
}

struct Settings {
    group: String,
    checks: Vec<Check>,
    chunk_chars: usize,
    concurrency: usize,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if wire.decision_model.is_empty() || wire.decision_model.len() > 256 {
        return Err(invalid("decision_model"));
    }
    if wire.checks.is_empty() || wire.checks.len() > MAX_QUESTIONS {
        return Err(invalid("checks"));
    }
    let checks = wire
        .checks
        .into_iter()
        .map(|check| {
            let valid = DetectionLabel::new(&check.name).is_ok()
                && !check.instructions.trim().is_empty()
                && (0.0..=1.0).contains(&check.threshold);
            valid
                .then_some(Check {
                    name: check.name,
                    instructions: check.instructions,
                    threshold: check.threshold,
                    action: check.action,
                })
                .ok_or_else(|| invalid("checks"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut names: Vec<&str> = checks.iter().map(|check| check.name.as_str()).collect();
    names.sort_unstable();
    names.dedup();
    if names.len() != checks.len() {
        return Err(invalid("checks"));
    }
    let chunk_chars = wire.chunk_chars.unwrap_or(DEFAULT_CHUNK_CHARS);
    if chunk_chars == 0 {
        return Err(invalid("chunk_chars"));
    }
    let concurrency = wire
        .max_concurrent_decision_calls
        .unwrap_or(DEFAULT_CONCURRENCY);
    if concurrency == 0 || concurrency > MAX_CONCURRENCY {
        return Err(invalid("max_concurrent_decision_calls"));
    }
    Ok(Settings {
        group: wire.decision_model,
        checks,
        chunk_chars,
        concurrency,
    })
}

/// Chunks of at most `max_chars` characters that overlap by `min(2000, max_chars / 4)` and
/// together cover the whole text.
fn chunks(text: &str, max_chars: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        return vec![text.to_owned()];
    }
    let step = max_chars - OVERLAP_CHARS.min(max_chars / 4);
    (0..chars.len() - max_chars + step)
        .step_by(step)
        .map(|start| chars.iter().skip(start).take(max_chars).collect())
        .collect()
}

fn tool_call_text(name: &str, arguments: &serde_json::Value) -> Option<String> {
    let arguments = match arguments {
        serde_json::Value::Null => return None,
        serde_json::Value::String(text) => text.clone(),
        other => other.to_string(),
    };
    (!arguments.trim().is_empty()).then(|| format!("{name}({arguments})"))
}

fn texts_of(input: &GuardrailInput) -> Vec<String> {
    let mut texts: Vec<String> = Vec::new();
    let found = input
        .texts
        .iter()
        .map(|text| text.text.clone())
        .filter(|text| !text.trim().is_empty())
        .chain(
            input
                .tool_calls
                .iter()
                .filter_map(|call| tool_call_text(&call.name, &call.arguments)),
        );
    for text in found {
        if !texts.contains(&text) {
            texts.push(text);
        }
    }
    texts
}

struct CheckVerdict<'a> {
    check: &'a Check,
    probability: Option<f64>,
    flagged: bool,
}

fn verdicts<'a>(checks: &'a [Check], responses: &[Vec<Option<f64>>]) -> Vec<CheckVerdict<'a>> {
    checks
        .iter()
        .enumerate()
        .map(|(index, check)| {
            let answers: Vec<Option<f64>> = responses
                .iter()
                .map(|response| response.get(index).copied().flatten())
                .collect();
            let probability = answers.iter().flatten().copied().reduce(f64::max);
            let unanswered = answers.iter().any(Option::is_none);
            let flagged = (unanswered && check.action == Action::Block)
                || probability.is_some_and(|p| p >= check.threshold);
            CheckVerdict {
                check,
                probability,
                flagged,
            }
        })
        .collect()
}

fn intervened(verdicts: &[CheckVerdict<'_>]) -> bool {
    verdicts
        .iter()
        .any(|v| v.flagged && v.check.action == Action::Block)
}

#[derive(Debug, Default)]
pub struct DecisionModelDriver {
    gates: Mutex<BTreeMap<GuardrailId, (usize, Arc<Semaphore>)>>,
}

impl DecisionModelDriver {
    pub fn new() -> Self {
        Self::default()
    }

    fn gate(&self, id: GuardrailId, cap: usize) -> Arc<Semaphore> {
        let mut gates = self.gates.lock().unwrap_or_else(PoisonError::into_inner);
        match gates.get(&id) {
            Some((held, gate)) if *held == cap => Arc::clone(gate),
            _ => {
                let gate = Arc::new(Semaphore::new(cap));
                gates.insert(id, (cap, Arc::clone(&gate)));
                gate
            }
        }
    }
}

async fn ask(
    models: &dyn ModelCaller,
    gate: &Semaphore,
    (group, questions): (&str, &[PredicateQuestion]),
    chunk: String,
) -> Result<Vec<Option<f64>>, ModelCallError> {
    let _permit = gate
        .acquire()
        .await
        .map_err(|_| ModelCallError::Unavailable)?;
    let reply = models.decide(group, chunk, questions.to_vec()).await?;
    if reply.probabilities.len() == questions.len() {
        Ok(reply.probabilities)
    } else {
        Err(ModelCallError::Unavailable)
    }
}

fn report(flagged: &[&CheckVerdict<'_>]) -> Detection {
    let top = flagged
        .iter()
        .filter_map(|v| v.probability)
        .reduce(f64::max)
        .and_then(|p| Score::new(p as f32));
    Detection {
        categories: flagged
            .iter()
            .filter_map(|v| DetectionLabel::new(&v.check.name).ok())
            .collect(),
        score: top,
        entities: Vec::new(),
    }
}

impl GuardrailDriver for DecisionModelDriver {
    fn name(&self) -> &'static str {
        "decision_model"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::DuringCall, Mode::PostCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            flag: true,
            ..Capabilities::default()
        }
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Metered(Metering {
            provider: "gateway".to_owned(),
            model: "model_call".to_owned(),
            units: Vec::new(),
            in_spend: true,
            free_on_failure: false,
            unit_prices: Default::default(),
        })
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let s = settings(cx.cfg).map_err(|_| DriverFailure::Error)?;
            let texts = texts_of(cx.input);
            if texts.is_empty() {
                return Ok(Verdict::Allow);
            }
            let questions: Vec<PredicateQuestion> = s
                .checks
                .iter()
                .map(|check| PredicateQuestion {
                    name: check.name.clone(),
                    instructions: check.instructions.clone(),
                })
                .collect();
            let gate = self.gate(cx.cfg.id, s.concurrency);
            let mut responses: Vec<Vec<Option<f64>>> = Vec::new();
            let mut failed: Option<ModelCallError> = None;
            for text in texts {
                let calls = chunks(&text, s.chunk_chars).into_iter().map(|chunk| {
                    ask(
                        cx.models,
                        gate.as_ref(),
                        (s.group.as_str(), &questions),
                        chunk,
                    )
                });
                for answered in join_all(calls).await {
                    match answered {
                        Ok(response) => responses.push(response),
                        Err(error) => failed = failed.or(Some(error)),
                    }
                }
                if intervened(&verdicts(&s.checks, &responses)) {
                    break;
                }
            }
            let all = verdicts(&s.checks, &responses);
            let flagged: Vec<&CheckVerdict<'_>> = all.iter().filter(|v| v.flagged).collect();
            if !intervened(&all)
                && let Some(error) = failed
            {
                return Err(failure_of(error));
            }
            if intervened(&all) {
                let blocking: Vec<&CheckVerdict<'_>> = flagged
                    .iter()
                    .copied()
                    .filter(|v| v.check.action == Action::Block)
                    .collect();
                let detection = report(&flagged);
                return Ok(Verdict::Block(Blocked {
                    guardrail: self.name().to_owned(),
                    reason: BLOCKED_REASON.to_owned(),
                    categories: report(&blocking).categories,
                    detection: Some(detection),
                    presentation: BlockPresentation::Error {
                        status: BlockStatus::BadRequest,
                    },
                }));
            }
            Ok(if flagged.is_empty() {
                Verdict::Allow
            } else {
                Verdict::Flag(report(&flagged))
            })
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
