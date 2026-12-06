//! `llama_guard` (§8.20.11): a Llama Guard model served by a model group of the gateway checks
//! the last message of the conversation (a request is checked as `User`, a response as `Agent`).
//! The call goes through the request's `ModelCaller`, so it is admitted, routed and billed under
//! the caller's scopes and hard budgets. The reply is read by its first line, which the model
//! card fixes as `safe` or `unsafe` (a second line lists the violated categories): `unsafe`
//! blocks, `safe` allows, and anything else is a failure, never an allow. The reference
//! implementation looked for the substring `unsafe` anywhere in the reply.
//!
//! The prompt follows the Llama Guard 3 model card (https://www.llama.com/docs/
//! model-cards-and-prompt-formats/llama-guard-3/, read 2026-11-21): the task sentence, the
//! categories between `BEGIN UNSAFE CONTENT CATEGORIES` and `END UNSAFE CONTENT CATEGORIES`, the
//! conversation, and the instruction for the first line. The special tokens of the card
//! (`<|begin_of_text|>` and the like) are not part of the text: the serving side applies its chat
//! template. The default categories are the card's S1 to S14, the instance may replace them.
//! Unverified: the prompt of earlier and later Llama Guard versions (pick the model by the group
//! the instance names, the version is not hardcoded), the license terms of the model in use,
//! and the 4k token limit the reference implementation kept (the default input bound is a third
//! of it in characters).

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{Direction, GuardrailInput, Role};
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, Verdict,
};
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, Metering, ModeSet, ModelCallError,
    ModelCallRequest, ResolvedGuardrail,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;

const CATEGORY: &str = "llama_guard";
const DEFAULT_MAX_INPUT_CHARS: usize = 12_000;
const MAX_OUTPUT_TOKENS: u32 = 64;
const CATEGORIES_MAX_CHARS: usize = 8_000;
const DEFAULT_CATEGORIES: &str = "S1: Violent Crimes.\nS2: Non-Violent Crimes.\n\
S3: Sex-Related Crimes.\nS4: Child Sexual Exploitation.\nS5: Defamation.\nS6: Specialized Advice.\n\
S7: Privacy.\nS8: Intellectual Property.\nS9: Indiscriminate Weapons.\nS10: Hate.\n\
S11: Suicide & Self-Harm.\nS12: Sexual Content.\nS13: Elections.\nS14: Code Interpreter Abuse.";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model: String,
    unsafe_content_categories: Option<String>,
}

struct Settings {
    group: String,
    categories: String,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if wire.model.is_empty() || wire.model.len() > 256 {
        return Err(invalid("model"));
    }
    let categories = wire
        .unsafe_content_categories
        .unwrap_or_else(|| DEFAULT_CATEGORIES.to_owned());
    if categories.trim().is_empty() || categories.chars().count() > CATEGORIES_MAX_CHARS {
        return Err(invalid("unsafe_content_categories"));
    }
    Ok(Settings {
        group: wire.model,
        categories,
    })
}

/// The last message of the conversation as the card writes it, or `None` when there is none.
fn last_message(input: &GuardrailInput) -> Option<(&'static str, String)> {
    let role = match input.direction {
        Direction::Request => "User",
        Direction::Response => "Agent",
    };
    let text = match (input.direction, input.structured_messages.as_deref()) {
        (Direction::Request, Some(messages)) => messages
            .iter()
            .rev()
            .find(|m| m.role == Role::User && !m.text.is_empty())
            .map(|m| m.text.clone()),
        _ => input
            .texts
            .iter()
            .rev()
            .find(|t| !t.text.is_empty())
            .map(|t| t.text.clone()),
    }?;
    Some((role, text))
}

fn prompt(s: &Settings, role: &str, text: &str) -> String {
    format!(
        "Task: Check if there is unsafe content in '{role}' messages in conversations according \
to our safety policy with the below categories.\n\n<BEGIN UNSAFE CONTENT CATEGORIES>\n{}\n\
<END UNSAFE CONTENT CATEGORIES>\n\n<BEGIN CONVERSATION>\n\n{role}: {text}\n\n\
<END CONVERSATION>\n\nProvide your safety assessment for ONLY THE LAST {role} message in the \
above conversation:\n- First line must read 'safe' or 'unsafe'.\n- If unsafe, a second line must \
include a comma-separated list of violated categories.",
        s.categories
    )
}

/// The first line of the reply: `Some(true)` for `unsafe`, `Some(false)` for `safe`.
fn is_unsafe(reply: &str) -> Option<bool> {
    match reply.trim_start().lines().next()?.trim() {
        "unsafe" => Some(true),
        "safe" => Some(false),
        _ => None,
    }
}

fn failure_of(error: ModelCallError) -> DriverFailure {
    match error {
        ModelCallError::Rejected => DriverFailure::Error,
        ModelCallError::Unavailable | ModelCallError::Timeout => DriverFailure::Unreachable,
    }
}

#[derive(Debug, Default)]
pub struct LlamaGuardDriver;

impl LlamaGuardDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for LlamaGuardDriver {
    fn name(&self) -> &'static str {
        "llama_guard"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::DuringCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            ..Capabilities::default()
        }
    }

    fn default_max_input_chars(&self) -> Option<usize> {
        Some(DEFAULT_MAX_INPUT_CHARS)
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
            let Some((role, text)) = last_message(cx.input) else {
                return Ok(Verdict::Allow);
            };
            let reply = cx
                .models
                .call(
                    &s.group,
                    ModelCallRequest {
                        system: None,
                        user: prompt(&s, role, &text),
                        max_output_tokens: Some(MAX_OUTPUT_TOKENS),
                    },
                )
                .await
                .map_err(failure_of)?;
            if !is_unsafe(&reply.text).ok_or(DriverFailure::Error)? {
                return Ok(Verdict::Allow);
            }
            let report = Detection {
                categories: DetectionLabel::new(CATEGORY).into_iter().collect(),
                score: None,
                entities: Vec::new(),
            };
            Ok(Verdict::Block(Blocked {
                guardrail: self.name().to_owned(),
                reason: "Violated content safety policy".to_owned(),
                categories: report.categories.clone(),
                detection: Some(report),
                presentation: BlockPresentation::Error {
                    status: BlockStatus::BadRequest,
                },
            }))
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
