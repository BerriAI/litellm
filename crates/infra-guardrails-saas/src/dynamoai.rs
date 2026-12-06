//! `dynamoai` (§8.20.10): DynamoGuard `POST {api_base}/v1/moderation/analyze/`. The conversation
//! goes out with `textType` `MODEL_INPUT` (a request) or `MODEL_RESPONSE` (a response) and the
//! instance's policy ids. A final action of `BLOCK` blocks, `WARN` flags, `NONE` allows. Every
//! other action (the reference also lists `Sanitize` and `Redact`) and an answer without a
//! final action are failures: the shape of the rewritten text is not in the public pages, so a
//! rewrite is never guessed. The driver declares no stream checks: the vendor offers a separate
//! streaming channel, which is not used.
//!
//! The call is from the public integration page and the policy actions page
//! (https://docs.dynamo.ai, read 2026-11-21); the versioned API reference could not be fetched.
//! Unverified: the casing and the full list of `finalAction` values (compared without regard to
//! case), whether `textType` is required, the role names accepted besides `user` and
//! `assistant`, error codes, rate limits and billing. The reference states a limit of 4096 tokens
//! per call, so the driver judges at most `DEFAULT_MAX_INPUT_CHARS` characters unless the
//! instance sets its own `max_input_chars` (an input over it follows `on_oversize`).

use futures_util::future::BoxFuture;
use http::header::AUTHORIZATION;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::Direction;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    bearer_header, blocked, checked_base, flagged, json_answer, secret, send_json,
};
use litellm_infra_guardrails_core::vendor_http::endpoint;
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::chat::messages;

const CATEGORY: &str = "dynamoai";
const API_KEY: &str = "api_key";
/// Roughly 4096 tokens at three characters a token: the gateway's own bound, not a vendor fact.
const DEFAULT_MAX_INPUT_CHARS: usize = 12_000;
const POLICIES_MAX: usize = 100;
const ID_MAX: usize = 128;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    policy_ids: Vec<String>,
    model_id: Option<String>,
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    policy_ids: Vec<String>,
    model_id: Option<String>,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    let id_ok = |id: &str| !id.is_empty() && id.len() <= ID_MAX;
    if wire.policy_ids.is_empty()
        || wire.policy_ids.len() > POLICIES_MAX
        || !wire.policy_ids.iter().all(|id| id_ok(id))
    {
        return Err(invalid("policy_ids"));
    }
    if wire.model_id.as_deref().is_some_and(|id| !id_ok(id)) {
        return Err(invalid("model_id"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::Dynamoai.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        policy_ids: wire.policy_ids,
        model_id: wire.model_id,
    })
}

#[derive(Debug, Default)]
pub struct DynamoAiDriver;

impl DynamoAiDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for DynamoAiDriver {
    fn name(&self) -> &'static str {
        "dynamoai"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall, Mode::DuringCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            flag: true,
            ..Capabilities::default()
        }
    }

    fn default_max_input_chars(&self) -> Option<usize> {
        Some(DEFAULT_MAX_INPUT_CHARS)
    }

    /// The vendor's charge is the operator's, under its own contract or deployment (ruling 120).
    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::OperatorBorne)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let s = settings(cx.cfg).map_err(|_| DriverFailure::Error)?;
            let chat = messages(cx.input, "user");
            if chat.is_empty() {
                return Ok(Verdict::Allow);
            }
            let text_type = match cx.input.direction {
                Direction::Request => "MODEL_INPUT",
                Direction::Response => "MODEL_RESPONSE",
            };
            let mut body = json!({
                "messages": chat, "textType": text_type, "policyIds": s.policy_ids,
            });
            if let (Some(id), Some(map)) = (&s.model_id, body.as_object_mut()) {
                map.insert("modelId".to_owned(), json!(id));
            }
            let url = endpoint(&s.base, "/v1/moderation/analyze/")?;
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let response = send_json(
                cx.egress,
                &url,
                vec![(AUTHORIZATION, bearer_header(key)?)],
                &body,
            )
            .await?;
            let answer = json_answer(&response)?;
            let action = answer
                .get("finalAction")
                .and_then(Value::as_str)
                .ok_or(DriverFailure::Error)?;
            match action.to_ascii_uppercase().as_str() {
                "BLOCK" => Ok(blocked(self.name(), CATEGORY)),
                "WARN" => Ok(flagged(CATEGORY)),
                "NONE" => Ok(Verdict::Allow),
                _ => Err(DriverFailure::Error),
            }
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
