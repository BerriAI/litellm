//! `aporia` (§8.20.10): Aporia Guardrails `POST {api_base}/{project_id}/validate`. A request is
//! validated as `prompt` and a response as `response`. `block` blocks, `passthrough` allows.
//! `modify` and `rephrase` carry the revised text in `revised_response`: that is applied to a
//! response of one text in `post_call` and is a failure everywhere else, because the reference
//! does not say what the revised text of a prompt is. An answer without an `action` the driver
//! knows is a failure, never an allow.
//!
//! The call and the answer are from the public REST reference
//! (https://gr-docs.aporia.com/fundamentals/integration/rest-api.md, read 2026-11-21). The key
//! goes in `X-APORIA-API-KEY`. The reference names no error codes, rate limits or size limits.
//! The misspelt environment names of the reference implementation are not read, nothing here
//! reads the environment. Unverified: what happens when `validation_target` is left out (the
//! driver always sends it), the host of a self-hosted deployment (`api_base` is required for
//! it), how a response is validated without its prompt, and billing (none is reported).

use futures_util::future::BoxFuture;
use http::header::HeaderName;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::Direction;
use litellm_domain::guardrails::verdict::{GuardrailEdits, TextEdit, Verdict};
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    blocked, checked_base, json_answer, secret, send_json,
};
use litellm_infra_guardrails_core::vendor_http::{endpoint, secret_header_value};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::chat::messages;

const CATEGORY: &str = "aporia";
const KEY_HEADER: &str = "x-aporia-api-key";
const API_KEY: &str = "api_key";
const PROJECT_MAX: usize = 128;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    project_id: String,
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    project_id: String,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    let id_ok = !wire.project_id.is_empty()
        && wire.project_id.len() <= PROJECT_MAX
        && wire
            .project_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    if !id_ok {
        return Err(invalid("project_id"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::Aporia.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        project_id: wire.project_id,
    })
}

enum Action {
    Passthrough,
    Block,
    Revised(String),
}

fn action_of(answer: &Value) -> Option<Action> {
    match answer.get("action")?.as_str()? {
        "passthrough" => Some(Action::Passthrough),
        "block" => Some(Action::Block),
        "modify" | "rephrase" => Some(Action::Revised(
            answer.get("revised_response")?.as_str()?.to_owned(),
        )),
        _ => None,
    }
}

#[derive(Debug, Default)]
pub struct AporiaDriver;

impl AporiaDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for AporiaDriver {
    fn name(&self) -> &'static str {
        "aporia"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall, Mode::DuringCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            modify: true,
            ..Capabilities::default()
        }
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
            let chat = messages(cx.input, "other");
            if chat.is_empty() {
                return Ok(Verdict::Allow);
            }
            let texts: Vec<_> = cx
                .input
                .texts
                .iter()
                .filter(|t| !t.text.is_empty())
                .collect();
            let body = match cx.input.direction {
                Direction::Request => json!({
                    "messages": chat, "validation_target": "prompt", "explain": false,
                }),
                Direction::Response => json!({
                    "messages": chat,
                    "validation_target": "response",
                    "response": texts.iter().map(|t| t.text.as_str()).collect::<Vec<_>>().join("\n\n"),
                    "explain": false,
                }),
            };
            let url = endpoint(&s.base, &format!("/{}/validate", s.project_id))?;
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let headers = vec![(
                HeaderName::from_static(KEY_HEADER),
                secret_header_value(key)?,
            )];
            let response = send_json(cx.egress, &url, headers, &body).await?;
            match action_of(&json_answer(&response)?).ok_or(DriverFailure::Error)? {
                Action::Passthrough => Ok(Verdict::Allow),
                Action::Block => Ok(blocked(self.name(), CATEGORY)),
                Action::Revised(text) => match (cx.mode, cx.input.direction, texts.as_slice()) {
                    (Mode::PostCall, Direction::Response, [only]) => {
                        Ok(Verdict::Modify(GuardrailEdits {
                            texts: vec![TextEdit {
                                path: only.path.clone(),
                                span: None,
                                replacement: text,
                            }],
                            ..GuardrailEdits::default()
                        }))
                    }
                    _ => Err(DriverFailure::Error),
                },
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
