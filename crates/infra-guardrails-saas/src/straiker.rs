//! `straiker` (§8.20.10): Straiker Defend webhook `POST {api_base}/api/v1/detect/webhook` with
//! the key as a bearer token and `X-Straiker-Webhook-Format: litellm`. The call is the v1
//! envelope: a request is `event.type` `pre_call` with its texts in `request`, a response is
//! `post_call` with its texts in `response` and an empty `request`; `application.source` is the
//! instance's `default_app`, `context.call_surface` is `unknown` and `identity` is empty (no
//! caller identity leaves the gateway). `action` decides: `NONE` allows, `BLOCKED` blocks,
//! `GUARDRAIL_INTERVENED` rewrites the texts with the answer's `texts` when it has exactly one per
//! text sent and is a failure otherwise. An answer without one of the three actions is a failure
//! (the reference reads a missing action as `NONE`). A body above `max_payload_bytes` (524288 by
//! default) is a failure before anything is sent. A v3 key (`sk_agt_` prefix) is refused: the v3
//! route relays the client's provider bodies and headers, which is not implemented.
//!
//! The wire is from the reference implementation
//! (litellm/proxy/guardrails/guardrail_hooks/straiker/straiker.py and
//! litellm/types/proxy/guardrails/guardrail_hooks/straiker.py, read 2026-11-25); the vendor
//! documentation is behind a login. Retries, custom headers, the metadata bag, usage and the
//! structured messages, tools and tool calls of the envelope are not sent. Unverified: rate limits
//! and whether the service accepts the trimmed envelope.

use futures_util::future::BoxFuture;
use http::header::{AUTHORIZATION, HeaderName, HeaderValue};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::Direction;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    bearer_header, blocked, checked_base, json_answer, secret, send_json,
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

use crate::chat::{correlation_id, edits_verdict, positional_rewrite};

const CATEGORY: &str = "straiker";
const API_KEY: &str = "api_key";
const V3_KEY_PREFIX: &str = "sk_agt_";
const DEFAULT_APP: &str = "LiteLLM Gateway";
const DEFAULT_MAX_PAYLOAD: usize = 524_288;
const APP_MAX: usize = 128;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: Option<String>,
    default_app: Option<String>,
    max_payload_bytes: Option<usize>,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    app: String,
    max_payload: usize,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    let key = secret(cfg, API_KEY).ok_or_else(|| invalid("secrets.api_key"))?;
    if key.expose().starts_with(V3_KEY_PREFIX) {
        return Err(invalid("secrets.api_key"));
    }
    let app = wire.default_app.unwrap_or_else(|| DEFAULT_APP.to_owned());
    if app.trim().is_empty() || app.len() > APP_MAX {
        return Err(invalid("default_app"));
    }
    let max_payload = wire.max_payload_bytes.unwrap_or(DEFAULT_MAX_PAYLOAD);
    if max_payload == 0 {
        return Err(invalid("max_payload_bytes"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::Straiker.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        app,
        max_payload,
    })
}

#[derive(Debug, Default)]
pub struct StraikerDriver;

impl StraikerDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for StraikerDriver {
    fn name(&self) -> &'static str {
        "straiker"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall])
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
            if cx.input.texts.iter().all(|t| t.text.is_empty()) {
                return Ok(Verdict::Allow);
            }
            let texts: Vec<&str> = cx.input.texts.iter().map(|t| t.text.as_str()).collect();
            let (kind, content) = match cx.input.direction {
                Direction::Request => ("pre_call", json!({ "texts": texts, "images": [] })),
                Direction::Response => ("post_call", json!({ "texts": texts, "images": [] })),
            };
            let mut envelope = json!({
                "schema_version": "1",
                "event": {
                    "type": kind,
                    "id": format!("{}:{kind}", correlation_id(cx)),
                    "stream": { "phase": "none" },
                },
                "context": { "call_surface": "unknown" },
                "identity": {},
                "application": { "source": s.app },
            });
            if let Some(map) = envelope.as_object_mut() {
                match cx.input.direction {
                    Direction::Request => {
                        map.insert("request".to_owned(), content);
                    }
                    Direction::Response => {
                        map.insert("request".to_owned(), json!({ "texts": [], "images": [] }));
                        map.insert("response".to_owned(), content);
                    }
                }
            }
            let size = serde_json::to_vec(&envelope)
                .map_err(|_| DriverFailure::Error)?
                .len();
            if size > s.max_payload {
                return Err(DriverFailure::Error);
            }
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let url = endpoint(&s.base, "/api/v1/detect/webhook")?;
            let headers = vec![
                (AUTHORIZATION, bearer_header(key)?),
                (
                    HeaderName::from_static("x-straiker-webhook-format"),
                    HeaderValue::from_static("litellm"),
                ),
            ];
            let response = send_json(cx.egress, &url, headers, &envelope).await?;
            let answer = json_answer(&response)?;
            match answer.get("action").and_then(Value::as_str) {
                Some("NONE") => Ok(Verdict::Allow),
                Some("BLOCKED") => Ok(blocked(self.name(), CATEGORY)),
                Some("GUARDRAIL_INTERVENED") => {
                    let new = positional_rewrite(answer.get("texts"), &cx.input.texts)
                        .ok_or(DriverFailure::Error)?;
                    Ok(edits_verdict(cx.mode, CATEGORY, &cx.input.texts, new))
                }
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
