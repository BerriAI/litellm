//! `lakera_v2` (§8.20.10): Lakera Guard `POST {api_base}/v2/guard`. The conversation goes out as
//! chat messages (with the instance's `project_id` when it names one) and `flagged` decides:
//! `on_flagged = block` (the default) blocks, `monitor` only flags. An answer without a boolean
//! `flagged` is a failure, never an allow. A Lakera project in detect mode answers
//! `flagged: false` whatever it found, so a project meant to block must be in enforce mode. The
//! legacy `/v1/prompt_injection` endpoint is not implemented (its reference pages are gone).
//!
//! The call is from the public API reference
//! (https://docs.lakera.ai/api-reference/lakera-api/guard/screen-content, read 2026-11-21).
//! Masking of the flagged spans is not implemented: the reference does not say whether the
//! offsets of `payload` are code points or bytes. Unverified: request size limits, rate limits
//! and billing (the answer reports no usage). The regional hosts of the reference
//! (`eu.`, `us.`, `ap-southeast-1.`) are reached through `api_base`.

use futures_util::future::BoxFuture;
use http::header::AUTHORIZATION;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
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

const CATEGORY: &str = "lakera";
const API_KEY: &str = "api_key";
const PROJECT_MAX: usize = 128;

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum OnFlagged {
    #[default]
    Block,
    Monitor,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    project_id: Option<String>,
    #[serde(default)]
    on_flagged: OnFlagged,
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    project_id: Option<String>,
    on_flagged: OnFlagged,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    if wire
        .project_id
        .as_deref()
        .is_some_and(|id| id.is_empty() || id.len() > PROJECT_MAX)
    {
        return Err(invalid("project_id"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::LakeraV2.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        project_id: wire.project_id,
        on_flagged: wire.on_flagged,
    })
}

#[derive(Debug, Default)]
pub struct LakeraV2Driver;

impl LakeraV2Driver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for LakeraV2Driver {
    fn name(&self) -> &'static str {
        "lakera_v2"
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
            let mut body = json!({ "messages": chat });
            if let (Some(id), Some(map)) = (&s.project_id, body.as_object_mut()) {
                map.insert("project_id".to_owned(), json!(id));
            }
            let url = endpoint(&s.base, "/v2/guard")?;
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let response = send_json(
                cx.egress,
                &url,
                vec![(AUTHORIZATION, bearer_header(key)?)],
                &body,
            )
            .await?;
            let answer = json_answer(&response)?;
            match (answer.get("flagged").and_then(Value::as_bool), s.on_flagged) {
                (Some(false), _) => Ok(Verdict::Allow),
                (Some(true), OnFlagged::Block) => Ok(blocked(self.name(), CATEGORY)),
                (Some(true), OnFlagged::Monitor) => Ok(flagged(CATEGORY)),
                (None, _) => Err(DriverFailure::Error),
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
