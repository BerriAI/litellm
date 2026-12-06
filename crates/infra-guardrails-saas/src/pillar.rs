//! `pillar` (§8.20.10): Pillar Security `POST {api_base}/api/v1/protect` with the key as a
//! bearer token. The conversation goes out as chat messages with no tools, the metadata
//! `{"source": "litellm"}` and the model and provider as `unknown` (the gateway keeps neither
//! name). `flagged` decides, by the instance's `on_flagged`: `block` (the default) blocks,
//! `monitor` only flags, `mask` rewrites the texts with `masked_session_messages` when the
//! answer has exactly one message per message sent and is a failure when it has not. An answer
//! without a boolean `flagged` is a failure (the reference reads it as not flagged). The
//! reference's `plr_async` and `plr_persist` headers are not sent: an asynchronous scan carries no
//! verdict and a persisted session keeps the content at the vendor.
//!
//! The wire is from the reference implementation
//! (litellm/proxy/guardrails/guardrail_hooks/pillar/pillar.py, read 2026-11-25); the vendor
//! documentation is behind a login. The reference's `monitor` default is not carried over. The
//! user id, session id and the `x-litellm-*` context headers of the reference are not sent.
//! Unverified: rate limits, and whether the service needs the model and provider names.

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

use crate::chat::{edits_verdict, messages};

const CATEGORY: &str = "pillar";
const API_KEY: &str = "api_key";

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum OnFlagged {
    #[default]
    Block,
    Monitor,
    Mask,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: Option<String>,
    #[serde(default)]
    on_flagged: OnFlagged,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    on_flagged: OnFlagged,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::Pillar.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        on_flagged: wire.on_flagged,
    })
}

fn masked(answer: &Value, sent: usize) -> Option<Vec<String>> {
    let list = answer.get("masked_session_messages")?.as_array()?;
    if list.len() != sent {
        return None;
    }
    list.iter()
        .map(|m| m.get("content")?.as_str().map(str::to_owned))
        .collect()
}

#[derive(Debug, Default)]
pub struct PillarDriver;

impl PillarDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for PillarDriver {
    fn name(&self) -> &'static str {
        "pillar"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall, Mode::DuringCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            modify: true,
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
            let texts: Vec<_> = cx
                .input
                .texts
                .iter()
                .filter(|t| !t.text.is_empty())
                .cloned()
                .collect();
            let chat = messages(cx.input, "user");
            if chat.is_empty() {
                return Ok(Verdict::Allow);
            }
            let body = json!({
                "messages": chat,
                "tools": [],
                "metadata": { "source": "litellm" },
                "model": "unknown",
                "provider": "unknown",
            });
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let url = endpoint(&s.base, "/api/v1/protect")?;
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
                (Some(true), OnFlagged::Mask) => {
                    if cx.input.structured_messages.is_some() || chat.len() != texts.len() {
                        return Err(DriverFailure::Error);
                    }
                    let new = masked(&answer, chat.len()).ok_or(DriverFailure::Error)?;
                    Ok(edits_verdict(cx.mode, CATEGORY, &texts, new))
                }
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
