//! `cisco_ai_defense` (§8.20.10): Cisco AI Defense inspection `POST {api_base}/api/v1/inspect/chat`.
//! The conversation goes out as `messages` with the instance's `config` (a list of rule names, or
//! an integration profile: the reference requires one of them). The verdict is `is_safe`: false
//! blocks (`on_flagged = block`, the default) or only flags (`monitor`). An answer without a
//! boolean `is_safe` is a failure, never an allow. The reference implementation decided on an
//! `action` field the vendor does not document (a missing one meant allow), so it is not read,
//! and neither is the sanitized text it looked for: no rewrite is applied.
//!
//! The call and the answer are from the public reference
//! (https://developer.cisco.com/docs/ai-defense-inspection/inspect-conversations/, read
//! 2026-11-21). The key goes in `X-Cisco-AI-Defense-API-Key`; the region is part of the host
//! (`api_base`, the US host is the default). The MCP endpoint is not in the pages read and is not
//! implemented. Unverified: the status codes beyond 401 and 500, size and rate limits, and
//! billing (none is reported).

use futures_util::future::BoxFuture;
use http::header::HeaderName;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    blocked, checked_base, flagged, json_answer, secret, send_json,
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

const CATEGORY: &str = "cisco_ai_defense";
const KEY_HEADER: &str = "x-cisco-ai-defense-api-key";
const API_KEY: &str = "api_key";
const ID_MAX: usize = 128;

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
enum Rule {
    #[serde(rename = "Code Detection")]
    CodeDetection,
    Harassment,
    #[serde(rename = "Hate Speech")]
    HateSpeech,
    #[serde(rename = "PCI")]
    Pci,
    #[serde(rename = "PHI")]
    Phi,
    #[serde(rename = "PII")]
    Pii,
    #[serde(rename = "Prompt Injection")]
    PromptInjection,
    Profanity,
    #[serde(rename = "Sexual Content & Exploitation")]
    SexualContent,
    #[serde(rename = "Social Division & Polarization")]
    SocialDivision,
    #[serde(rename = "Violence & Public Safety Threats")]
    Violence,
}

impl Rule {
    fn name(self) -> &'static str {
        match self {
            Rule::CodeDetection => "Code Detection",
            Rule::Harassment => "Harassment",
            Rule::HateSpeech => "Hate Speech",
            Rule::Pci => "PCI",
            Rule::Phi => "PHI",
            Rule::Pii => "PII",
            Rule::PromptInjection => "Prompt Injection",
            Rule::Profanity => "Profanity",
            Rule::SexualContent => "Sexual Content & Exploitation",
            Rule::SocialDivision => "Social Division & Polarization",
            Rule::Violence => "Violence & Public Safety Threats",
        }
    }
}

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
    #[serde(default)]
    enabled_rules: Vec<Rule>,
    integration_profile_id: Option<String>,
    integration_profile_version: Option<String>,
    #[serde(default)]
    on_flagged: OnFlagged,
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    config: Value,
    on_flagged: OnFlagged,
}

fn id_ok(id: &str) -> bool {
    !id.is_empty() && id.len() <= ID_MAX
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    let config = match (&wire.integration_profile_id, wire.enabled_rules.is_empty()) {
        (Some(id), true) if id_ok(id) => {
            let mut map = serde_json::Map::new();
            map.insert("integration_profile_id".to_owned(), json!(id));
            match &wire.integration_profile_version {
                Some(version) if id_ok(version) => {
                    map.insert("integration_profile_version".to_owned(), json!(version));
                }
                Some(_) => return Err(invalid("integration_profile_version")),
                None => {}
            }
            Value::Object(map)
        }
        (None, false) if wire.integration_profile_version.is_none() => {
            let rules: Vec<Value> = wire
                .enabled_rules
                .iter()
                .map(|rule| json!({ "rule_name": rule.name() }))
                .collect();
            json!({ "enabled_rules": rules })
        }
        _ => return Err(invalid("enabled_rules")),
    };
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::CiscoAiDefense.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        config,
        on_flagged: wire.on_flagged,
    })
}

#[derive(Debug, Default)]
pub struct CiscoAiDefenseDriver;

impl CiscoAiDefenseDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for CiscoAiDefenseDriver {
    fn name(&self) -> &'static str {
        "cisco_ai_defense"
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
            let body = json!({ "messages": chat, "config": s.config });
            let url = endpoint(&s.base, "/api/v1/inspect/chat")?;
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let headers = vec![(
                HeaderName::from_static(KEY_HEADER),
                secret_header_value(key)?,
            )];
            let response = send_json(cx.egress, &url, headers, &body).await?;
            let answer = json_answer(&response)?;
            match (answer.get("is_safe").and_then(Value::as_bool), s.on_flagged) {
                (Some(true), _) => Ok(Verdict::Allow),
                (Some(false), OnFlagged::Block) => Ok(blocked(self.name(), CATEGORY)),
                (Some(false), OnFlagged::Monitor) => Ok(flagged(CATEGORY)),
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
