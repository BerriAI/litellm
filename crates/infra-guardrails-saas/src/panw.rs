//! `panw_prisma_airs` (§8.20.10): Palo Alto Prisma AIRS AI Runtime API Intercept
//! `POST {api_base}/v1/scan/sync/request`. The texts go out as `contents`, each stretch of at
//! most 10 000 characters (a request) or 20 000 characters (a response), the vendor's limits,
//! as the `prompt` or the `response` of one content item, in one call under the instance's
//! `ai_profile`. The answer's `action` is the action the profile configures: `allow` allows
//! (with `category: malicious` it is a Flag: a threat was found and the profile does not block
//! it), `block` blocks. Any other or a missing action is a failure, never an allow. The masked
//! text the vendor returns for some DLP blocks is not applied.
//!
//! The call and the answer are from the public API reference (https://pan.dev/prisma-airs/api,
//! read 2026-11-21). The key goes in `x-pan-token`; the region is part of the host (`api_base`,
//! the US host is the default). The reference implementation's extra metadata keys and
//! `tool_event` are not in the reference and are not sent. Unverified: whether `tr_id` and
//! `ai_profile` are required (both are sent), the full set of `action` values, the OAuth bearer
//! alternative (not implemented), and billing (the quota is per call and nothing is reported).

use futures_util::future::BoxFuture;
use http::header::HeaderName;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{Direction, TextRef};
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    blocked, checked_base, flagged, json_answer, pieces, secret, send_json,
};
use litellm_infra_guardrails_core::vendor_http::{endpoint, secret_header_value};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

const CATEGORY: &str = "panw_prisma_airs";
const KEY_HEADER: &str = "x-pan-token";
const API_KEY: &str = "api_key";
const PROMPT_CHARS: usize = 10_000;
const RESPONSE_CHARS: usize = 20_000;
const NAME_MAX: usize = 128;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    profile_name: Option<String>,
    profile_id: Option<String>,
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    profile: Value,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    let name_ok = |name: &str| !name.is_empty() && name.len() <= NAME_MAX;
    let profile = match (&wire.profile_name, &wire.profile_id) {
        (Some(name), None) if name_ok(name) => json!({ "profile_name": name }),
        (None, Some(id)) if name_ok(id) => json!({ "profile_id": id }),
        _ => return Err(invalid("profile_name")),
    };
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::PanwPrismaAirs.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        profile,
    })
}

#[derive(Debug, Default)]
pub struct PanwPrismaAirsDriver;

impl PanwPrismaAirsDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for PanwPrismaAirsDriver {
    fn name(&self) -> &'static str {
        "panw_prisma_airs"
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
            let texts: Vec<&TextRef> = cx
                .input
                .texts
                .iter()
                .filter(|t| !t.text.is_empty())
                .collect();
            let (field, max) = match cx.input.direction {
                Direction::Request => ("prompt", PROMPT_CHARS),
                Direction::Response => ("response", RESPONSE_CHARS),
            };
            let contents: Vec<Value> = pieces(&texts, max)
                .into_iter()
                .map(|piece| {
                    let mut item = Map::new();
                    item.insert(field.to_owned(), Value::String(piece.body));
                    Value::Object(item)
                })
                .collect();
            if contents.is_empty() {
                return Ok(Verdict::Allow);
            }
            let body = json!({
                "tr_id": format!("{}-{}", cx.cfg.id, cx.now.as_nanosecond()),
                "ai_profile": s.profile,
                "contents": contents,
            });
            let url = endpoint(&s.base, "/v1/scan/sync/request")?;
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let headers = vec![(
                HeaderName::from_static(KEY_HEADER),
                secret_header_value(key)?,
            )];
            let response = send_json(cx.egress, &url, headers, &body).await?;
            let answer = json_answer(&response)?;
            match answer.get("action").and_then(Value::as_str) {
                Some("block") => Ok(blocked(self.name(), CATEGORY)),
                Some("allow")
                    if answer.get("category").and_then(Value::as_str) == Some("malicious") =>
                {
                    Ok(flagged(CATEGORY))
                }
                Some("allow") => Ok(Verdict::Allow),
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
