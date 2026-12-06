//! `akto` (§8.20.10): Akto Guardrails API `POST {api_base}/api/http-proxy` with the three
//! documented query flags. The call is sent as the mirrored HTTP exchange the API takes (every
//! field a string, the payloads stringified): a request fills the request payload, a response
//! the response payload. The answer carries `Allowed`; when it is false the `behaviour` decides:
//! `block`, a missing or an unknown behaviour and `human_approval` block (the reference says an
//! unknown behaviour is a block, and the approval poll is not implemented, so a held request is
//! refused instead of waved through), `alert` and the legacy `warn` only flag. `Allowed: true`
//! with `Modified: true` is a failure, never an allow: the rewritten payload format is not in
//! the reference. A missing `guardrailsResult` is a failure.
//!
//! The call and the answer are from the public reference
//! (https://ai-security-docs.akto.io/agentic-guardrails/overview/guardrails-api, read
//! 2026-11-21). The host is the account's own (`api_base` is required), the token goes in the
//! `authorization` header as is. The nested `requestResult` and `responseResult` that come with
//! both flags are read for the direction of the call. Unverified: error codes and bodies, size
//! and rate limits, the mirrored path and payload layout the vendor expects from a gateway, the
//! approval poll interval, and billing (none is reported). File checks, the human approval poll
//! and the other routes of the reference are not implemented.

use futures_util::future::BoxFuture;
use http::header::{AUTHORIZATION, HeaderValue};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::Direction;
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

const CATEGORY: &str = "akto";
const API_KEY: &str = "api_key";
const DEFAULT_ACCOUNT: &str = "1000000";
const DEFAULT_VXLAN: &str = "0";
const ID_MAX: usize = 32;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: String,
    account_id: Option<String>,
    vxlan_id: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    account_id: String,
    vxlan_id: String,
}

fn digits(name: &str, value: String) -> Result<String, ConfigError> {
    if !value.is_empty() && value.len() <= ID_MAX && value.bytes().all(|b| b.is_ascii_digit()) {
        Ok(value)
    } else {
        Err(invalid(name))
    }
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    Ok(Settings {
        base: checked_base(&wire.api_base, wire.allow_insecure_http)?,
        account_id: digits(
            "account_id",
            wire.account_id
                .unwrap_or_else(|| DEFAULT_ACCOUNT.to_owned()),
        )?,
        vxlan_id: digits(
            "vxlan_id",
            wire.vxlan_id.unwrap_or_else(|| DEFAULT_VXLAN.to_owned()),
        )?,
    })
}

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Allowed,
    Block,
    Alert,
}

fn field<'a>(node: &'a Value, names: [&str; 2]) -> Option<&'a Value> {
    names.iter().find_map(|name| node.get(*name))
}

fn outcome_of(answer: &Value, direction: Direction) -> Option<Outcome> {
    let result = answer.get("data")?.get("guardrailsResult")?;
    let nested = match direction {
        Direction::Request => "requestResult",
        Direction::Response => "responseResult",
    };
    let result = result.get(nested).unwrap_or(result);
    let allowed = field(result, ["Allowed", "allowed"])?.as_bool()?;
    if allowed {
        let modified = field(result, ["Modified", "modified"])
            .and_then(Value::as_bool)
            .unwrap_or(false);
        return (!modified).then_some(Outcome::Allowed);
    }
    Some(match result.get("behaviour").and_then(Value::as_str) {
        Some("alert" | "warn") => Outcome::Alert,
        _ => Outcome::Block,
    })
}

#[derive(Debug, Default)]
pub struct AktoDriver;

impl AktoDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for AktoDriver {
    fn name(&self) -> &'static str {
        "akto"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall])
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
            let text = cx
                .input
                .texts
                .iter()
                .filter(|t| !t.text.is_empty())
                .map(|t| t.text.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            if text.is_empty() {
                return Ok(Verdict::Allow);
            }
            let payload = json!({ "body": text }).to_string();
            let (request, response) = match cx.input.direction {
                Direction::Request => (payload, json!({ "body": "" }).to_string()),
                Direction::Response => (json!({ "body": "" }).to_string(), payload),
            };
            let host = s.base.host_str().unwrap_or_default();
            let body = json!({
                "path": "/",
                "requestHeaders": json!({ "host": host }).to_string(),
                "responseHeaders": "{}",
                "method": "POST",
                "requestPayload": request,
                "responsePayload": response,
                "ip": "127.0.0.1",
                "time": cx.now.as_millisecond().to_string(),
                "statusCode": "200",
                "type": null,
                "status": "200",
                "akto_account_id": s.account_id,
                "akto_vxlan_id": s.vxlan_id,
                "is_pending": "false",
                "source": "MIRRORING",
                "tag": json!({ "source": "AGENTIC" }).to_string(),
                "contextSource": "AGENTIC",
            });
            let mut url = endpoint(&s.base, "/api/http-proxy")?;
            url.query_pairs_mut()
                .append_pair("guardrails", "true")
                .append_pair("response_guardrails", "true")
                .append_pair("ingest_data", "true");
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let headers: Vec<(http::header::HeaderName, HeaderValue)> =
                vec![(AUTHORIZATION, secret_header_value(key)?)];
            let reply = send_json(cx.egress, &url, headers, &body).await?;
            match outcome_of(&json_answer(&reply)?, cx.input.direction)
                .ok_or(DriverFailure::Error)?
            {
                Outcome::Allowed => Ok(Verdict::Allow),
                Outcome::Block => Ok(blocked(self.name(), CATEGORY)),
                Outcome::Alert => Ok(flagged(CATEGORY)),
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
