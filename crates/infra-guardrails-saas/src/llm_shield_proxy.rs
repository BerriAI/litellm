//! `llm_shield_proxy` (§8.20.10): reversible PII redaction in the operator's own LLM Shield
//! deployment. `pre_call` posts the texts to `{api_base}/v1/guard/redact` and sends the
//! placeholders on; `post_call` posts the answer's texts to `{api_base}/v1/guard/rehydrate` and
//! puts the original values back. Both calls carry the request's session id in `X-Session-ID`:
//! the deployment keeps the placeholder mapping under that id, so the id is minted by the
//! gateway for this request only (`PiiVault::session_id`), never taken from the caller, and a
//! `post_call` check of a request that no `pre_call` check redacted sends nothing. An answer
//! whose `texts` is not a list of strings of the length sent is a failure, so an unredacted
//! prompt never goes on and a placeholder never reaches the caller as a guess. The key, when
//! the instance has one, goes out as a bearer token.
//!
//! The wire is from the reference implementation
//! (litellm/proxy/guardrails/guardrail_hooks/llm_shield_proxy/llm_shield_proxy.py, read
//! 2026-12-01) and the repository README that names the endpoints; the service has no vendor
//! documentation. `api_base` is required (the reference's `http://localhost:8000` default is
//! not a gateway default). Not carried over: `/v1/guard/rehydrate/stream` (a streamed answer is
//! rehydrated as the text the stream policy hands to the driver, so an instance that streams
//! should use `buffer_until_moderated`: a placeholder split across two windows would reach the
//! caller in fragments), the separate throwaway sessions the reference uses for system-level
//! text (every inspected text shares the request's session) and the per-deployment cache
//! bypass of the SDK path. Unverified: the exact placeholder format, request size limits and
//! rate limits.

use futures_util::future::BoxFuture;
use http::header::{AUTHORIZATION, HeaderName, HeaderValue};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    bearer_header, checked_base, json_answer, secret, send_json,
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

use crate::chat::edits_verdict;

const CATEGORY: &str = "llm_shield_proxy";
const API_KEY: &str = "api_key";
const SESSION_HEADER: &str = "x-session-id";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Url, ConfigError> {
    let wire: Config = parse(cfg)?;
    let raw = wire
        .api_base
        .as_deref()
        .ok_or_else(|| invalid("api_base"))?;
    checked_base(raw, wire.allow_insecure_http)
}

fn same_length_strings(answer: &Value, sent: usize) -> Option<Vec<String>> {
    let list = answer.get("texts")?.as_array()?;
    if list.len() != sent {
        return None;
    }
    list.iter()
        .map(|item| item.as_str().map(str::to_owned))
        .collect()
}

#[derive(Debug, Default)]
pub struct LlmShieldProxyDriver;

impl LlmShieldProxyDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for LlmShieldProxyDriver {
    fn name(&self) -> &'static str {
        "llm_shield_proxy"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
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
            let base = settings(cx.cfg).map_err(|_| DriverFailure::Error)?;
            let texts: Vec<_> = cx
                .input
                .texts
                .iter()
                .filter(|t| !t.text.is_empty())
                .cloned()
                .collect();
            if texts.is_empty() {
                return Ok(Verdict::Allow);
            }
            let (path, session) = match cx.mode {
                Mode::PreCall => ("/v1/guard/redact", cx.vault.session_id()),
                Mode::PostCall => match cx.vault.minted_session_id() {
                    Some(session) => ("/v1/guard/rehydrate", session),
                    None => return Ok(Verdict::Allow),
                },
                _ => return Err(DriverFailure::Error),
            };
            let mut headers = vec![(
                HeaderName::from_static(SESSION_HEADER),
                HeaderValue::from_str(&session).map_err(|_| DriverFailure::Error)?,
            )];
            if let Some(key) = secret(cx.cfg, API_KEY) {
                headers.push((AUTHORIZATION, bearer_header(key)?));
            }
            let sent: Vec<&str> = texts.iter().map(|t| t.text.as_str()).collect();
            let url = endpoint(&base, path)?;
            let response = send_json(cx.egress, &url, headers, &json!({ "texts": sent })).await?;
            let answer = json_answer(&response)?;
            let new = same_length_strings(&answer, texts.len()).ok_or(DriverFailure::Error)?;
            Ok(edits_verdict(cx.mode, CATEGORY, &texts, new))
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
