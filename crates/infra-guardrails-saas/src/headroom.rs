//! `headroom` (§8.20.10): Headroom compression `POST {api_base}/v1/compress`. The texts (tool
//! outputs, when the instance's scan scope is `scan_only_tool_results`) go out as one list of
//! user messages with `compress_user_messages` on and the instance's `model` (the service
//! requires one); the answer's `messages` must be as many as were sent, each with a string
//! content. A compressed text replaces the original only when it is strictly shorter, and an
//! answer with `compression_skipped: true` (the service's own fail-open on a timeout) changes
//! nothing. Anything else that is not that shape is a failure.
//!
//! The call and the answer are from the public documentation
//! (https://docs.headroomlabs.ai/docs/proxy, read 2026-11-21). The token goes in `Authorization:
//! Bearer` when the instance has one (a loopback deployment needs none). The `ccr` mode and the
//! vendor `/v1/retrieve/{hash}` the reference implementation reads are not used. Instead,
//! with `enable_retrieval` on, the gateway keeps the original of every text this driver shortens
//! and offers the model the `headroom_retrieve` tool, which the gateway answers itself from those
//! originals (the vendor is not asked, so nothing crosses tenants); the tool takes the hash of a
//! marker only, with no BM25 `query`. Off by default: the tool list the client sees changes only
//! when the operator asks for it. Streams, protocols other than chat and messages and callers
//! without a team are left as they came, because a marker that names a tool the model does not
//! have would mislead it. The marker counts toward "strictly shorter".
//!
//! Not implemented: session mode and gateway mode. Unverified: how a text sent as a user message
//! is treated by the default mode, the error body, the rate limits and billing (none at the
//! service).

use futures_util::future::BoxFuture;
use http::header::{AUTHORIZATION, HeaderName, HeaderValue};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::TextRef;
use litellm_domain::guardrails::retrieve::RetrieveTool;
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

use crate::shrink::shortened_retrievable;

const BEARER_TOKEN: &str = "bearer_token";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: String,
    model: String,
    #[serde(default)]
    allow_insecure_http: bool,
    #[serde(default)]
    enable_retrieval: bool,
}

struct Settings {
    base: Url,
    model: String,
    retrieval: Option<RetrieveTool>,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if cfg.secrets.keys().any(|key| key != BEARER_TOKEN) {
        return Err(invalid("secrets"));
    }
    if cfg.secrets.contains_key(BEARER_TOKEN) && secret(cfg, BEARER_TOKEN).is_none() {
        return Err(invalid("secrets.bearer_token"));
    }
    if wire.model.is_empty() || wire.model.len() > 128 {
        return Err(invalid("model"));
    }
    Ok(Settings {
        base: checked_base(&wire.api_base, wire.allow_insecure_http)?,
        model: wire.model,
        retrieval: wire.enable_retrieval.then_some(RetrieveTool::Headroom),
    })
}

/// The compressed content of every message, or `None` when the answer does not hold as many
/// messages with string content as were sent. `Some(None)` when the service skipped the work.
fn compressed(answer: &Value, sent: usize) -> Option<Option<Vec<String>>> {
    if answer.get("compression_skipped").and_then(Value::as_bool) == Some(true) {
        return Some(None);
    }
    let list = answer.get("messages")?.as_array()?;
    if list.len() != sent {
        return None;
    }
    let out: Option<Vec<String>> = list
        .iter()
        .map(|m| m.get("content")?.as_str().map(str::to_owned))
        .collect();
    out.map(Some)
}

#[derive(Debug, Default)]
pub struct HeadroomDriver;

impl HeadroomDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for HeadroomDriver {
    fn name(&self) -> &'static str {
        "headroom"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            modify: true,
            adds_tools: true,
            ..Capabilities::default()
        }
    }

    fn retrieve_tool(&self, cfg: &ResolvedGuardrail) -> Option<RetrieveTool> {
        settings(cfg).ok().and_then(|s| s.retrieval)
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
            if texts.is_empty() {
                return Ok(Verdict::Allow);
            }
            let messages: Vec<Value> = texts
                .iter()
                .map(|t| json!({ "role": "user", "content": t.text }))
                .collect();
            let body = json!({
                "model": s.model,
                "messages": messages,
                "config": { "compress_user_messages": true },
            });
            let url = endpoint(&s.base, "/v1/compress")?;
            let headers: Vec<(HeaderName, HeaderValue)> = match secret(cx.cfg, BEARER_TOKEN) {
                Some(token) => vec![(AUTHORIZATION, bearer_header(token)?)],
                None => Vec::new(),
            };
            let response = send_json(cx.egress, &url, headers, &body).await?;
            match compressed(&json_answer(&response)?, texts.len()).ok_or(DriverFailure::Error)? {
                None => Ok(Verdict::Allow),
                Some(out) => Ok(shortened_retrievable(
                    &texts,
                    out.into_iter().map(Some).collect(),
                    s.retrieval,
                )),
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
