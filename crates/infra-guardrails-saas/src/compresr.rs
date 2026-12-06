//! `compresr` (§8.20.10): Compresr question specific compression
//! `POST {api_base}/api/compress/question-specific/`. Every text (a tool output, when the
//! instance's scan scope is `scan_only_tool_results`) is compressed against the last user
//! message of the conversation, which is the `query`; without a user message there is no
//! question and nothing is sent. A compressed text replaces the original only when it is
//! strictly shorter. The answer must be `success: true` with a string `compressed_context`,
//! anything else is a failure, never a pass of the text as if it had been compressed.
//!
//! The call is from the public API reference (https://compresr.ai/docs/api-reference/compress-qs,
//! read 2026-11-21). The key goes in `X-API-Key`. The reference implementation's `source` field
//! (not in the reference) and its `dynamic: true` default (the vendor default is false) are not
//! used, and `latte_v1` with `dynamic` is refused at save time (the vendor answers 422). With
//! `enable_retrieval` on, the gateway keeps the original of every text this driver shortens and
//! offers the model the `compresr_retrieve` tool, which the gateway answers itself from those
//! originals (off by default: the tool list the client sees changes only when the operator asks
//! for it; streams, protocols other than chat and messages and callers without a team are
//! left as they came; the marker counts toward "strictly shorter"). Not implemented: the batch endpoint and the streaming
//! endpoint. Unverified:
//! whether unknown request fields are rejected, prices (billing is per compressed token, nothing
//! is reported in a priced unit, so no metering is declared).

use futures_util::future::BoxFuture;
use http::header::HeaderName;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::TextRef;
use litellm_domain::guardrails::retrieve::RetrieveTool;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    checked_base, json_answer, max_calls, secret, send_json, within_bound,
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

use crate::shrink::{query, shortened_retrievable};

const KEY_HEADER: &str = "x-api-key";
const API_KEY: &str = "api_key";
const RATIO_MAX: f64 = 200.0;

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
enum Model {
    #[serde(rename = "latte_v1")]
    V1,
    #[default]
    #[serde(rename = "latte_v2")]
    V2,
    #[serde(rename = "latte_v2.1")]
    V21,
}

impl Model {
    fn name(self) -> &'static str {
        match self {
            Model::V1 => "latte_v1",
            Model::V2 => "latte_v2",
            Model::V21 => "latte_v2.1",
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(default)]
    compression_model_name: Model,
    target_compression_ratio: Option<f64>,
    #[serde(default)]
    dynamic: bool,
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
    max_calls_per_request: Option<usize>,
    #[serde(default)]
    enable_retrieval: bool,
}

struct Settings {
    base: Url,
    model: Model,
    ratio: Option<f64>,
    dynamic: bool,
    max_calls: usize,
    retrieval: Option<RetrieveTool>,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    if wire.dynamic && wire.compression_model_name == Model::V1 {
        return Err(invalid("dynamic"));
    }
    if wire
        .target_compression_ratio
        .is_some_and(|ratio| !(ratio > 0.0 && ratio <= RATIO_MAX))
    {
        return Err(invalid("target_compression_ratio"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::Compresr.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        model: wire.compression_model_name,
        ratio: wire.target_compression_ratio,
        dynamic: wire.dynamic,
        max_calls: max_calls(wire.max_calls_per_request)?,
        retrieval: wire.enable_retrieval.then_some(RetrieveTool::Compresr),
    })
}

#[derive(Debug, Default)]
pub struct CompresrDriver;

impl CompresrDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for CompresrDriver {
    fn name(&self) -> &'static str {
        "compresr"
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
            let Some(question) = query(cx.input) else {
                return Ok(Verdict::Allow);
            };
            let texts: Vec<&TextRef> = cx
                .input
                .texts
                .iter()
                .filter(|t| !t.text.is_empty())
                .collect();
            within_bound(texts.len(), s.max_calls)?;
            let url = endpoint(&s.base, "/api/compress/question-specific/")?;
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let mut compressed: Vec<Option<String>> = Vec::with_capacity(texts.len());
            for text in &texts {
                let mut body = json!({
                    "context": text.text,
                    "query": question,
                    "compression_model_name": s.model.name(),
                });
                if let Some(map) = body.as_object_mut() {
                    if let Some(ratio) = s.ratio {
                        map.insert("target_compression_ratio".to_owned(), json!(ratio));
                    }
                    if s.dynamic {
                        map.insert("dynamic".to_owned(), json!(true));
                    }
                }
                let headers = vec![(
                    HeaderName::from_static(KEY_HEADER),
                    secret_header_value(key)?,
                )];
                let response = send_json(cx.egress, &url, headers, &body).await?;
                let answer = json_answer(&response)?;
                let done = answer.get("success").and_then(Value::as_bool) == Some(true);
                let out = answer
                    .pointer("/data/compressed_context")
                    .and_then(Value::as_str)
                    .filter(|_| done)
                    .ok_or(DriverFailure::Error)?;
                compressed.push(Some(out.to_owned()));
            }
            Ok(shortened_retrievable(&texts, compressed, s.retrieval))
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
