//! `ovalix` (§8.20.10): Ovalix Tracker checkpoint `POST {api_base}{checkpoint_path}`, one call
//! per non-empty text, last text first. A request uses `pre_checkpoint_id`, a response
//! `post_checkpoint_id`; an instance without the checkpoint of the direction it is run for is a
//! failure, not a pass. `action_type` `block` blocks the whole call (the reference blocks only
//! the last text and replaces the earlier ones with the blocking message). Any other value
//! allows, with `modified_data.content` as the corrected text when the answer has one. An answer
//! without a string `action_type` is a failure (the reference allows it).
//!
//! The reference implementation and the current LiteLLM page disagree on the endpoint
//! (`/tracking/custom_application/checkpoint` against `/beta/checkpoint`) and on the key header
//! (bearer against `x-api-key`), so both are explicit configuration with no default:
//! `checkpoint_path` and `auth_header` (`bearer` or `x_api_key`). The wire is from
//! litellm/proxy/guardrails/guardrail_hooks/ovalix/ovalix.py (read 2026-11-25). The actor is a
//! constant digest: no identity leaves the gateway. Unverified: the answer shape beyond
//! `action_type` and `modified_data`, and rate limits.

use futures_util::future::BoxFuture;
use http::header::{AUTHORIZATION, HeaderName};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::Direction;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    bearer_header, blocked, checked_base, json_answer, max_calls, secret, send_json, within_bound,
};
use litellm_infra_guardrails_core::vendor_http::{endpoint, secret_header_value};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use url::Url;

use crate::chat::{edits_verdict, replace_at, sent_texts};

const CATEGORY: &str = "ovalix";
const API_KEY: &str = "api_key";
const ID_MAX: usize = 128;
const KEY_HEADER: &str = "x-api-key";

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum AuthHeader {
    Bearer,
    XApiKey,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: String,
    checkpoint_path: String,
    auth_header: AuthHeader,
    application_id: String,
    pre_checkpoint_id: Option<String>,
    post_checkpoint_id: Option<String>,
    max_calls_per_request: Option<usize>,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    path: String,
    auth: AuthHeader,
    application_id: String,
    pre: Option<String>,
    post: Option<String>,
    max_calls: usize,
}

fn identifier(name: &str, value: &str) -> Result<(), ConfigError> {
    let ok = !value.is_empty()
        && value.len() <= ID_MAX
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'));
    if ok { Ok(()) } else { Err(invalid(name)) }
}

fn path_ok(path: &str) -> bool {
    path.starts_with('/')
        && path.len() <= ID_MAX
        && !path.contains("//")
        && path.split('/').all(|seg| seg != "..")
        && path
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'/'))
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    if !path_ok(&wire.checkpoint_path) {
        return Err(invalid("checkpoint_path"));
    }
    identifier("application_id", &wire.application_id)?;
    if wire.pre_checkpoint_id.is_none() && wire.post_checkpoint_id.is_none() {
        return Err(invalid("pre_checkpoint_id"));
    }
    if let Some(id) = &wire.pre_checkpoint_id {
        identifier("pre_checkpoint_id", id)?;
    }
    if let Some(id) = &wire.post_checkpoint_id {
        identifier("post_checkpoint_id", id)?;
    }
    Ok(Settings {
        base: checked_base(&wire.api_base, wire.allow_insecure_http)?,
        path: wire.checkpoint_path,
        auth: wire.auth_header,
        application_id: wire.application_id,
        pre: wire.pre_checkpoint_id,
        post: wire.post_checkpoint_id,
        max_calls: max_calls(wire.max_calls_per_request)?,
    })
}

fn actor() -> String {
    Sha256::digest(b"unknown")
        .iter()
        .take(4)
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[derive(Debug, Default)]
pub struct OvalixDriver;

impl OvalixDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for OvalixDriver {
    fn name(&self) -> &'static str {
        "ovalix"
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
            let sent = sent_texts(&cx.input.texts, false);
            if sent.is_empty() {
                return Ok(Verdict::Allow);
            }
            within_bound(sent.len(), s.max_calls)?;
            let checkpoint = match cx.input.direction {
                Direction::Request => s.pre.as_deref(),
                Direction::Response => s.post.as_deref(),
            }
            .ok_or(DriverFailure::Error)?;
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let auth = match s.auth {
                AuthHeader::Bearer => (AUTHORIZATION, bearer_header(key)?),
                AuthHeader::XApiKey => (
                    HeaderName::from_static(KEY_HEADER),
                    secret_header_value(key)?,
                ),
            };
            let url = endpoint(&s.base, &s.path)?;
            let day = cx.now.to_string();
            let actor = actor();
            let session = format!(
                "{actor}_{}_{}",
                day.get(..10).ok_or(DriverFailure::Error)?,
                s.application_id
            );
            let mut replacements: Vec<String> =
                cx.input.texts.iter().map(|t| t.text.clone()).collect();
            for (index, text) in sent.into_iter().rev() {
                let body = json!({
                    "application_id": s.application_id,
                    "checkpoint_id": checkpoint,
                    "actor": actor,
                    "session_id": session,
                    "data_type": "TEXT",
                    "data": { "content": text },
                });
                let response = send_json(cx.egress, &url, vec![auth.clone()], &body).await?;
                let answer = json_answer(&response)?;
                let action = answer
                    .get("action_type")
                    .and_then(Value::as_str)
                    .ok_or(DriverFailure::Error)?;
                if action.eq_ignore_ascii_case("block") {
                    return Ok(blocked(self.name(), CATEGORY));
                }
                if let Some(content) = answer
                    .get("modified_data")
                    .and_then(|m| m.get("content"))
                    .and_then(Value::as_str)
                {
                    replace_at(&mut replacements, index, content.to_owned())?;
                }
            }
            Ok(edits_verdict(
                cx.mode,
                CATEGORY,
                &cx.input.texts,
                replacements,
            ))
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
