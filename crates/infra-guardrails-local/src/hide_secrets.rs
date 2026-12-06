//! `hide-secrets` (§8.20.11): every secret the shared detector finds in the request text is
//! replaced by `[REDACTED]` before the call goes on. It never blocks. The count of masked
//! findings is logged by kind, the matched text never is.

use std::collections::BTreeMap;

use futures_util::future::BoxFuture;
use litellm_domain::detect::mask;
use litellm_domain::detect::secrets::scan;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::verdict::{GuardrailEdits, TextEdit, Verdict};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;

use litellm_infra_guardrails_core::config::{LOCAL_MAX_INPUT_CHARS, parse};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {}

#[derive(Debug, Default)]
pub struct HideSecretsDriver;

impl HideSecretsDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for HideSecretsDriver {
    fn name(&self) -> &'static str {
        "hide-secrets"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            mask: true,
            modify: true,
            ..Capabilities::default()
        }
    }

    fn default_max_input_chars(&self) -> Option<usize> {
        Some(LOCAL_MAX_INPUT_CHARS)
    }

    /// Runs inside the gateway; no vendor is called (ruling 120).
    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::InProcess)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let mut kinds: BTreeMap<&'static str, u32> = BTreeMap::new();
            let texts: Vec<TextEdit> = cx
                .input
                .texts
                .iter()
                .filter_map(|text| {
                    let found = scan(&text.text);
                    if found.is_empty() {
                        return None;
                    }
                    for finding in &found {
                        *kinds.entry(finding.kind.as_str()).or_default() += 1;
                    }
                    Some(TextEdit {
                        path: text.path.clone(),
                        span: None,
                        replacement: mask(&text.text, &found),
                    })
                })
                .collect();
            if texts.is_empty() {
                return Ok(Verdict::Allow);
            }
            tracing::info!(
                guardrail = %cx.cfg.id,
                masked = kinds.values().sum::<u32>(),
                kinds = ?kinds,
                "hide-secrets masked secrets in the request"
            );
            Ok(Verdict::Modify(GuardrailEdits {
                texts,
                ..GuardrailEdits::default()
            }))
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { parse::<Config>(cfg).map(|_| ()) })
    }
}
