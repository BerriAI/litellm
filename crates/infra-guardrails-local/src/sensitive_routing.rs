//! `sensitive_data_routing` (§8.20.10): a request whose text carries a secret or a PII entity is
//! routed to the model group named in `route_to_model_group`. The driver only names the target;
//! the binder authorizes it as if the client had asked for it and recomputes the bound, and a
//! session pin (`sticky_session_routing`, on by default) keeps the session there.

use futures_util::future::BoxFuture;
use litellm_domain::detect::{pii, secrets};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_domain::ids::ModelGroupId;
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;

use litellm_infra_guardrails_core::config::{LOCAL_MAX_INPUT_CHARS, invalid, parse};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Detector {
    Secrets,
    Pii,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    route_to_model_group: String,
    detectors: Option<Vec<Detector>>,
}

struct Settings {
    target: ModelGroupId,
    detectors: Vec<Detector>,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    let target = wire
        .route_to_model_group
        .parse::<ModelGroupId>()
        .map_err(|_| invalid("route_to_model_group"))?;
    let detectors = wire
        .detectors
        .unwrap_or_else(|| vec![Detector::Secrets, Detector::Pii]);
    if detectors.is_empty() {
        return Err(invalid("detectors"));
    }
    Ok(Settings { target, detectors })
}

fn sensitive(settings: &Settings, text: &str) -> bool {
    settings.detectors.iter().any(|detector| match detector {
        Detector::Secrets => !secrets::scan(text).is_empty(),
        Detector::Pii => !pii::scan(text, &pii::PiiEntity::ALL).is_empty(),
    })
}

#[derive(Debug, Default)]
pub struct SensitiveDataRoutingDriver;

impl SensitiveDataRoutingDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for SensitiveDataRoutingDriver {
    fn name(&self) -> &'static str {
        "sensitive_data_routing"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            route: true,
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
            let settings = settings(cx.cfg).map_err(|_| DriverFailure::Error)?;
            if !cx
                .input
                .texts
                .iter()
                .any(|text| sensitive(&settings, &text.text))
            {
                return Ok(Verdict::Allow);
            }
            tracing::info!(
                guardrail = %cx.cfg.id,
                "sensitive data found in the request, routing it to the sensitive-data model group"
            );
            Ok(Verdict::Route(settings.target))
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
