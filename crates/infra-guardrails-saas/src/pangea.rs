//! `pangea` (§8.20.10): Pangea AI Guard `POST {api_base}/v1beta/guard` with the key as a bearer
//! token (default host `https://ai-guard.aws.us.pangea.cloud`). The shared AI Guard protocol
//! is in `chat::AidrGuard`: chat messages under `input.messages`, `event_type` `input` or
//! `output`, the optional `recipe` of `pangea_input_recipe` and `pangea_output_recipe`. The
//! request is blocked when `result.blocked` or `result.guard_output.blocked` is true; an answer
//! with no boolean verdict is a failure; `result.transformed: true` rewrites the texts with
//! `result.output.messages` when it lines up with what was sent.
//!
//! The wire is from the reference implementation
//! (litellm/proxy/guardrails/guardrail_hooks/pangea/pangea.py, read 2026-12-01); the
//! documentation page does not list `/v1beta/guard`. Pangea is now CrowdStrike AIDR and the
//! service's end of support was recorded as 2026-11-30 (unconfirmed). Not carried over: the
//! tools of the request (only content leaves the gateway), `debug`, and the `choices` shape of
//! the reference's output event (the answer goes out as assistant messages). Unverified: that
//! the output event accepts assistant messages, the rewrite field, and rate limits.

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;

use crate::chat::AidrGuard;

const GUARD: AidrGuard = AidrGuard {
    name: "pangea",
    kind: DriverKind::Pangea,
    path: "/v1beta/guard",
    input_field: "input",
    output_field: "output",
    extra_body: &[("debug", false)],
    recipes: true,
};

#[derive(Debug, Default)]
pub struct PangeaDriver;

impl PangeaDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for PangeaDriver {
    fn name(&self) -> &'static str {
        GUARD.name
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
        Box::pin(async move { GUARD.check(cx).await })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { GUARD.settings(cfg).map(|_| ()) })
    }
}
