//! `crowdstrike_aidr` (§8.20.10): CrowdStrike AIDR `POST {api_base}/v1/guard_chat_completions`
//! with the key as a bearer token. The shared AI Guard protocol is in `chat::AidrGuard`: chat
//! messages under `guard_input.messages`, `event_type` `input` or `output`. The request is
//! blocked when `result.blocked` (the reference) or `result.guard_output.blocked` (the
//! documentation) is true; an answer with no boolean verdict in either place is a failure;
//! `result.transformed: true` rewrites the texts with `result.guard_output.messages` when it
//! lines up with what was sent. `api_base` is required: the host is per tenant and region.
//!
//! The wire is from the reference implementation
//! (litellm/proxy/guardrails/guardrail_hooks/crowdstrike_aidr/crowdstrike_aidr.py, read
//! 2026-12-01). AIDR's end of support was recorded as 2026-11-30 (unconfirmed). Not carried
//! over: `model`, `user_id` and `extra_info` (only content leaves the gateway), the tools, and
//! the reference's `fail_on_error` (the framework's `on_error` decides). Messages the reference
//! sends since the last assistant message only; here the scan scope decides. Unverified: the
//! reference/documentation mismatch on where `blocked` sits, and rate limits.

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
    name: "crowdstrike_aidr",
    kind: DriverKind::CrowdstrikeAidr,
    path: "/v1/guard_chat_completions",
    input_field: "guard_input",
    output_field: "guard_output",
    extra_body: &[],
    recipes: false,
};

#[derive(Debug, Default)]
pub struct CrowdStrikeAidrDriver;

impl CrowdStrikeAidrDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for CrowdStrikeAidrDriver {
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
