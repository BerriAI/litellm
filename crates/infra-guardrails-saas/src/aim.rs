//! `aim` (§8.20.10): Aim Security `POST {api_base}/fw/v1/analyze` with the key as a bearer
//! token. The shared firewall protocol is in `chat::Firewall`: the conversation goes out as chat
//! messages, `required_action.action_type` decides (`monitor_action` flags, `block_action`
//! blocks, `anonymize_action` rewrites the texts when the answer has one string per message
//! sent), and an unknown action or an answer without `required_action` is a failure. The phase
//! of the check goes out in `x-aim-litellm-hook` (`pre_call`, `moderation`, `output`).
//!
//! The wire is from the reference implementation
//! (litellm/proxy/guardrails/guardrail_hooks/aim/aim.py, read 2026-12-01) and the public
//! LiteLLM page that lists `https://api.aim.security` as the default host; Aim has been part of
//! Cato Networks since 2025-09. Not carried over: the WebSocket stream of the reference (a
//! streamed answer is checked as the buffered text the stream policy hands over), the identity
//! headers (`x-aim-user-email`, `x-aim-gateway-key-alias`, `x-aim-call-id`: only content leaves
//! the gateway) and the version header. A `post_call` check sends the answer without the
//! request that produced it. Unverified: whether the service accepts that, and rate limits.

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

use crate::chat::Firewall;

const FIREWALL: Firewall = Firewall {
    name: "aim",
    category: "aim",
    kind: DriverKind::Aim,
    hook_header: "x-aim-litellm-hook",
    action_optional: false,
};

#[derive(Debug, Default)]
pub struct AimDriver;

impl AimDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for AimDriver {
    fn name(&self) -> &'static str {
        FIREWALL.name
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall, Mode::DuringCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            modify: true,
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
        Box::pin(async move { FIREWALL.check(cx).await })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { FIREWALL.settings(cfg).map(|_| ()) })
    }
}
