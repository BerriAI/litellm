//! `deepkeep` (§8.20.10): the generic webhook at DeepKeep's firewall path, keyed by
//! `firewall_id`.

use litellm_domain::guardrails::Mode;

use crate::generic_api::{Flavor, FlavorSpec, Specific, Webhook};

#[derive(Debug, Clone, Copy, Default)]
pub struct Deepkeep;

impl FlavorSpec for Deepkeep {
    const FLAVOR: Flavor = Flavor {
        name: "deepkeep",
        modes: &[Mode::PreCall, Mode::PostCall, Mode::DuringCall],
        path: "/v3/openai/beta/litellm_basic_guardrail_api",
        key_secret: "api_key",
        key_required: true,
        specific: Specific::BodyParam {
            key: "firewall_id",
            param: "firewall_id",
            required: true,
        },
        forwarded: &[],
    };
}

pub type DeepkeepDriver = Webhook<Deepkeep>;
