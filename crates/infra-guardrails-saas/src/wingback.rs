//! `wingback` (§8.20.10): the generic webhook at Wingback's connector endpoint, which is the
//! manifest's `default_api_base`.

use crate::generic_api::{Flavor, FlavorSpec, Specific, WEBHOOK_MODES, Webhook};

#[derive(Debug, Clone, Copy, Default)]
pub struct Wingback;

impl FlavorSpec for Wingback {
    const FLAVOR: Flavor = Flavor {
        name: "wingback",
        modes: &WEBHOOK_MODES,
        path: "/beta/litellm_basic_guardrail_api",
        key_secret: "integration_api_key",
        key_required: false,
        specific: Specific::BodyParam {
            key: "app_id",
            param: "wingback_app_id",
            required: false,
        },
        forwarded: &[],
    };
}

pub type WingbackDriver = Webhook<Wingback>;
