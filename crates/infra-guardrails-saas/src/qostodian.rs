//! `qostodian_nexus` (§8.20.10): the generic webhook against a Nexus gateway, which also gets
//! the values of its identifier headers when the instance declares the `headers` category.

use crate::generic_api::{Flavor, FlavorSpec, Specific, WEBHOOK_MODES, Webhook};

#[derive(Debug, Clone, Copy, Default)]
pub struct QostodianNexus;

impl FlavorSpec for QostodianNexus {
    const FLAVOR: Flavor = Flavor {
        name: "qostodian_nexus",
        modes: &WEBHOOK_MODES,
        path: "/beta/litellm_basic_guardrail_api",
        key_secret: "api_key",
        key_required: false,
        specific: Specific::None,
        forwarded: &[
            "x-qostodian-nexus-identifiers-trace",
            "x-qostodian-nexus-identifiers-source",
            "x-qostodian-nexus-identifiers-container",
            "x-qostodian-nexus-identifiers-identity",
        ],
    };
}

pub type QostodianNexusDriver = Webhook<QostodianNexus>;
