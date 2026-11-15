//! `reco` (§8.20.10): the generic webhook, `pre_call` only, scoped to a tenant by the
//! `X-Reco-Tenant-Id` header.

use litellm_domain::guardrails::Mode;

use crate::generic_api::{Flavor, FlavorSpec, Specific, Webhook};

#[derive(Debug, Clone, Copy, Default)]
pub struct Reco;

impl FlavorSpec for Reco {
    const FLAVOR: Flavor = Flavor {
        name: "reco",
        modes: &[Mode::PreCall],
        path: "/beta/litellm_basic_guardrail_api",
        key_secret: "api_key",
        key_required: false,
        specific: Specific::TenantHeader {
            key: "tenant_id",
            header: "x-reco-tenant-id",
        },
        forwarded: &[],
    };
}

pub type RecoDriver = Webhook<Reco>;
