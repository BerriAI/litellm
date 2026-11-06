#![deny(warnings)]
#![forbid(unsafe_code)]
//! OpenAI and Azure OpenAI provider adapters (design §7.3.8).

pub mod adapter;
pub mod azure;
pub mod chat;
pub mod responses;

use litellm_infra_providers_compat::quirks::{
    CompatQuirks, QuirkCx, QuirkError, QuirkRegistry, QuirkReport, UpstreamRequest,
};
use litellm_ports::provider::{Protocol, ProtocolSet};

pub use adapter::{AzureOpenAiAdapter, BuildError, OpenAiAdapter};

pub const OPENAI_ID: &str = "openai";
pub const AZURE_ID: &str = "azure";

/// The request rewrites both providers share: the reasoning-model parameter rules of chat and the
/// encrypted reasoning of Responses.
pub struct OpenAiQuirks {
    id: &'static str,
}

impl CompatQuirks for OpenAiQuirks {
    fn id(&self) -> &'static str {
        self.id
    }

    fn protocols(&self) -> ProtocolSet {
        [
            Protocol::Chat,
            Protocol::Responses,
            Protocol::TextCompletion,
            Protocol::Embeddings,
        ]
        .into_iter()
        .collect()
    }

    fn rewrite_request(
        &self,
        cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        match cx.protocol {
            Protocol::Chat => chat::rewrite(self.id, cx.model, req),
            Protocol::Responses => responses::rewrite(self.id, req),
            _ => Ok(QuirkReport::NONE),
        }
    }
}

static OPENAI_QUIRKS: OpenAiQuirks = OpenAiQuirks { id: OPENAI_ID };
static AZURE_QUIRKS: OpenAiQuirks = OpenAiQuirks { id: AZURE_ID };

/// The hooks the two specs name.
pub static QUIRKS: QuirkRegistry = phf::phf_map! {
    "openai" => &OPENAI_QUIRKS,
    "azure" => &AZURE_QUIRKS,
};

impl OpenAiAdapter {
    pub fn openai(
        deps: &litellm_infra_providers_compat::adapter::CompatDeps,
    ) -> Result<OpenAiAdapter, BuildError> {
        OpenAiAdapter::new(deps, &QUIRKS)
    }
}

impl AzureOpenAiAdapter {
    pub fn azure(
        deps: &litellm_infra_providers_compat::adapter::CompatDeps,
    ) -> Result<AzureOpenAiAdapter, BuildError> {
        AzureOpenAiAdapter::new(deps, &QUIRKS)
    }
}
