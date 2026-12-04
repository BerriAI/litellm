#![deny(warnings)]
#![forbid(unsafe_code)]
//! OpenAI and Azure OpenAI provider adapters (design §7.3.8).

pub mod adapter;
pub mod azure;
pub mod chat;
pub mod responses;

mod assistants;
mod audio;
mod batches;
mod bound;
mod containers;
mod decisions;
mod evals;
mod families;
mod files;
mod fine_tuning;
mod images;
mod moderations;
mod realtime;
mod status;
mod usage;
mod vector_stores;
mod video;

use litellm_infra_providers_core::quirks::{
    CompatQuirks, QuirkCx, QuirkError, QuirkRegistry, QuirkReport, UpstreamRequest,
};
use litellm_ports::provider::{Protocol, ProtocolSet};

pub use adapter::{AzureOpenAiAdapter, BuildError, OpenAiAdapter};
pub use families::{Flavor, OpenAiDeps, OpenAiFamilies};

pub const OPENAI_ID: &str = "openai";
pub const AZURE_ID: &str = "azure";
pub const PG_VECTOR_ID: &str = "pg_vector";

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
            Protocol::Responses => responses::rewrite(req),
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
        deps: &litellm_infra_providers_core::adapter::CompatDeps,
    ) -> Result<OpenAiAdapter, BuildError> {
        OpenAiAdapter::new(deps, &QUIRKS)
    }
}

impl AzureOpenAiAdapter {
    pub fn azure(
        deps: &litellm_infra_providers_core::adapter::CompatDeps,
    ) -> Result<AzureOpenAiAdapter, BuildError> {
        AzureOpenAiAdapter::new(deps, &QUIRKS)
    }
}

/// OpenAI and Azure OpenAI: the chat shape of each and the endpoint families of each, and the
/// vector stores of the pgvector sidecar.
pub fn all(
    deps: &litellm_infra_providers_core::adapter::CompatDeps,
    families: OpenAiDeps,
) -> Result<Vec<litellm_ports::provider::ProviderPorts>, BuildError> {
    Ok(vec![
        OpenAiAdapter::openai(deps)?
            .ports()
            .join(OpenAiFamilies::new(Flavor::OpenAi, families.clone()).ports()),
        AzureOpenAiAdapter::azure(deps)?
            .ports()
            .join(OpenAiFamilies::new(Flavor::Azure, families.clone()).ports()),
        OpenAiFamilies::new(Flavor::PgVector, families).ports(),
    ])
}
