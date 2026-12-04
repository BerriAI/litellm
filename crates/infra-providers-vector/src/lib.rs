#![deny(warnings)]
#![forbid(unsafe_code)]
//! Search-only vector stores the gateway embeds the query for (user ruling 2026-12-04 #24, design
//! §8.18.3 C table): MongoDB through its search sidecar, OpenSearch k-NN, Valkey `FT.SEARCH` and
//! Milvus. Each store is an index that already exists upstream and is named by the deployment
//! (`litellm_infra_providers_core::vector_search`); the gateway embeds the query with the
//! deployment's embedding model as a call of the caller and hands the adapter the vector. Nothing
//! is ever written upstream. The wire formats follow the Python reference
//! (`litellm/llms/<provider>/vector_stores/transformation.py` at `a713ed6bab`).

pub mod milvus;
pub mod mongodb;
pub mod opensearch;
pub mod valkey;

use std::sync::Arc;

use http::HeaderMap;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_infra_http::{HttpClients, UrlPolicy};
use litellm_infra_providers_core::send::Sender;
use litellm_infra_providers_core::vector_search::ports_of;
use litellm_ports::clock::Clock;
use litellm_ports::provider::{DeploymentView, FrozenRequest, ProviderPorts};

pub use milvus::PROVIDER_ID as MILVUS_ID;
pub use mongodb::PROVIDER_ID as MONGODB_ID;
pub use opensearch::PROVIDER_ID as OPENSEARCH_ID;
pub use valkey::PROVIDER_ID as VALKEY_ID;

/// What the adapters of one gateway share.
#[derive(Clone)]
pub struct VectorDeps {
    pub http: HttpClients,
    /// The address policy of gateway-wide deployments; an organization's deployment reaches
    /// public addresses only.
    pub global_policy: UrlPolicy,
    pub clock: Arc<dyn Clock>,
}

/// Every adapter of this crate.
pub fn all(deps: VectorDeps) -> Vec<ProviderPorts> {
    vec![
        ports_of(mongodb::MongoDbAdapter::new(&deps)),
        ports_of(opensearch::OpenSearchAdapter::new(&deps)),
        ports_of(valkey::ValkeyAdapter::new(&deps)),
        ports_of(milvus::MilvusAdapter::new(&deps)),
    ]
}

/// The HTTP sender of an adapter: the vendor's error answers are classified by status alone.
fn sender(deps: &VectorDeps) -> Sender {
    Sender::new(
        deps.http.clone(),
        deps.global_policy.clone(),
        Arc::clone(&deps.clock),
        Vec::new(),
        no_code,
    )
}

fn no_code(_: u16, _: &HeaderMap, _: &[u8]) -> Option<String> {
    None
}

/// The bound of every adapter here: a search is priced by the gateway from the store's catalog
/// entry and the query embedding by its own call, never through a model call's bound.
fn bound(
    _: &DeploymentView<'_>,
    _: &FrozenRequest,
    _: &PriceVersion,
) -> Result<UpperBound, Unboundable> {
    Err(litellm_infra_providers_core::vector_search::not_a_model_call())
}
