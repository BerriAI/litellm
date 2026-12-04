#![deny(warnings)]
#![forbid(unsafe_code)]
//! Agent platforms served as chat providers (design §7.3.8, bridge rule R2): the A2A protocol's
//! `message/send` and `message/stream` (design §8.23.7), and LangGraph, Langflow and Databricks
//! ResponsesAgent endpoints (user ruling 28 of 2026-12-04).

use std::sync::Arc;

use litellm_infra_http::{HttpClients, UrlPolicy};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::provider::{PriceLookup, ProviderPorts};

pub mod a2a;
pub mod platforms;

/// What every agent adapter is built from.
pub struct AgentDeps {
    pub http: HttpClients,
    pub global_policy: UrlPolicy,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
    pub prices: Arc<dyn PriceLookup>,
}

impl AgentDeps {
    fn shared(&self) -> AgentDeps {
        AgentDeps {
            http: self.http.clone(),
            global_policy: self.global_policy.clone(),
            clock: Arc::clone(&self.clock),
            ids: Arc::clone(&self.ids),
            prices: Arc::clone(&self.prices),
        }
    }
}

/// Every agent provider: a2a, langgraph, langflow and databricks_agent.
pub fn all(deps: AgentDeps) -> Vec<ProviderPorts> {
    let mut ports: Vec<ProviderPorts> = platforms::Platform::ALL
        .into_iter()
        .map(|platform| platforms::PlatformAdapter::new(platform, deps.shared()).ports())
        .collect();
    ports.push(a2a::A2aAdapter::new(deps).ports());
    ports
}
