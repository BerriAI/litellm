#![deny(warnings)]
#![forbid(unsafe_code)]
//! Agent platforms served as chat providers (design §7.3.8, bridge rule R2): the A2A protocol's
//! `message/send` and `message/stream` (design §8.23.7), LangGraph, Langflow and Databricks
//! ResponsesAgent endpoints (user ruling 28 of 2026-12-04), and Microsoft 365 Copilot over
//! Microsoft Graph with the calling user's own delegated token ([用户裁定 2026-12-04：ruling 28]).

use std::sync::Arc;

use litellm_infra_http::{HttpClients, UrlPolicy};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::provider::{PriceLookup, ProviderPorts};

pub mod a2a;
pub mod microsoft_365_copilot;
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

/// Every agent provider: a2a, langgraph, langflow, databricks_agent and microsoft_365_copilot.
pub fn all(deps: AgentDeps) -> Vec<ProviderPorts> {
    let mut ports: Vec<ProviderPorts> = platforms::Platform::ALL
        .into_iter()
        .map(|platform| platforms::PlatformAdapter::new(platform, deps.shared()).ports())
        .collect();
    let copilot = microsoft_365_copilot::Microsoft365CopilotDeps {
        http: deps.http.clone(),
        global_policy: deps.global_policy.clone(),
        clock: Arc::clone(&deps.clock),
        ids: Arc::clone(&deps.ids),
        graph_base: microsoft_365_copilot::GRAPH_BETA_BASE.to_owned(),
    };
    ports.push(microsoft_365_copilot::Microsoft365CopilotAdapter::new(copilot).ports());
    ports.push(a2a::A2aAdapter::new(deps).ports());
    ports
}
