#![deny(warnings)]
#![forbid(unsafe_code)]
//! Agent platforms served as chat providers (design §7.3.8, bridge rule R2): the A2A protocol's
//! `message/send` and `message/stream` (design §8.23.7), and Microsoft 365 Copilot over Microsoft
//! Graph with the calling user's own delegated token ([用户裁定 2026-12-04：ruling 28]).

pub mod a2a;
pub mod microsoft_365_copilot;

/// Every agent provider: a2a and microsoft_365_copilot.
pub fn all(deps: a2a::A2aDeps) -> Vec<litellm_ports::provider::ProviderPorts> {
    let copilot = microsoft_365_copilot::Microsoft365CopilotDeps {
        http: deps.http.clone(),
        global_policy: deps.global_policy.clone(),
        clock: std::sync::Arc::clone(&deps.clock),
        ids: std::sync::Arc::clone(&deps.ids),
        graph_base: microsoft_365_copilot::GRAPH_BETA_BASE.to_owned(),
    };
    vec![
        a2a::A2aAdapter::new(deps).ports(),
        microsoft_365_copilot::Microsoft365CopilotAdapter::new(copilot).ports(),
    ]
}
