#![deny(warnings)]
#![forbid(unsafe_code)]
//! The outbound A2A client (§8.23.7): card fetch, JSON-RPC calls and SSE streams to registered
//! agents over `litellm-infra-http`, and the bridges to the agent platforms that do not speak A2A.

mod bridges;
mod client;
mod sse;

pub use bridges::{
    AgentCoreBridge, DatabricksAgentBridge, LangflowBridge, LanggraphBridge,
    WatsonxOrchestrateBridge, all as all_bridges,
};
pub use client::{A2aLimits, AwsSigning, BridgeHttp, HttpA2aClient};
