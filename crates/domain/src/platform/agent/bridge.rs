//! The platform parameters of a bridged agent (§8.23.7): what an agent whose platform does not
//! speak A2A needs besides its address and credential. One typed shape per `backend_kind`; an
//! unknown field, a missing required one and an unknown kind are refused when the agent is
//! registered, so a call never meets a half-configured bridge.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Every `backend_kind` with a bridge.
pub const BRIDGE_KINDS: [&str; 5] = [
    "langgraph",
    "langflow",
    "databricks_agent",
    "watsonx_orchestrate",
    "agentcore",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BridgeConfigInvalid {
    #[error("the backend kind has no bridge")]
    UnknownKind,
    #[error("the bridge configuration is missing a required field or holds one it does not know")]
    Shape,
    #[error("a required field of the bridge configuration is empty")]
    Empty,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LanggraphConfig {
    pub assistant_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LangflowConfig {
    pub flow_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DatabricksAgentConfig {
    /// The serving endpoint, when the registered address is not already an endpoint address.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WatsonxAuthMode {
    Cp4d,
    IbmCloud,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WatsonxOrchestrateConfig {
    pub instance_id: String,
    pub wxo_agent_id: String,
    #[serde(default = "WatsonxOrchestrateConfig::default_mode")]
    pub auth_mode: WatsonxAuthMode,
    /// The Cloud Pak for Data user the API key belongs to; required for `cp4d`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub username: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread_id: Option<String>,
}

impl WatsonxOrchestrateConfig {
    fn default_mode() -> WatsonxAuthMode {
        WatsonxAuthMode::Cp4d
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AgentcoreConfig {
    pub runtime_arn: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qualifier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_user_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_session_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BridgeConfig {
    Langgraph(LanggraphConfig),
    Langflow(LangflowConfig),
    DatabricksAgent(DatabricksAgentConfig),
    WatsonxOrchestrate(WatsonxOrchestrateConfig),
    Agentcore(AgentcoreConfig),
}

fn filled(text: &str) -> Result<(), BridgeConfigInvalid> {
    if text.trim().is_empty() {
        Err(BridgeConfigInvalid::Empty)
    } else {
        Ok(())
    }
}

fn shaped<T: serde::de::DeserializeOwned>(value: &Value) -> Result<T, BridgeConfigInvalid> {
    serde_json::from_value(value.clone()).map_err(|_| BridgeConfigInvalid::Shape)
}

fn optional_filled(text: &Option<String>) -> Result<(), BridgeConfigInvalid> {
    text.as_deref().map_or(Ok(()), filled)
}

impl BridgeConfig {
    /// The configuration `kind` takes, read from `value` and checked for what it requires.
    pub fn parse(kind: &str, value: &Value) -> Result<BridgeConfig, BridgeConfigInvalid> {
        match kind {
            "langgraph" => {
                let config: LanggraphConfig = shaped(value)?;
                filled(&config.assistant_id)?;
                optional_filled(&config.thread_id)?;
                Ok(BridgeConfig::Langgraph(config))
            }
            "langflow" => {
                let config: LangflowConfig = shaped(value)?;
                filled(&config.flow_id)?;
                Ok(BridgeConfig::Langflow(config))
            }
            "databricks_agent" => {
                let config: DatabricksAgentConfig = shaped(value)?;
                optional_filled(&config.endpoint)?;
                Ok(BridgeConfig::DatabricksAgent(config))
            }
            "watsonx_orchestrate" => {
                let config: WatsonxOrchestrateConfig = shaped(value)?;
                filled(&config.instance_id)?;
                filled(&config.wxo_agent_id)?;
                optional_filled(&config.thread_id)?;
                optional_filled(&config.username)?;
                if config.auth_mode == WatsonxAuthMode::Cp4d && config.username.is_none() {
                    return Err(BridgeConfigInvalid::Empty);
                }
                Ok(BridgeConfig::WatsonxOrchestrate(config))
            }
            "agentcore" => {
                let config: AgentcoreConfig = shaped(value)?;
                filled(&config.runtime_arn)?;
                optional_filled(&config.qualifier)?;
                optional_filled(&config.runtime_user_id)?;
                optional_filled(&config.runtime_session_id)?;
                Ok(BridgeConfig::Agentcore(config))
            }
            _ => Err(BridgeConfigInvalid::UnknownKind),
        }
    }

    /// The parameters as the bridge of the kind reads them.
    pub fn params(&self) -> Map<String, Value> {
        let value = match self {
            BridgeConfig::Langgraph(config) => serde_json::to_value(config),
            BridgeConfig::Langflow(config) => serde_json::to_value(config),
            BridgeConfig::DatabricksAgent(config) => serde_json::to_value(config),
            BridgeConfig::WatsonxOrchestrate(config) => serde_json::to_value(config),
            BridgeConfig::Agentcore(config) => serde_json::to_value(config),
        };
        match value {
            Ok(Value::Object(map)) => map,
            _ => Map::new(),
        }
    }
}
