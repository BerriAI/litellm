//! Per-event usage detail variants (spec §6.4 `UsageDetail`, §8.18.1 endpoint families).

use serde::{Deserialize, Serialize};

use crate::ids::{ContainerId, DeploymentId, McpServerId, McpToolId, ModelGroupId};
use crate::resource::TargetRef;
use crate::usage::Usage;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EndpointFamily {
    Chat,
    Messages,
    Responses,
    TextCompletion,
    Embeddings,
    Images,
    Audio,
    Moderations,
    Rerank,
    Ocr,
    Search,
    VectorStoreSearch,
    GenerateContent,
    Interactions,
    RagQuery,
    RagIngest,
    Passthrough,
    Containers,
    Realtime,
    WsResponses,
    Files,
    VectorStores,
    VectorStoreFiles,
    Assistants,
    Threads,
    Evals,
    Skills,
    Batches,
    FineTuning,
    Video,
    EvalRuns,
    AssistantRuns,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum UsageDetail {
    Llm {
        requested_group: ModelGroupId,
        served_group: ModelGroupId,
        deployment: DeploymentId,
        provider: String,
        #[serde(default)]
        usage: Usage,
        #[serde(default)]
        cache_hit: bool,
    },
    Service {
        family: EndpointFamily,
        target: TargetRef,
        deployment: Option<DeploymentId>,
        provider: String,
        #[serde(default)]
        usage: Usage,
    },
    Tool {
        mcp_server: McpServerId,
        tool: McpToolId,
        calls: u32,
    },
    /// The resource id becomes the managed-resource id type in P4.
    Storage {
        resource: ContainerId,
        day: jiff::civil::Date,
        #[serde(default)]
        usage: Usage,
    },
}
