//! Per-event usage detail variants (spec §6.4 `UsageDetail`, §8.18.1 endpoint families).

use serde::{Deserialize, Serialize};

use crate::ids::{ContainerId, DeploymentId, McpServerId, McpToolId, ModelGroupId};
use crate::resource::{ResourceRef, TargetRef};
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
    Decisions,
    Extraction,
    Search,
    VectorStoreSearch,
    GenerateContent,
    Interactions,
    RagQuery,
    RagIngest,
    Passthrough,
    A2a,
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
    /// The fixed-cost accrual of provisioned throughput (PTU, design §8.16), not a call of any
    /// endpoint: kept apart so it never counts as chat usage (plan D6).
    Provisioned,
    Sandbox,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum UsageDetail {
    Llm {
        requested_group: ModelGroupId,
        served_group: ModelGroupId,
        deployment: DeploymentId,
        provider: String,
        /// The upstream model a wildcard deployment actually served (`None` for an exact group),
        /// which is what a later price backfill resolves the event's model from.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        captured_model: Option<String>,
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
    /// An outcome recorded from the billing operation row alone, with no metered usage
    /// (recovery settling a price contract, a manual resolution) of an operation that is not a
    /// model-group call with a deployment (E-FR-1 ⑥).
    Operation {
        resource: ResourceRef,
        deployment: Option<DeploymentId>,
        provider: Option<String>,
    },
}

impl UsageDetail {
    /// The metered usage of the detail; `None` for the variants that carry none.
    pub fn usage(&self) -> Option<&Usage> {
        match self {
            UsageDetail::Llm { usage, .. }
            | UsageDetail::Service { usage, .. }
            | UsageDetail::Storage { usage, .. } => Some(usage),
            UsageDetail::Tool { .. } | UsageDetail::Operation { .. } => None,
        }
    }
}
