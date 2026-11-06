//! OpenAI evals and eval runs (`/v1/evals`).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    Extra, Nullable,
    common::{Page, literal_enum},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CreateRequest {
    pub data_source_config: Value,
    pub testing_criteria: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Eval {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

pub type EvalPage = Page<Eval>;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CreateRunRequest {
    pub data_source: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    #[serde(flatten)]
    pub extra: Extra,
}

literal_enum! {
    /// An eval run's state. OpenAI spells the cancelled state `canceled`, the reference types
    /// spell it `cancelled`; both are recognised and each serializes back as received.
    RunStatus {
        Queued => "queued",
        InProgress => "in_progress",
        Completed => "completed",
        Failed => "failed",
        Canceled => "canceled",
        Cancelled => "cancelled",
    }
}

impl RunStatus {
    pub fn is_canceled(&self) -> bool {
        matches!(self, Self::Canceled | Self::Cancelled)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalRun {
    pub id: String,
    pub status: RunStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// `null` until the run has usage to report.
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub per_model_usage: Nullable<Vec<ModelUsage>>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelUsage {
    pub model_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub invocation_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    #[serde(flatten)]
    pub extra: Extra,
}

pub type EvalRunPage = Page<EvalRun>;
