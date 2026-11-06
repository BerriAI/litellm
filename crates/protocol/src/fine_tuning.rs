//! OpenAI fine-tuning jobs (`/v1/fine_tuning/jobs`). `status` keeps the provider's literal.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Extra, Nullable, common::Page};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CreateRequest {
    pub model: String,
    pub training_file: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub validation_file: Option<String>,
    /// Legacy hyperparameters (`n_epochs`, ...); `method` carries the current form.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hyperparameters: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub method: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suffix: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub integrations: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FineTuningJob {
    pub id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub training_file: Option<String>,
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub validation_file: Nullable<String>,
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub fine_tuned_model: Nullable<String>,
    /// `null` until the job has finished training.
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub trained_tokens: Nullable<u64>,
    #[serde(flatten)]
    pub extra: Extra,
}

pub type FineTuningJobPage = Page<FineTuningJob>;
