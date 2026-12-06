//! The JSON bodies of the harness and code execution RPC between the gateway and the runner
//! (design §8.23.6). A session is named by its ULID; the request token pins it through the
//! instance key built here, so a token for one session never opens another.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use ulid::Ulid;

use super::spec::InstanceKey;
use super::wire::{WireEgress, WireResources};
use crate::ids::{McpServerId, OrgId};

pub const PURPOSE_HARNESS: &str = "harness";
pub const PURPOSE_CODE_EXEC: &str = "code_exec";
pub const CALLBACK_TOKEN_ENTRY: &str = "callback_token";
pub const SESSION_PATH_PREFIX: &str = "/v1/harness/sessions";
pub const CODE_EXEC_PATH: &str = "/v1/code-exec/executions";
/// The runner's refusal code for a turn whose `max_turns` or `timeout_secs` is zero or above the
/// session's cap (ruling 125: a cap refuses, never clamps). The gateway answers it with a 400.
pub const TURN_LIMITS_REFUSED: &str = "turn_limits";

/// The instance key a request token pins for one harness session or one code execution.
pub fn session_instance_key(id: Ulid) -> InstanceKey {
    InstanceKey {
        server: McpServerId::new(id),
        spec_version: 1,
        isolation_key: format!("session:{id}"),
        env_fingerprint: [0; 32],
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HarnessCreateBody {
    pub session_id: String,
    pub org: OrgId,
    pub harness: String,
    pub model: String,
    pub permissions: String,
    pub instructions: Option<String>,
    pub disable_tools: Vec<String>,
    pub max_turns: Option<u32>,
    pub max_turn_seconds: u32,
    pub resources: WireResources,
    pub egress: Vec<WireEgress>,
    pub callback_base_url: String,
    pub resume: bool,
    pub secrets: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarnessSessionReply {
    pub session_id: String,
    pub state: String,
    pub harness: String,
    pub model: String,
    pub native_session_id: Option<String>,
    pub turns: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HarnessTurnBody {
    pub prompt: String,
    pub max_turns: Option<u32>,
    pub timeout_secs: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HarnessApprovalBody {
    pub allow: bool,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    Done,
    MaxTurns,
    Timeout,
    Cancelled,
    RuntimeError,
}

impl StopReason {
    pub fn name(self) -> &'static str {
        match self {
            StopReason::Done => "done",
            StopReason::MaxTurns => "max_turns",
            StopReason::Timeout => "timeout",
            StopReason::Cancelled => "cancelled",
            StopReason::RuntimeError => "runtime_error",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileChangeKind {
    Created,
    Modified,
    Deleted,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HarnessEventWire {
    Text {
        delta: String,
    },
    Reasoning {
        delta: String,
    },
    ToolCall {
        id: String,
        name: String,
        native_name: String,
        input: Value,
        builtin: bool,
    },
    ToolResult {
        id: String,
        output: String,
        is_error: bool,
    },
    Compaction {
        tokens_before: Option<u64>,
        tokens_after: Option<u64>,
    },
    Approval {
        approval_id: String,
        tool: String,
        input: Value,
    },
    FileChange {
        path: String,
        kind: FileChangeKind,
        diff: Option<String>,
    },
    Done {
        stop_reason: StopReason,
        text: String,
        native_session_id: Option<String>,
        elapsed_ms: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CodeExecFile {
    pub path: String,
    pub content_b64: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CodeExecBody {
    pub execution_id: String,
    pub org: OrgId,
    pub backend: String,
    pub language: String,
    pub code: String,
    pub files: Vec<CodeExecFile>,
    pub timeout_secs: u32,
    pub allow_network: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeExecErrorWire {
    pub name: String,
    pub value: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeExecReply {
    pub stdout: String,
    pub stderr: String,
    pub error: Option<CodeExecErrorWire>,
    pub truncated: bool,
    pub files: Vec<CodeExecFile>,
    pub files_refused: Vec<String>,
    pub elapsed_ms: u64,
}
