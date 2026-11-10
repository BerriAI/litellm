//! The unified check input (§8.20.1) and the scan scope that bounds what a driver sees.

use serde_json::Value;

use super::failure::GuardrailStatus;
use super::stream::StreamScope;
use crate::ids::ModelGroupId;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Request,
    Response,
}

/// Opaque pointer into the protocol structure a text came from; only the protocol view
/// that produced it can interpret it.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TextPath(String);

impl TextPath {
    pub fn new(path: impl Into<String>) -> TextPath {
        TextPath(path.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextRef {
    pub path: TextPath,
    pub text: String,
}

/// An attachment no driver can read as text or image metadata (audio, files, video). The view
/// lists it so the runner can apply `skip_unscannable_attachments` instead of letting it pass
/// unseen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnscannableRef {
    pub path: TextPath,
    pub kind: String,
}

/// Image metadata only; the bytes never reach a driver through this type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageRef {
    pub path: TextPath,
    pub media_type: Option<String>,
    pub size_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolDef {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Option<Value>,
    /// The `type` the tool declares (`function`, `mcp`, ...); `None` when the view could not tell.
    pub kind: Option<String>,
    /// The MCP server the tool belongs to, when it names one.
    pub server: Option<String>,
    /// Where the MCP server is, as the request wrote it (`server_url`, `mcp_servers[].url`).
    pub url: Option<String>,
    /// The connector the MCP server is reached through, as the request wrote it.
    pub connector_id: Option<String>,
    /// The JSON pointer of the definition in the body, so that it can be removed.
    pub path: TextPath,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: Value,
    pub kind: Option<String>,
    pub server: Option<String>,
    /// The JSON pointer of the call in the body, so that it can be removed.
    pub path: TextPath,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum McpPayload {
    Arguments(Value),
    Result(Value),
}

#[derive(Debug, Clone, PartialEq)]
pub struct McpCall {
    pub server: String,
    pub tool: String,
    pub payload: McpPayload,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GuardrailInput {
    pub direction: Direction,
    pub texts: Vec<TextRef>,
    pub images: Vec<ImageRef>,
    pub unscannable: Vec<UnscannableRef>,
    pub tools: Vec<ToolDef>,
    pub tool_calls: Vec<ToolCall>,
    pub structured_messages: Option<Vec<Message>>,
    pub mcp: Option<McpCall>,
    pub model: ModelGroupId,
    pub stream_holdback_chars: Option<u32>,
}

impl GuardrailInput {
    pub fn text_chars(&self) -> usize {
        self.texts.iter().map(|t| t.text.chars().count()).sum()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnOversize {
    #[default]
    FailClosed,
    EvaluatePrefix,
    Skip,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoggingScope {
    Input,
    Output,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanScope {
    pub latest_role_message_only: bool,
    pub only_scan_new_messages: bool,
    pub skip_system_message: bool,
    pub skip_tool_message: bool,
    pub scan_only_tool_results: bool,
    pub inspect_embeddings: bool,
    pub max_input_chars: Option<usize>,
    pub on_oversize: OnOversize,
    pub skip_unscannable_attachments: bool,
    pub stream_scope: StreamScope,
    pub logging_only_scope: Option<LoggingScope>,
}

impl Default for ScanScope {
    fn default() -> ScanScope {
        ScanScope {
            latest_role_message_only: false,
            only_scan_new_messages: false,
            skip_system_message: false,
            skip_tool_message: false,
            scan_only_tool_results: false,
            inspect_embeddings: false,
            max_input_chars: None,
            on_oversize: OnOversize::FailClosed,
            skip_unscannable_attachments: false,
            stream_scope: StreamScope::Both,
            logging_only_scope: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum OversizeOutcome {
    Within(GuardrailInput),
    Prefix {
        input: GuardrailInput,
        unscanned_chars: usize,
    },
    Skipped {
        unscanned_chars: usize,
    },
    Refuse,
}

impl OversizeOutcome {
    /// The least severe status the final result may carry: an unscanned tail is never
    /// reported as a clean success.
    pub fn status_floor(&self) -> Option<GuardrailStatus> {
        match self {
            OversizeOutcome::Within(_) => None,
            OversizeOutcome::Prefix { .. } => Some(GuardrailStatus::Flagged),
            OversizeOutcome::Skipped { .. } => Some(GuardrailStatus::NotRun),
            OversizeOutcome::Refuse => Some(GuardrailStatus::FailedClosed),
        }
    }
}

pub fn apply_oversize(mut input: GuardrailInput, scope: &ScanScope) -> OversizeOutcome {
    let Some(max) = scope.max_input_chars else {
        return OversizeOutcome::Within(input);
    };
    let total = input.text_chars();
    if total <= max {
        return OversizeOutcome::Within(input);
    }
    let unscanned_chars = total - max;
    match scope.on_oversize {
        OnOversize::FailClosed => OversizeOutcome::Refuse,
        OnOversize::Skip => OversizeOutcome::Skipped { unscanned_chars },
        OnOversize::EvaluatePrefix => {
            input.texts = truncate_texts(std::mem::take(&mut input.texts), max);
            OversizeOutcome::Prefix {
                input,
                unscanned_chars,
            }
        }
    }
}

fn truncate_texts(texts: Vec<TextRef>, mut budget: usize) -> Vec<TextRef> {
    let mut kept = Vec::with_capacity(texts.len());
    for mut t in texts {
        if budget == 0 {
            break;
        }
        let chars = t.text.chars().count();
        if chars > budget {
            t.text = t.text.chars().take(budget).collect();
        }
        budget = budget.saturating_sub(chars);
        kept.push(t);
    }
    kept
}
