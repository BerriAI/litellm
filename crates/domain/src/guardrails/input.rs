//! The unified check input (§8.20.1) and the scan scope that bounds what a driver sees.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use serde_json::Value;

use super::failure::GuardrailStatus;
use super::stream::StreamScope;
use crate::ids::{ApiKeyId, ModelGroupId, OrgId, TeamId, UserId};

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

/// The bytes of an image the request carries inline (a base64 `data:` URL, an Anthropic base64
/// source, Gemini `inlineData`). `Debug` prints the size only, so the bytes reach no log.
#[derive(Clone, PartialEq, Eq)]
pub struct InlineImage {
    media_type: String,
    base64: Arc<str>,
}

impl InlineImage {
    /// `None` unless `media_type` is an `image/` type and there is a payload.
    pub fn new(media_type: &str, base64: &str) -> Option<InlineImage> {
        let media_type = media_type.trim().to_ascii_lowercase();
        let usable = media_type.starts_with("image/")
            && media_type
                .bytes()
                .all(|b| b.is_ascii_graphic() && b != b';' && b != b',');
        (usable && !base64.is_empty()).then(|| InlineImage {
            media_type,
            base64: Arc::from(base64),
        })
    }

    pub fn media_type(&self) -> &str {
        &self.media_type
    }

    pub fn base64(&self) -> &str {
        &self.base64
    }

    /// The image as a `data:` URL, which is how chat models take an inline image.
    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.media_type, self.base64)
    }
}

impl fmt::Debug for InlineImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InlineImage")
            .field("media_type", &self.media_type)
            .field("base64_chars", &self.base64.len())
            .finish()
    }
}

/// An image of the request. `content` is `None` when the view cannot read the bytes (a URL, a
/// provider file id, a payload that is not base64): a driver that has to look at the image
/// treats that as unreadable and fails closed, never as clean.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageRef {
    pub path: TextPath,
    pub media_type: Option<String>,
    pub size_bytes: Option<u64>,
    pub content: Option<InlineImage>,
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

/// Who sent the request being checked and what its headers were. Drivers that send data to a
/// third party take only the parts their declared data categories allow.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RequestFacts {
    pub key: Option<ApiKeyId>,
    pub org: Option<OrgId>,
    pub team: Option<TeamId>,
    pub user: Option<UserId>,
    pub end_user: Option<String>,
    pub email: Option<String>,
    pub headers: Vec<(String, String)>,
    pub metadata: BTreeMap<String, String>,
    /// The tags of the request, from its controls.
    pub tags: Vec<String>,
    /// The model name the client asked for.
    pub model: Option<String>,
}

/// Words that make a header name a credential: its value never reaches a guardrail.
const CREDENTIAL_WORDS: [&str; 12] = [
    "auth",
    "cookie",
    "key",
    "token",
    "secret",
    "password",
    "passwd",
    "credential",
    "session",
    "bearer",
    "jwt",
    "signature",
];

/// Whether the header `name`, in lower case, can carry a credential.
pub fn is_credential_name(name: &str) -> bool {
    CREDENTIAL_WORDS.iter().any(|word| name.contains(word))
}

/// Instance parameters the framework reads for every driver (scan scope, routing and billing
/// switches), which a driver's own configuration parser must leave alone.
pub const FRAMEWORK_PARAMS: [&str; 17] = [
    "latest_role_message_only",
    "only_scan_new_messages",
    "skip_system_message",
    "skip_tool_message",
    "scan_only_tool_results",
    "inspect_embeddings",
    "max_input_chars",
    "on_oversize",
    "skip_unscannable_attachments",
    "stream_scope",
    "logging_only_scope",
    "sticky_session_routing",
    "in_spend",
    "data_categories",
    "stream_holdback_chars",
    "sampling_rate",
    "scan_descriptions",
];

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

/// A scan parameter of an instance that is present but has the wrong type or an unknown value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("scan parameter `{0}` is invalid")]
pub struct ScanParamError(pub &'static str);

fn scan_flag(params: &Value, key: &'static str) -> Result<bool, ScanParamError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(_) => Err(ScanParamError(key)),
    }
}

fn scan_word<'a>(params: &'a Value, key: &'static str) -> Result<Option<&'a str>, ScanParamError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(word)) => Ok(Some(word)),
        Some(_) => Err(ScanParamError(key)),
    }
}

impl ScanScope {
    /// The scan parameters every driver shares (§8.20.1), read from an instance's `params`. An
    /// absent key keeps the default, a malformed one is an error so that a typo never widens or
    /// narrows what a guardrail sees.
    pub fn from_params(params: &Value) -> Result<ScanScope, ScanParamError> {
        let max_input_chars = match params.get("max_input_chars") {
            None | Some(Value::Null) => None,
            Some(value) => Some(
                value
                    .as_u64()
                    .and_then(|chars| usize::try_from(chars).ok())
                    .ok_or(ScanParamError("max_input_chars"))?,
            ),
        };
        let on_oversize = match scan_word(params, "on_oversize")? {
            None | Some("fail_closed") => OnOversize::FailClosed,
            Some("evaluate_prefix") => OnOversize::EvaluatePrefix,
            Some("skip") => OnOversize::Skip,
            Some(_) => return Err(ScanParamError("on_oversize")),
        };
        let stream_scope = match scan_word(params, "stream_scope")? {
            None | Some("both") => StreamScope::Both,
            Some("streaming") => StreamScope::Streaming,
            Some("non_streaming") => StreamScope::NonStreaming,
            Some(_) => return Err(ScanParamError("stream_scope")),
        };
        let logging_only_scope = match scan_word(params, "logging_only_scope")? {
            None => None,
            Some("input") => Some(LoggingScope::Input),
            Some("output") => Some(LoggingScope::Output),
            Some(_) => return Err(ScanParamError("logging_only_scope")),
        };
        Ok(ScanScope {
            latest_role_message_only: scan_flag(params, "latest_role_message_only")?,
            only_scan_new_messages: scan_flag(params, "only_scan_new_messages")?,
            skip_system_message: scan_flag(params, "skip_system_message")?,
            skip_tool_message: scan_flag(params, "skip_tool_message")?,
            scan_only_tool_results: scan_flag(params, "scan_only_tool_results")?,
            inspect_embeddings: scan_flag(params, "inspect_embeddings")?,
            max_input_chars,
            on_oversize,
            skip_unscannable_attachments: scan_flag(params, "skip_unscannable_attachments")?,
            stream_scope,
            logging_only_scope,
        })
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
            input.structured_messages = input
                .structured_messages
                .take()
                .map(|messages| truncate_messages(messages, max));
            OversizeOutcome::Prefix {
                input,
                unscanned_chars,
            }
        }
    }
}

fn truncate_messages(messages: Vec<Message>, mut budget: usize) -> Vec<Message> {
    let mut kept = Vec::with_capacity(messages.len());
    for mut message in messages {
        if budget == 0 {
            break;
        }
        let chars = message.text.chars().count();
        if chars > budget {
            message.text = message.text.chars().take(budget).collect();
        }
        budget = budget.saturating_sub(chars);
        kept.push(message);
    }
    kept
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
