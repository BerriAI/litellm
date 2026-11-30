//! CLI harness adapters (design §8.23.6): how to start one turn of claude, codex, opencode and pi,
//! and how to read what they print. Each turn is one process, the prompt goes in on stdin and the
//! events come back as JSONL on stdout. Every adapter points the CLI at the session's private
//! directory, turns telemetry and auto update off, and hands the callback token over only through
//! the environment variable the CLI documents for it.

use std::path::PathBuf;

use litellm_domain::sandbox::harness::{Harness, Permission};
use litellm_domain::sandbox::harness_wire::HarnessEventWire;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::events::{
    native_tool_names, reasoning_event, stderr_tail_text, str_field, text_event, tool_call_event,
    tool_result_event,
};

pub const TOKEN_ENV: &str = "LITELLM_HARNESS_TOKEN";
const PROVIDER_ID: &str = "litellm";
const NATIVE_ID_MAX: usize = 128;

pub fn valid_native_id(id: &str) -> bool {
    (1..=NATIVE_ID_MAX).contains(&id.len())
        && !id.starts_with('-')
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn usable_native(native: Option<&str>) -> Option<&str> {
    native.filter(|id| {
        let valid = valid_native_id(id);
        if !valid {
            tracing::warn!("a stored native session id was refused");
        }
        valid
    })
}

fn usable_pi_native(native: Option<&str>) -> Option<&str> {
    native.filter(|stored| {
        let valid = valid_native_id(stored.split_once('@').map_or(stored, |(id, _)| id));
        if !valid {
            tracing::warn!("a stored native session id was refused");
        }
        valid
    })
}

pub struct CliContext {
    pub harness: Harness,
    pub model: String,
    pub permissions: Permission,
    pub instructions: Option<String>,
    pub disable_tools: Vec<String>,
    pub callback_base: String,
    pub token: SecretValue,
    pub private_dir: PathBuf,
    pub workspace: PathBuf,
    pub max_turns: Option<u32>,
    pub container: bool,
    pub thread_id: String,
}

impl CliContext {
    fn private(&self) -> String {
        self.private_dir.display().to_string()
    }

    fn v1_base(&self) -> String {
        format!("{}/v1", self.callback_base.trim_end_matches('/'))
    }

    fn root_base(&self) -> String {
        self.callback_base.trim_end_matches('/').to_owned()
    }
}

pub struct CliPlan {
    pub argv: Vec<String>,
    pub env: Vec<(String, SecretValue)>,
    pub stdin: String,
    pub keep_stdin_open: bool,
}

pub enum Fed {
    Event(HarnessEventWire),
    Approval {
        request_id: String,
        tool: String,
        input: Value,
    },
}

pub trait StreamState: Send {
    fn feed(&mut self, line: &Value) -> Vec<Fed>;
    fn native_session_id(&self) -> Option<String>;
    fn finish(&self, exit_code: i32, stderr_tail: &[String]) -> Result<String, String>;
}

pub trait CliAdapter: Send + Sync {
    fn binary(&self) -> &'static str;
    fn prepare(&self, ctx: &CliContext) -> Vec<(String, Vec<u8>)>;
    fn plan(&self, ctx: &CliContext, prompt: &str, native_session_id: Option<&str>) -> CliPlan;
    fn new_state(&self) -> Box<dyn StreamState>;
}

pub fn adapter_for(harness: Harness) -> Option<Box<dyn CliAdapter>> {
    match harness {
        Harness::ClaudeCode => Some(Box::new(ClaudeAdapter)),
        Harness::Codex => Some(Box::new(CodexAdapter)),
        Harness::Opencode => Some(Box::new(OpencodeAdapter)),
        Harness::Pi => Some(Box::new(PiAdapter)),
        Harness::Deepagents => Some(Box::new(super::deepagents::DeepagentsAdapter)),
        Harness::ToolLoop => None,
    }
}

fn plain(pairs: &[(&str, &str)]) -> Vec<(String, SecretValue)> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_owned(), SecretValue::new(*v)))
        .collect()
}

fn strings(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|p| (*p).to_owned()).collect()
}

fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

fn object_or_empty(value: Option<&Value>) -> Value {
    match value {
        Some(v) if truthy(Some(v)) => v.clone(),
        _ => json!({}),
    }
}

fn object_or_wrapped(value: Option<&Value>, key: &str) -> Value {
    match value {
        Some(Value::Object(o)) => Value::Object(o.clone()),
        other => json!({ key: other.cloned().unwrap_or(Value::Null) }),
    }
}

fn json_text(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_default()
}

fn display_text(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => json_text(other),
    }
}

fn exit_detail(tail: &[String], fallback: &str) -> String {
    let text = stderr_tail_text(tail);
    if text.is_empty() {
        fallback.to_owned()
    } else {
        text
    }
}

// ---------------------------------------------------------------------------------------------
// claude

const CLAUDE_TOOLS: &[(&str, &str)] = &[
    ("Read", "read"),
    ("Write", "write"),
    ("Edit", "edit"),
    ("MultiEdit", "edit"),
    ("Bash", "bash"),
    ("Glob", "glob"),
    ("Grep", "grep"),
    ("WebSearch", "web_search"),
    ("LS", "ls"),
];

const CLAUDE_DENY: &[(&str, &[&str])] = &[
    ("read", &["Read"]),
    ("write", &["Write"]),
    ("edit", &["Edit", "MultiEdit"]),
    ("bash", &["Bash"]),
    ("glob", &["Glob"]),
    ("grep", &["Grep"]),
    ("web_search", &["WebSearch"]),
    ("ls", &["LS"]),
];

pub struct ClaudeAdapter;

#[derive(Default)]
struct ClaudeState {
    session_id: Option<String>,
    text_parts: Vec<String>,
    result_seen: bool,
    result_text: Option<String>,
    is_error: bool,
    errors: Vec<String>,
}

impl ClaudeState {
    fn final_text(&self) -> String {
        self.result_text
            .clone()
            .unwrap_or_else(|| self.text_parts.concat())
    }
}

fn message_blocks(event: &Value) -> Vec<Value> {
    match event.get("message").and_then(|m| m.get("content")) {
        Some(Value::String(text)) => vec![json!({"type": "text", "text": text})],
        Some(Value::Array(blocks)) => blocks.clone(),
        _ => Vec::new(),
    }
}

fn stringify_tool_output(content: Option<&Value>) -> String {
    match content {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .map(|block| match block {
                Value::Object(_) if str_field(block, "type") == Some("text") => {
                    str_field(block, "text").unwrap_or_default().to_owned()
                }
                Value::String(s) => s.clone(),
                other => json_text(other),
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Some(other) => json_text(other),
    }
}

impl StreamState for ClaudeState {
    fn feed(&mut self, line: &Value) -> Vec<Fed> {
        let mut out = Vec::new();
        match str_field(line, "type") {
            Some("assistant") => {
                let synthetic = line
                    .get("message")
                    .and_then(|m| str_field(m, "model"))
                    .is_some_and(|m| m == "<synthetic>");
                if truthy(line.get("parent_tool_use_id")) || synthetic {
                    return out;
                }
                for block in message_blocks(line) {
                    match str_field(&block, "type") {
                        Some("text") => {
                            if let Some(text) = str_field(&block, "text").filter(|t| !t.is_empty())
                            {
                                self.text_parts.push(text.to_owned());
                                out.push(Fed::Event(text_event(text)));
                            }
                        }
                        Some("thinking") => {
                            if let Some(text) =
                                str_field(&block, "thinking").filter(|t| !t.is_empty())
                            {
                                out.push(Fed::Event(reasoning_event(text)));
                            }
                        }
                        Some("tool_use") => {
                            let native = str_field(&block, "name").unwrap_or_default();
                            out.push(Fed::Event(tool_call_event(
                                str_field(&block, "id").unwrap_or_default(),
                                native,
                                CLAUDE_TOOLS,
                                object_or_empty(block.get("input")),
                                !native.starts_with("mcp__"),
                            )));
                        }
                        _ => {}
                    }
                }
            }
            Some("user") => {
                if truthy(line.get("parent_tool_use_id")) {
                    return out;
                }
                for block in message_blocks(line) {
                    if str_field(&block, "type") == Some("tool_result") {
                        out.push(Fed::Event(tool_result_event(
                            str_field(&block, "tool_use_id").unwrap_or_default(),
                            stringify_tool_output(block.get("content")),
                            truthy(block.get("is_error")),
                        )));
                    }
                }
            }
            Some("system") => match str_field(line, "subtype") {
                Some("init") => {
                    if let Some(id) = str_field(line, "session_id").filter(|s| !s.is_empty()) {
                        self.session_id = Some(id.to_owned());
                    }
                }
                Some("compact_boundary") => {
                    let before = line
                        .get("compact_metadata")
                        .and_then(|m| m.get("pre_tokens"))
                        .and_then(Value::as_u64);
                    out.push(Fed::Event(HarnessEventWire::Compaction {
                        tokens_before: before,
                        tokens_after: None,
                    }));
                }
                _ => {}
            },
            Some("result") => {
                self.result_seen = true;
                self.is_error = truthy(line.get("is_error"));
                self.result_text = str_field(line, "result").map(str::to_owned);
                self.errors = line
                    .get("errors")
                    .and_then(Value::as_array)
                    .map(|items| items.iter().map(|e| display_text(Some(e))).collect())
                    .unwrap_or_default();
                if let Some(id) = str_field(line, "session_id").filter(|s| !s.is_empty()) {
                    self.session_id = Some(id.to_owned());
                }
            }
            _ => {}
        }
        out
    }

    fn native_session_id(&self) -> Option<String> {
        self.session_id.clone().filter(|id| valid_native_id(id))
    }

    fn finish(&self, exit_code: i32, stderr_tail: &[String]) -> Result<String, String> {
        if exit_code == 0 && self.result_seen && !self.is_error {
            return Ok(self.final_text());
        }
        let mut reason = self.result_text.clone().unwrap_or_default();
        if reason.is_empty() {
            reason = self.errors.join("; ");
        }
        if reason.is_empty() {
            reason = if self.result_seen {
                "unknown error".to_owned()
            } else {
                "no result event".to_owned()
            };
        }
        let message = format!("claude exited with code {exit_code}: {reason}");
        let tail = stderr_tail_text(stderr_tail);
        Err(if tail.is_empty() {
            message
        } else {
            format!("{message}\nstderr:\n{tail}")
        })
    }
}

impl CliAdapter for ClaudeAdapter {
    fn binary(&self) -> &'static str {
        "claude"
    }

    fn prepare(&self, _ctx: &CliContext) -> Vec<(String, Vec<u8>)> {
        Vec::new()
    }

    fn plan(&self, ctx: &CliContext, prompt: &str, native: Option<&str>) -> CliPlan {
        let native = usable_native(native);
        let mode = match ctx.permissions {
            Permission::ReadOnly => "plan",
            Permission::Ask => "default",
            Permission::Edit => "acceptEdits",
            Permission::Full => "bypassPermissions",
        };
        let mut argv = strings(&[
            "claude",
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--input-format",
            "text",
            "--permission-mode",
            mode,
        ]);
        if !ctx.model.is_empty() {
            argv.extend(strings(&["--model", &ctx.model]));
        }
        argv.extend(strings(&["--setting-sources", "user"]));
        if let Some(instructions) = ctx.instructions.as_deref().filter(|i| !i.is_empty()) {
            argv.extend(strings(&["--append-system-prompt", instructions]));
        }
        if let Some(max) = ctx.max_turns {
            argv.extend(strings(&["--max-turns", &max.to_string()]));
        }
        let denied = native_tool_names(&ctx.disable_tools, CLAUDE_DENY);
        if !denied.is_empty() {
            argv.extend(strings(&["--disallowedTools", &denied.join(",")]));
        }
        if let Some(id) = native {
            argv.extend(strings(&["--resume", id]));
        }
        let mut env = plain(&[
            ("DISABLE_TELEMETRY", "1"),
            ("DISABLE_ERROR_REPORTING", "1"),
            ("DISABLE_AUTOUPDATER", "1"),
            ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"),
            ("ANTHROPIC_BASE_URL", &ctx.root_base()),
            ("ANTHROPIC_API_KEY", ""),
            ("CLAUDE_CONFIG_DIR", &ctx.private()),
        ]);
        env.push(("ANTHROPIC_AUTH_TOKEN".to_owned(), ctx.token.clone()));
        if !ctx.model.is_empty() {
            env.extend(plain(&[
                ("ANTHROPIC_MODEL", &ctx.model),
                ("ANTHROPIC_SMALL_FAST_MODEL", &ctx.model),
            ]));
        }
        CliPlan {
            argv,
            env,
            stdin: prompt.to_owned(),
            keep_stdin_open: false,
        }
    }

    fn new_state(&self) -> Box<dyn StreamState> {
        Box::<ClaudeState>::default()
    }
}

// ---------------------------------------------------------------------------------------------
// codex

pub struct CodexAdapter;

#[derive(Default)]
struct CodexState {
    thread_id: Option<String>,
    final_text: String,
    error: Option<String>,
    failed: bool,
    started: Vec<String>,
}

fn codex_tool_input(item: &Value) -> (String, String, Value, bool) {
    match str_field(item, "type") {
        Some("command_execution") => (
            "bash".to_owned(),
            "command_execution".to_owned(),
            json!({"command": item.get("command").cloned().unwrap_or_else(|| json!(""))}),
            true,
        ),
        Some("file_change") => (
            "edit".to_owned(),
            "apply_patch".to_owned(),
            json!({"changes": object_or_empty_list(item.get("changes"))}),
            true,
        ),
        Some("web_search") => (
            "web_search".to_owned(),
            "web_search".to_owned(),
            json!({"query": item.get("query").cloned().unwrap_or_else(|| json!(""))}),
            true,
        ),
        _ => {
            let server = str_field(item, "server").unwrap_or_default();
            let tool = str_field(item, "tool").unwrap_or_default();
            let name = if server.is_empty() {
                tool.to_owned()
            } else {
                format!("{server}.{tool}")
            };
            (
                name,
                tool.to_owned(),
                object_or_wrapped(item.get("arguments"), "arguments"),
                false,
            )
        }
    }
}

fn object_or_empty_list(value: Option<&Value>) -> Value {
    match value {
        Some(v @ Value::Array(_)) => v.clone(),
        _ => json!([]),
    }
}

fn codex_tool_output(item: &Value) -> (String, bool) {
    let failed = str_field(item, "status") == Some("failed");
    match str_field(item, "type") {
        Some("command_execution") => {
            let nonzero = item
                .get("exit_code")
                .and_then(Value::as_i64)
                .is_some_and(|c| c != 0);
            (
                str_field(item, "aggregated_output")
                    .unwrap_or_default()
                    .to_owned(),
                failed || nonzero,
            )
        }
        Some("file_change") => {
            let lines: Vec<String> = item
                .get("changes")
                .and_then(Value::as_array)
                .map(|changes| {
                    changes
                        .iter()
                        .map(|c| {
                            format!(
                                "{} {}",
                                str_field(c, "kind").unwrap_or_default(),
                                str_field(c, "path").unwrap_or_default()
                            )
                            .trim()
                            .to_owned()
                        })
                        .collect()
                })
                .unwrap_or_default();
            (lines.join("\n"), failed)
        }
        Some("web_search") => (String::new(), failed),
        _ => {
            if let Some(error) = item.get("error").filter(|e| truthy(Some(e))) {
                let message = error
                    .get("message")
                    .map_or_else(|| display_text(Some(error)), |m| display_text(Some(m)));
                return (message, true);
            }
            match item.get("result") {
                None | Some(Value::Null) => (String::new(), failed),
                Some(Value::String(s)) => (s.clone(), failed),
                Some(other) => (json_text(other), failed),
            }
        }
    }
}

impl StreamState for CodexState {
    fn feed(&mut self, line: &Value) -> Vec<Fed> {
        let mut out = Vec::new();
        let kind = str_field(line, "type").unwrap_or_default();
        match kind {
            "thread.started" => {
                if let Some(id) = str_field(line, "thread_id").filter(|s| !s.is_empty()) {
                    self.thread_id = Some(id.to_owned());
                }
            }
            "item.started" | "item.updated" | "item.completed" => {
                let Some(item) = line.get("item").filter(|i| i.is_object()) else {
                    return out;
                };
                let completed = kind == "item.completed";
                let item_id = str_field(item, "id").unwrap_or_default();
                match str_field(item, "type") {
                    Some("agent_message") => {
                        if completed {
                            let text = str_field(item, "text").unwrap_or_default();
                            self.final_text = text.to_owned();
                            if !text.is_empty() {
                                out.push(Fed::Event(text_event(text)));
                            }
                        }
                    }
                    Some("reasoning") => {
                        let text = str_field(item, "text").unwrap_or_default();
                        if completed && !text.is_empty() {
                            out.push(Fed::Event(reasoning_event(text)));
                        }
                    }
                    Some("command_execution" | "file_change" | "web_search" | "mcp_tool_call") => {
                        if !self.started.iter().any(|s| s == item_id) {
                            self.started.push(item_id.to_owned());
                            let (name, native, input, builtin) = codex_tool_input(item);
                            out.push(Fed::Event(HarnessEventWire::ToolCall {
                                id: item_id.to_owned(),
                                name,
                                native_name: native,
                                input,
                                builtin,
                            }));
                        }
                        if completed {
                            let (output, is_error) = codex_tool_output(item);
                            out.push(Fed::Event(tool_result_event(item_id, output, is_error)));
                        }
                    }
                    _ => {}
                }
            }
            "error" => {
                self.error = Some(
                    str_field(line, "message")
                        .filter(|m| !m.is_empty())
                        .unwrap_or("codex reported an error")
                        .to_owned(),
                );
            }
            "turn.failed" => {
                let message = line
                    .get("error")
                    .map(|e| {
                        e.get("message")
                            .map_or_else(|| display_text(Some(e)), |m| display_text(Some(m)))
                    })
                    .filter(|m| !m.is_empty());
                self.error = Some(
                    message
                        .or_else(|| self.error.clone())
                        .unwrap_or_else(|| "codex turn failed".to_owned()),
                );
                self.failed = true;
            }
            _ => {}
        }
        out
    }

    fn native_session_id(&self) -> Option<String> {
        self.thread_id.clone().filter(|id| valid_native_id(id))
    }

    fn finish(&self, exit_code: i32, stderr_tail: &[String]) -> Result<String, String> {
        if self.failed {
            return Err(format!(
                "codex turn failed: {}",
                self.error.clone().unwrap_or_default()
            ));
        }
        if exit_code != 0 {
            let fallback = self.error.clone().unwrap_or_else(|| "no output".to_owned());
            return Err(format!(
                "codex exited with code {exit_code}: {}",
                exit_detail(stderr_tail, &fallback)
            ));
        }
        Ok(self.final_text.clone())
    }
}

fn toml_string(value: &str) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "\"\"".to_owned())
}

impl CliAdapter for CodexAdapter {
    fn binary(&self) -> &'static str {
        "codex"
    }

    fn prepare(&self, _ctx: &CliContext) -> Vec<(String, Vec<u8>)> {
        Vec::new()
    }

    fn plan(&self, ctx: &CliContext, prompt: &str, native: Option<&str>) -> CliPlan {
        let native = usable_native(native);
        let mut argv = match native {
            Some(id) => strings(&["codex", "exec", "resume", id]),
            None => strings(&["codex", "exec"]),
        };
        argv.extend(strings(&["--json", "--skip-git-repo-check"]));
        if !ctx.model.is_empty() {
            argv.extend(strings(&["-m", &ctx.model]));
        }
        let prefix = format!("model_providers.{PROVIDER_ID}");
        let provider = [
            format!("model_provider={PROVIDER_ID}"),
            format!("{prefix}.name={PROVIDER_ID}"),
            format!("{prefix}.base_url={}", toml_string(&ctx.v1_base())),
            format!("{prefix}.env_key={TOKEN_ENV}"),
            format!("{prefix}.wire_api=responses"),
            "approval_policy=never".to_owned(),
        ];
        for item in &provider {
            argv.extend(strings(&["-c", item]));
        }
        let read_only = ctx.permissions == Permission::ReadOnly;
        if !read_only && ctx.container {
            argv.push("--dangerously-bypass-approvals-and-sandbox".to_owned());
        } else {
            let mode = if read_only {
                "read-only"
            } else {
                "workspace-write"
            };
            if native.is_some() {
                argv.extend(strings(&[
                    "-c",
                    &format!("sandbox_mode={}", toml_string(mode)),
                ]));
            } else {
                argv.extend(strings(&["--sandbox", mode]));
            }
        }
        let mut features = vec![
            "web_search=disabled".to_owned(),
            "check_for_update_on_startup=false".to_owned(),
            "analytics.enabled=false".to_owned(),
        ];
        if let Some(instructions) = ctx.instructions.as_deref().filter(|i| !i.is_empty()) {
            features.push(format!(
                "developer_instructions={}",
                toml_string(instructions)
            ));
        }
        for item in &features {
            argv.extend(strings(&["-c", item]));
        }
        if native.is_none() {
            argv.extend(strings(&["-C", &ctx.workspace.display().to_string()]));
        }
        argv.push("-".to_owned());
        let mut env = plain(&[("CODEX_HOME", &ctx.private())]);
        env.push((TOKEN_ENV.to_owned(), ctx.token.clone()));
        CliPlan {
            argv,
            env,
            stdin: prompt.to_owned(),
            keep_stdin_open: false,
        }
    }

    fn new_state(&self) -> Box<dyn StreamState> {
        Box::<CodexState>::default()
    }
}

// ---------------------------------------------------------------------------------------------
// opencode

pub struct OpencodeAdapter;

const OPENCODE_SESSION_TITLE: &str = "litellm-harness";
const OPENCODE_INSTRUCTIONS: &str = "instructions.md";
const OPENCODE_XDG: [&str; 4] = ["config", "data", "state", "cache"];

const OPENCODE_TOOLS: &[(&str, &str)] = &[
    ("read", "read"),
    ("write", "write"),
    ("edit", "edit"),
    ("multiedit", "edit"),
    ("patch", "edit"),
    ("apply_patch", "edit"),
    ("bash", "bash"),
    ("glob", "glob"),
    ("grep", "grep"),
    ("list", "ls"),
    ("webfetch", "web_search"),
    ("websearch", "web_search"),
];

const OPENCODE_EXTRA_BUILTIN: [&str; 10] = [
    "task",
    "todowrite",
    "todoread",
    "skill",
    "invalid",
    "question",
    "lsp",
    "codesearch",
    "plan_enter",
    "plan_exit",
];

const OPENCODE_DENY: &[(&str, &[&str])] = &[
    ("read", &["read"]),
    ("write", &["edit"]),
    ("edit", &["edit"]),
    ("bash", &["bash"]),
    ("glob", &["glob"]),
    ("grep", &["grep"]),
    ("ls", &["list"]),
    ("web_search", &["webfetch", "websearch"]),
];

#[derive(Default)]
struct OpencodeState {
    session_id: Option<String>,
    final_text: String,
    error: Option<String>,
    step_texts: Vec<String>,
}

fn opencode_error_message(error: Option<&Value>) -> String {
    let fallback = "opencode reported an error".to_owned();
    let Some(error @ Value::Object(_)) = error else {
        return error
            .filter(|e| truthy(Some(e)))
            .map_or(fallback, |e| display_text(Some(e)));
    };
    if let Some(message) = error
        .get("data")
        .and_then(|d| str_field(d, "message"))
        .filter(|m| !m.is_empty())
    {
        return message.to_owned();
    }
    str_field(error, "name")
        .filter(|n| !n.is_empty())
        .map_or(fallback, str::to_owned)
}

impl StreamState for OpencodeState {
    fn feed(&mut self, line: &Value) -> Vec<Fed> {
        let mut out = Vec::new();
        if self.session_id.is_none()
            && let Some(id) = str_field(line, "sessionID").filter(|s| !s.is_empty())
        {
            self.session_id = Some(id.to_owned());
        }
        let empty = json!({});
        let part = line.get("part").filter(|p| p.is_object()).unwrap_or(&empty);
        match str_field(line, "type") {
            Some("step_start") => self.step_texts.clear(),
            Some("text") => {
                let text = str_field(part, "text").unwrap_or_default();
                if !text.is_empty() {
                    self.step_texts.push(text.to_owned());
                    self.final_text = self.step_texts.join("\n\n");
                    out.push(Fed::Event(text_event(text)));
                }
            }
            Some("reasoning") => {
                let text = str_field(part, "text").unwrap_or_default();
                if !text.is_empty() {
                    out.push(Fed::Event(reasoning_event(text)));
                }
            }
            Some("tool_use") => out.extend(opencode_tool_events(part)),
            Some("error") => {
                let message = opencode_error_message(line.get("error"));
                self.error = Some(match self.error.take() {
                    Some(previous) => format!("{previous}\n{message}"),
                    None => message,
                });
            }
            _ => {}
        }
        out
    }

    fn native_session_id(&self) -> Option<String> {
        self.session_id.clone().filter(|id| valid_native_id(id))
    }

    fn finish(&self, exit_code: i32, stderr_tail: &[String]) -> Result<String, String> {
        if let Some(error) = self.error.as_deref().filter(|e| !e.is_empty()) {
            return Err(format!("opencode turn failed: {error}"));
        }
        if exit_code != 0 {
            return Err(format!(
                "opencode exited with code {exit_code}: {}",
                exit_detail(stderr_tail, "no output")
            ));
        }
        Ok(self.final_text.clone())
    }
}

fn opencode_tool_events(part: &Value) -> Vec<Fed> {
    let native = str_field(part, "tool").unwrap_or_default();
    let call_id = str_field(part, "callID")
        .filter(|c| !c.is_empty())
        .or_else(|| str_field(part, "id"))
        .unwrap_or_default();
    let empty = json!({});
    let state = part
        .get("state")
        .filter(|s| s.is_object())
        .unwrap_or(&empty);
    let builtin = OPENCODE_TOOLS.iter().any(|(n, _)| *n == native)
        || OPENCODE_EXTRA_BUILTIN.contains(&native);
    let call = tool_call_event(
        call_id,
        native,
        OPENCODE_TOOLS,
        object_or_wrapped(state.get("input"), "input"),
        builtin,
    );
    if str_field(state, "status") == Some("error") {
        let message = ["error", "output"]
            .iter()
            .filter_map(|k| state.get(*k))
            .find(|v| truthy(Some(v)))
            .map_or_else(|| "tool failed".to_owned(), |v| display_text(Some(v)));
        return vec![
            Fed::Event(call),
            Fed::Event(tool_result_event(call_id, message, true)),
        ];
    }
    let output = display_text(state.get("output"));
    vec![
        Fed::Event(call),
        Fed::Event(tool_result_event(call_id, output, native == "invalid")),
    ]
}

fn opencode_permission_json(permissions: Permission, disable_tools: &[String]) -> String {
    let base: Vec<(&str, &str)> = match permissions {
        Permission::Edit => vec![("edit", "allow"), ("bash", "deny"), ("webfetch", "allow")],
        Permission::Full => vec![("*", "allow")],
        Permission::ReadOnly | Permission::Ask => {
            vec![("edit", "deny"), ("bash", "deny"), ("webfetch", "deny")]
        }
    };
    let denied = native_tool_names(disable_tools, OPENCODE_DENY);
    let mut entries: Vec<(String, &str)> = base
        .into_iter()
        .filter(|(key, _)| !denied.iter().any(|d| d == key))
        .map(|(key, value)| (key.to_owned(), value))
        .collect();
    entries.extend(denied.into_iter().map(|d| (d, "deny")));
    let body: Vec<String> = entries
        .iter()
        .map(|(key, value)| format!("{}:{}", toml_string(key), toml_string(value)))
        .collect();
    format!("{{{}}}", body.join(","))
}

fn opencode_config(ctx: &CliContext, instructions_path: Option<String>) -> String {
    let qualified = format!("{PROVIDER_ID}/{}", ctx.model);
    let provider = json!({
        PROVIDER_ID: {
            "npm": "@ai-sdk/openai-compatible",
            "name": "LiteLLM",
            "options": {
                "baseURL": ctx.v1_base(),
                "apiKey": format!("{{env:{TOKEN_ENV}}}"),
            },
            "models": { ctx.model.clone(): {} },
        }
    });
    let mut parts = vec![
        format!("\"provider\":{}", json_text(&provider)),
        format!("\"enabled_providers\":{}", json_text(&json!([PROVIDER_ID]))),
        format!("\"model\":{}", toml_string(&qualified)),
        format!("\"small_model\":{}", toml_string(&qualified)),
        format!(
            "\"permission\":{}",
            opencode_permission_json(ctx.permissions, &ctx.disable_tools)
        ),
        "\"autoupdate\":false".to_owned(),
        "\"share\":\"disabled\"".to_owned(),
    ];
    if let Some(path) = instructions_path {
        parts.push(format!("\"instructions\":{}", json_text(&json!([path]))));
    }
    format!("{{{}}}", parts.join(","))
}

impl CliAdapter for OpencodeAdapter {
    fn binary(&self) -> &'static str {
        "opencode"
    }

    fn prepare(&self, ctx: &CliContext) -> Vec<(String, Vec<u8>)> {
        match ctx.instructions.as_deref().filter(|i| !i.is_empty()) {
            Some(text) => vec![(OPENCODE_INSTRUCTIONS.to_owned(), text.as_bytes().to_vec())],
            None => Vec::new(),
        }
    }

    fn plan(&self, ctx: &CliContext, prompt: &str, native: Option<&str>) -> CliPlan {
        let native = usable_native(native);
        let mut argv = strings(&[
            "opencode",
            "run",
            "--pure",
            "--format",
            "json",
            "--thinking",
            "-m",
            &format!("{PROVIDER_ID}/{}", ctx.model),
        ]);
        match native {
            Some(id) => argv.extend(strings(&["--session", id])),
            None => argv.extend(strings(&["--title", OPENCODE_SESSION_TITLE])),
        }
        let private = ctx.private();
        let instructions_path = ctx
            .instructions
            .as_deref()
            .filter(|i| !i.is_empty())
            .map(|_| format!("{private}/{OPENCODE_INSTRUCTIONS}"));
        let mut env = plain(&[
            ("OPENCODE_DISABLE_AUTOUPDATE", "1"),
            ("OPENCODE_DISABLE_MODELS_FETCH", "1"),
            ("OPENCODE_DISABLE_LSP_DOWNLOAD", "1"),
            ("OPENCODE_DISABLE_SHARE", "1"),
            ("OPENCODE_DISABLE_DEFAULT_PLUGINS", "1"),
            ("OPENCODE_DISABLE_CLAUDE_CODE", "1"),
            ("OPENCODE_DISABLE_EXTERNAL_SKILLS", "1"),
            ("OPENCODE_CONFIG", ""),
            ("OPENCODE_CONFIG_DIR", ""),
            ("OPENCODE_PERMISSION", ""),
            ("OPENCODE_AUTH_CONTENT", ""),
        ]);
        for sub in OPENCODE_XDG {
            env.push((
                format!("XDG_{}_HOME", sub.to_ascii_uppercase()),
                SecretValue::new(format!("{private}/xdg/{sub}")),
            ));
        }
        env.push((
            "OPENCODE_CONFIG_CONTENT".to_owned(),
            SecretValue::new(opencode_config(ctx, instructions_path)),
        ));
        env.push((TOKEN_ENV.to_owned(), ctx.token.clone()));
        CliPlan {
            argv,
            env,
            stdin: prompt.to_owned(),
            keep_stdin_open: false,
        }
    }

    fn new_state(&self) -> Box<dyn StreamState> {
        Box::<OpencodeState>::default()
    }
}

// ---------------------------------------------------------------------------------------------
// pi

pub struct PiAdapter;

const PI_INSTRUCTIONS: &str = "instructions.md";
const PI_TOOLS: &[(&str, &str)] = &[
    ("read", "read"),
    ("write", "write"),
    ("edit", "edit"),
    ("bash", "bash"),
    ("powershell", "bash"),
    ("find", "glob"),
    ("grep", "grep"),
    ("ls", "ls"),
];
const PI_DENY: &[(&str, &[&str])] = &[
    ("read", &["read"]),
    ("write", &["write"]),
    ("edit", &["edit"]),
    ("bash", &["bash", "powershell"]),
    ("glob", &["find"]),
    ("grep", &["grep"]),
    ("ls", &["ls"]),
];
const PI_FAILED: &[(&str, &str)] = &[
    ("error", "the model call failed"),
    ("aborted", "aborted"),
    ("length", "the reply hit the model's output token limit"),
];

#[derive(Default)]
struct PiState {
    session_id: Option<String>,
    session_cwd: Option<String>,
    final_text: String,
    stop_reason: Option<String>,
    error: Option<String>,
}

fn text_of_blocks(content: Option<&Value>) -> String {
    content
        .and_then(Value::as_array)
        .map(|blocks| {
            blocks
                .iter()
                .filter(|b| str_field(b, "type") == Some("text"))
                .map(|b| str_field(b, "text").unwrap_or_default())
                .collect::<String>()
        })
        .unwrap_or_default()
}

impl StreamState for PiState {
    fn feed(&mut self, line: &Value) -> Vec<Fed> {
        let mut out = Vec::new();
        match str_field(line, "type") {
            Some("session") => {
                if self.session_id.is_none()
                    && let Some(id) = str_field(line, "id")
                {
                    self.session_id = Some(id.to_owned());
                    self.session_cwd = str_field(line, "cwd").map(str::to_owned);
                }
            }
            Some("message_update") => {
                let update = line.get("assistantMessageEvent");
                let delta = update
                    .and_then(|u| str_field(u, "delta"))
                    .unwrap_or_default();
                if !delta.is_empty() {
                    match update.and_then(|u| str_field(u, "type")) {
                        Some("text_delta") => out.push(Fed::Event(text_event(delta))),
                        Some("thinking_delta") => out.push(Fed::Event(reasoning_event(delta))),
                        _ => {}
                    }
                }
            }
            Some("message_end") => {
                let message = line.get("message");
                if message.and_then(|m| str_field(m, "role")) == Some("assistant") {
                    self.final_text = text_of_blocks(message.and_then(|m| m.get("content")));
                    self.stop_reason = message
                        .and_then(|m| str_field(m, "stopReason"))
                        .map(str::to_owned);
                    self.error = message
                        .and_then(|m| str_field(m, "errorMessage"))
                        .map(str::to_owned);
                }
            }
            Some("tool_execution_start") => {
                let native = str_field(line, "toolName").unwrap_or_default();
                let builtin = PI_TOOLS.iter().any(|(n, _)| *n == native)
                    || native == "codemode"
                    || native == "tool_search";
                out.push(Fed::Event(tool_call_event(
                    str_field(line, "toolCallId").unwrap_or_default(),
                    native,
                    PI_TOOLS,
                    object_or_empty(line.get("args")),
                    builtin,
                )));
            }
            Some("tool_execution_end") => {
                let output = match line.get("result") {
                    None | Some(Value::Null) => String::new(),
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => text_of_blocks(other.get("content")),
                };
                out.push(Fed::Event(tool_result_event(
                    str_field(line, "toolCallId").unwrap_or_default(),
                    output,
                    truthy(line.get("isError")),
                )));
            }
            Some("agent_settled") if line.get("aborted") == Some(&Value::Bool(true)) => {
                self.stop_reason = Some("aborted".to_owned());
            }
            _ => {}
        }
        out
    }

    fn native_session_id(&self) -> Option<String> {
        match (&self.session_id, &self.session_cwd) {
            (Some(id), Some(cwd)) if valid_native_id(id) => Some(format!("{id}@{cwd}")),
            (Some(id), None) if valid_native_id(id) => Some(id.clone()),
            _ => None,
        }
    }

    fn finish(&self, exit_code: i32, stderr_tail: &[String]) -> Result<String, String> {
        let reason = self.stop_reason.as_deref().unwrap_or_default();
        if let Some((_, failure)) = PI_FAILED.iter().find(|(r, _)| *r == reason) {
            let detail = self.error.clone().unwrap_or_else(|| (*failure).to_owned());
            return Err(format!("pi turn failed: {detail}"));
        }
        if exit_code != 0 {
            return Err(format!(
                "pi exited with code {exit_code}: {}",
                exit_detail(stderr_tail, "no output")
            ));
        }
        if self.stop_reason.is_none() {
            return Err(format!(
                "pi exited without a reply: {}",
                exit_detail(stderr_tail, "no output")
            ));
        }
        Ok(self.final_text.clone())
    }
}

fn pi_tools(permissions: Permission) -> &'static [&'static str] {
    match permissions {
        Permission::Full => &["read", "bash", "edit", "write", "grep", "find", "ls"],
        Permission::Edit => &["read", "edit", "write", "grep", "find", "ls"],
        Permission::ReadOnly | Permission::Ask => &["read", "grep", "find", "ls"],
    }
}

impl CliAdapter for PiAdapter {
    fn binary(&self) -> &'static str {
        "pi"
    }

    fn prepare(&self, ctx: &CliContext) -> Vec<(String, Vec<u8>)> {
        let models = json!({
            "providers": {
                PROVIDER_ID: {
                    "baseUrl": ctx.v1_base(),
                    "api": "openai-completions",
                    "apiKey": format!("${TOKEN_ENV}"),
                    "compat": {"supportsStore": false},
                    "models": [{"id": ctx.model}],
                }
            }
        });
        let mut files = vec![(
            "agent/models.json".to_owned(),
            json_text(&models).into_bytes(),
        )];
        if let Some(text) = ctx.instructions.as_deref().filter(|i| !i.is_empty()) {
            files.push((PI_INSTRUCTIONS.to_owned(), text.as_bytes().to_vec()));
        }
        files
    }

    fn plan(&self, ctx: &CliContext, prompt: &str, native: Option<&str>) -> CliPlan {
        let native = usable_pi_native(native);
        let private = ctx.private();
        let mut argv = strings(&[
            "pi",
            "--mode",
            "json",
            "--no-approve",
            "--no-skills",
            "--provider",
            PROVIDER_ID,
            "--model",
            &ctx.model,
            "--session-dir",
            &format!("{private}/sessions"),
        ]);
        if let Some(native) = native {
            let (id, saved) = native.split_once('@').unwrap_or((native, ""));
            let workdir = ctx.workspace.display().to_string();
            let flag = if !saved.is_empty() && saved != workdir {
                "--fork"
            } else {
                "--session"
            };
            argv.extend(strings(&[flag, id]));
        }
        argv.extend(strings(&["--tools", &pi_tools(ctx.permissions).join(",")]));
        let denied = native_tool_names(&ctx.disable_tools, PI_DENY);
        if !denied.is_empty() {
            argv.extend(strings(&["--exclude-tools", &denied.join(",")]));
        }
        if ctx.instructions.as_deref().is_some_and(|i| !i.is_empty()) {
            argv.extend(strings(&[
                "--append-system-prompt",
                &format!("{private}/{PI_INSTRUCTIONS}"),
            ]));
        }
        let mut env = plain(&[
            ("PI_OFFLINE", "1"),
            ("PI_SKIP_VERSION_CHECK", "1"),
            ("PI_TELEMETRY", "0"),
            ("PI_CODING_AGENT_DIR", &format!("{private}/agent")),
        ]);
        env.push((TOKEN_ENV.to_owned(), ctx.token.clone()));
        CliPlan {
            argv,
            env,
            stdin: prompt.to_owned(),
            keep_stdin_open: false,
        }
    }

    fn new_state(&self) -> Box<dyn StreamState> {
        Box::<PiState>::default()
    }
}
