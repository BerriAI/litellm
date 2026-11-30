//! Code execution sandboxes (design §8.23.6): create a sandbox, run code in it, delete it. The
//! local interpreter, e2b and opensandbox implement the same trait, so the RPC above them does not
//! know which one runs. Output is capped at 10 MiB and a capped result says so explicitly.

use std::time::Duration;

use async_trait::async_trait;
use litellm_util::secret::SecretValue;
use serde_json::Value;

pub const MAX_OUTPUT_BYTES: usize = 10 * 1024 * 1024;
pub const TRUNCATION_MARKER: &str = "\n[output truncated at 10485760 bytes]";

#[derive(Debug, Clone)]
pub struct CodeSandboxSpec {
    pub template: Option<String>,
    pub timeout: Duration,
    pub allow_network: bool,
    pub files: Vec<(String, Vec<u8>)>,
}

#[derive(Debug, Clone)]
pub struct SandboxHandle {
    pub id: String,
    pub endpoint: Option<String>,
    pub access: Vec<(String, SecretValue)>,
}

#[derive(Debug, Clone)]
pub struct CodeRun {
    pub language: String,
    pub code: String,
    pub timeout: Duration,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CodeOutput {
    pub stdout: String,
    pub stderr: String,
    pub error: Option<(String, String)>,
    pub truncated: bool,
    pub files: Vec<(String, Vec<u8>)>,
    pub files_refused: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CodeSandboxError {
    #[error("the sandbox service is unavailable")]
    Unavailable,
    #[error("the sandbox does not support this request: {0}")]
    Unsupported(String),
    #[error("the sandbox service rejected the request: {0}")]
    Rejected(String),
}

#[async_trait]
pub trait CodeSandbox: Send + Sync {
    fn name(&self) -> &'static str;

    async fn create(&self, spec: &CodeSandboxSpec) -> Result<SandboxHandle, CodeSandboxError>;

    async fn run(
        &self,
        handle: &SandboxHandle,
        run: &CodeRun,
    ) -> Result<CodeOutput, CodeSandboxError>;

    /// False when the sandbox was already gone.
    async fn delete(&self, handle: &SandboxHandle) -> Result<bool, CodeSandboxError>;
}

fn cut_at_char_boundary(text: &mut String, max: usize) {
    let mut end = max.min(text.len());
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text.truncate(end);
}

/// Keeps stdout first, then stderr, within the shared budget. A stream that lost bytes ends with
/// the marker, so the cut is never silent.
pub fn cap_output(mut stdout: String, mut stderr: String) -> (String, String, bool) {
    if stdout.len().saturating_add(stderr.len()) <= MAX_OUTPUT_BYTES {
        return (stdout, stderr, false);
    }
    if stdout.len() > MAX_OUTPUT_BYTES {
        cut_at_char_boundary(&mut stdout, MAX_OUTPUT_BYTES);
        stdout.push_str(TRUNCATION_MARKER);
        stderr.clear();
        stderr.push_str(TRUNCATION_MARKER);
        return (stdout, stderr, true);
    }
    cut_at_char_boundary(&mut stderr, MAX_OUTPUT_BYTES - stdout.len());
    stderr.push_str(TRUNCATION_MARKER);
    (stdout, stderr, true)
}

fn message_text(message: &Value) -> &str {
    message
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or_default()
}

fn first_text<'a>(value: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .filter_map(|key| value.get(*key).and_then(Value::as_str))
        .next()
}

/// One JSON message per line, with the `data:` prefix of server-sent events accepted and event
/// framing lines skipped.
pub fn parse_messages(body: &[u8]) -> Vec<Value> {
    String::from_utf8_lossy(body)
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            if line.is_empty()
                || [":", "event:", "id:", "retry:"]
                    .iter()
                    .any(|p| line.starts_with(p))
            {
                return None;
            }
            let data = line.strip_prefix("data:").map_or(line, str::trim);
            serde_json::from_str::<Value>(data)
                .ok()
                .filter(Value::is_object)
        })
        .collect()
}

/// stdout, stderr and the first error of a message stream, capped.
pub fn collect_output(messages: &[Value], body_truncated: bool) -> CodeOutput {
    let of_type = |kind: &str| {
        messages
            .iter()
            .filter(move |m| m.get("type").and_then(Value::as_str) == Some(kind))
            .collect::<Vec<_>>()
    };
    let stdout: String = of_type("stdout").into_iter().map(message_text).collect();
    let stderr: String = of_type("stderr").into_iter().map(message_text).collect();
    let error = of_type("error").into_iter().next().map(|message| {
        let source = message
            .get("error")
            .filter(|e| e.is_object())
            .unwrap_or(message);
        (
            first_text(source, &["ename", "name"])
                .unwrap_or_default()
                .to_owned(),
            first_text(source, &["evalue", "value", "text"])
                .unwrap_or_default()
                .to_owned(),
        )
    });
    let (mut stdout, stderr, capped) = cap_output(stdout, stderr);
    if body_truncated && !capped {
        stdout.push_str(TRUNCATION_MARKER);
    }
    CodeOutput {
        stdout,
        stderr,
        error,
        truncated: capped || body_truncated,
        files: Vec::new(),
        files_refused: Vec::new(),
    }
}

/// A sandbox id from a hosted service ends up in URL paths, so only a plain token is accepted.
pub fn valid_sandbox_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}
