//! The Deep Agents harness (design §8.23.6). The Python and LangGraph side is user payload inside
//! the image: an entrypoint `litellm-deepagents run ...` that reads one `prompt` line from stdin,
//! prints JSONL events and asks for approvals with `approval_request` lines that the runner
//! answers with `approval_response` lines on the same stdin. Its checkpointer is a file saver in
//! the session volume, so a turn after a runner restart finds the thread and continues it.

use std::path::Path;

use litellm_domain::sandbox::harness_wire::HarnessEventWire;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::cli::{CliAdapter, CliContext, CliPlan, Fed, StreamState, TOKEN_ENV};
use super::events::{reasoning_event, str_field, text_event, tool_result_event};

pub const BINARY: &str = "litellm-deepagents";
pub const CHECKPOINT_DIR: &str = "checkpoints";
pub const CHECKPOINT_EXT: &str = "ckpt";
const INSTRUCTIONS: &str = "instructions.md";

pub struct DeepagentsAdapter;

pub fn checkpoint_file(private_dir: &Path, thread_id: &str) -> std::path::PathBuf {
    private_dir
        .join(CHECKPOINT_DIR)
        .join(format!("{thread_id}.{CHECKPOINT_EXT}"))
}

pub fn has_checkpoint(private_dir: &Path, thread_id: &str) -> bool {
    std::fs::metadata(checkpoint_file(private_dir, thread_id))
        .is_ok_and(|m| m.is_file() && m.len() > 0)
}

#[derive(Default)]
struct DeepagentsState {
    thread_id: Option<String>,
    result: Option<String>,
    error: Option<String>,
}

impl StreamState for DeepagentsState {
    fn feed(&mut self, line: &Value) -> Vec<Fed> {
        let mut out = Vec::new();
        match str_field(line, "type") {
            Some("text") => {
                let delta = str_field(line, "delta").unwrap_or_default();
                if !delta.is_empty() {
                    out.push(Fed::Event(text_event(delta)));
                }
            }
            Some("reasoning") => {
                let delta = str_field(line, "delta").unwrap_or_default();
                if !delta.is_empty() {
                    out.push(Fed::Event(reasoning_event(delta)));
                }
            }
            Some("tool_call") => {
                let name = str_field(line, "name").unwrap_or_default();
                out.push(Fed::Event(HarnessEventWire::ToolCall {
                    id: str_field(line, "id").unwrap_or_default().to_owned(),
                    name: name.to_owned(),
                    native_name: name.to_owned(),
                    input: line.get("input").cloned().unwrap_or_else(|| json!({})),
                    builtin: false,
                }));
            }
            Some("tool_result") => {
                out.push(Fed::Event(tool_result_event(
                    str_field(line, "id").unwrap_or_default(),
                    str_field(line, "output").unwrap_or_default().to_owned(),
                    line.get("is_error") == Some(&Value::Bool(true)),
                )));
            }
            Some("approval_request") => {
                out.push(Fed::Approval {
                    request_id: str_field(line, "id").unwrap_or_default().to_owned(),
                    tool: str_field(line, "tool").unwrap_or_default().to_owned(),
                    input: line.get("input").cloned().unwrap_or_else(|| json!({})),
                });
            }
            Some("result") => {
                self.result = Some(str_field(line, "text").unwrap_or_default().to_owned());
                if let Some(id) = str_field(line, "thread_id").filter(|s| !s.is_empty()) {
                    self.thread_id = Some(id.to_owned());
                }
            }
            Some("error") => {
                self.error = Some(
                    str_field(line, "message")
                        .filter(|m| !m.is_empty())
                        .unwrap_or("deepagents reported an error")
                        .to_owned(),
                );
            }
            _ => {}
        }
        out
    }

    fn native_session_id(&self) -> Option<String> {
        self.thread_id.clone()
    }

    fn finish(&self, exit_code: i32, stderr_tail: &[String]) -> Result<String, String> {
        if let Some(error) = &self.error {
            return Err(format!("deepagents turn failed: {error}"));
        }
        if exit_code != 0 {
            let tail = super::events::stderr_tail_text(stderr_tail);
            return Err(format!(
                "deepagents exited with code {exit_code}: {}",
                if tail.is_empty() { "no output" } else { &tail }
            ));
        }
        self.result
            .clone()
            .ok_or_else(|| "deepagents exited without a result".to_owned())
    }
}

impl CliAdapter for DeepagentsAdapter {
    fn binary(&self) -> &'static str {
        BINARY
    }

    fn prepare(&self, ctx: &CliContext) -> Vec<(String, Vec<u8>)> {
        match ctx.instructions.as_deref().filter(|i| !i.is_empty()) {
            Some(text) => vec![(INSTRUCTIONS.to_owned(), text.as_bytes().to_vec())],
            None => Vec::new(),
        }
    }

    fn plan(&self, ctx: &CliContext, prompt: &str, _native: Option<&str>) -> CliPlan {
        let private = ctx.private_dir.display().to_string();
        let checkpoints = format!("{private}/{CHECKPOINT_DIR}");
        let head: [&str; 10] = [
            BINARY,
            "run",
            "--model",
            &ctx.model,
            "--permissions",
            ctx.permissions.as_str(),
            "--thread-id",
            &ctx.thread_id,
            "--checkpoint-dir",
            &checkpoints,
        ];
        let mut argv: Vec<String> = head.iter().map(|p| (*p).to_owned()).collect();
        if has_checkpoint(&ctx.private_dir, &ctx.thread_id) {
            argv.push("--resume".to_owned());
        }
        if let Some(max) = ctx.max_turns {
            argv.push("--max-turns".to_owned());
            argv.push(max.to_string());
        }
        if ctx.instructions.as_deref().is_some_and(|i| !i.is_empty()) {
            argv.push("--instructions-file".to_owned());
            argv.push(format!("{private}/{INSTRUCTIONS}"));
        }
        let v1 = format!("{}/v1", ctx.callback_base.trim_end_matches('/'));
        let mut env: Vec<(String, SecretValue)> = [
            ("LITELLM_BASE_URL", v1.as_str()),
            ("LANGCHAIN_TRACING_V2", "false"),
            ("LANGSMITH_TRACING", "false"),
            ("DO_NOT_TRACK", "1"),
            ("PYTHONDONTWRITEBYTECODE", "1"),
            ("PYTHONUNBUFFERED", "1"),
        ]
        .iter()
        .map(|(k, v)| ((*k).to_owned(), SecretValue::new(*v)))
        .collect();
        env.push((TOKEN_ENV.to_owned(), ctx.token.clone()));
        let stdin = format!("{}\n", json!({"type": "prompt", "text": prompt}));
        CliPlan {
            argv,
            env,
            stdin,
            keep_stdin_open: true,
        }
    }

    fn new_state(&self) -> Box<dyn StreamState> {
        Box::<DeepagentsState>::default()
    }
}
