//! The `litellm_code_execution` loop (design §8.23.4, §8.23.6): when the model answers with calls
//! to the code execution tool, the code runs in the sandbox runner's `code_exec` session, the
//! outcome goes back to the model as the tool's result, and the model is asked again, until it
//! answers without the tool, the rounds are used up, or a budget refuses the next execution.
//!
//! The code never runs in this process: [`CodeExecLoop`] only builds the runner request. Skill
//! files travel in that request, which the runner mounts read-only, and the network stays off
//! unless the operator turned it on. Every execution is an operation of its own (part `n`, slot 1
//! of the request) billed in sandbox seconds; every model call of the loop is part `n + 1` of the
//! same request, booked by the rerun path.

use std::any::Any;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures_util::future::BoxFuture;
use litellm_domain::ids::OrgId;
use litellm_domain::sandbox::harness_wire::{CodeExecBody, CodeExecFile, CodeExecReply};
use litellm_ports::billing::BillingRepo;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::platform::SessionBillingState;
use litellm_ports::plugin::{CallContextView, PluginOutcome};
use litellm_ports::sandbox::{
    CodeExecRunner, RunnerError, SandboxCache, SandboxCacheError, SandboxCachePolicy,
};
use serde_json::{Value, json};
use ulid::Ulid;

use super::billing::{ExecutionCharge, ExecutionScope, SandboxBilling, SandboxBillingError};
use crate::plugins::rerun::{RerunFailure, RerunModel, Shape, proven_shape};

/// The name of the function tool the model emits code through.
pub const TOOL_NAME: &str = "litellm_code_execution";
pub const DEFAULT_MAX_ROUNDS: u32 = 10;
pub const DEFAULT_ROUND_TIMEOUT: Duration = Duration::from_secs(120);
/// How long a session's sandbox is remembered and how many one identity keeps.
pub const SANDBOX_CACHE: SandboxCachePolicy = SandboxCachePolicy {
    ttl: Duration::from_secs(15 * 60),
    cap: 10,
};
const DEFAULT_MAX_FILES: usize = 64;
const DEFAULT_MAX_FILE_BYTES: usize = 10 * 1024 * 1024;
const DESCRIPTION: &str = "Execute Python code in an isolated sandbox. The files of the skills in use are available read-only. Files the code writes are returned to the user.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CodeExecConfigError {
    #[error("the loop needs at least one round")]
    Rounds,
    #[error("the round timeout must be between one second and about 136 years")]
    Timeout,
    #[error("the backend name must not be empty")]
    Backend,
}

/// How the loop runs code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeExecConfig {
    max_rounds: u32,
    round_timeout: Duration,
    timeout_secs: u32,
    backend: String,
    allow_network: bool,
    max_files: usize,
    max_file_bytes: usize,
}

impl CodeExecConfig {
    /// `backend` names one of the runner's code execution backends.
    pub fn new(
        backend: String,
        max_rounds: u32,
        round_timeout: Duration,
        allow_network: bool,
    ) -> Result<CodeExecConfig, CodeExecConfigError> {
        if max_rounds == 0 {
            return Err(CodeExecConfigError::Rounds);
        }
        let timeout_secs = u32::try_from(round_timeout.as_secs())
            .ok()
            .filter(|secs| *secs > 0)
            .ok_or(CodeExecConfigError::Timeout)?;
        if backend.trim().is_empty() {
            return Err(CodeExecConfigError::Backend);
        }
        Ok(CodeExecConfig {
            max_rounds,
            round_timeout,
            timeout_secs,
            backend,
            allow_network,
            max_files: DEFAULT_MAX_FILES,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
        })
    }

    /// Caps what a round may send back: more files, or a larger one, are refused by name.
    pub fn with_output_caps(mut self, max_files: usize, max_file_bytes: usize) -> CodeExecConfig {
        self.max_files = max_files;
        self.max_file_bytes = max_file_bytes;
        self
    }

    pub fn max_rounds(&self) -> u32 {
        self.max_rounds
    }

    pub fn round_timeout(&self) -> Duration {
        self.round_timeout
    }
}

/// Why an execution could not be reserved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum MeterFailure {
    #[error("the hard budget cannot hold another execution")]
    BudgetDenied,
    #[error("the sandbox profile has no price")]
    Unpriced,
    #[error("billing is unavailable")]
    Unavailable,
}

/// What [`ExecutionMeter::reserve`] holds for one execution until it is settled.
pub struct Reservation {
    pub seconds: u32,
    inner: Box<dyn Any + Send + Sync>,
}

impl Reservation {
    pub fn new<T: Any + Send + Sync>(seconds: u32, inner: T) -> Reservation {
        Reservation {
            seconds,
            inner: Box::new(inner),
        }
    }

    pub fn payload<T: Any>(&self) -> Option<&T> {
        self.inner.downcast_ref()
    }
}

/// Bills the executions of a loop: the upper bound is reserved before the code runs, which is how
/// a hard budget refuses the next execution, and settled on the seconds the runner reports.
pub trait ExecutionMeter: Send + Sync {
    /// Reserves one execution of at most `max_seconds` as part `part` of the call's request.
    fn reserve<'a>(
        &'a self,
        ctx: &'a CallContextView,
        part: u32,
        max_seconds: u32,
    ) -> BoxFuture<'a, Result<Reservation, MeterFailure>>;

    fn settle<'a>(
        &'a self,
        reservation: Reservation,
        charge: ExecutionCharge,
    ) -> BoxFuture<'a, Result<(), MeterFailure>>;
}

/// The request, budgets and sandbox profile the executions of one call are billed to.
pub trait ExecutionScopes: Send + Sync {
    fn scope<'a>(
        &'a self,
        ctx: &'a CallContextView,
    ) -> BoxFuture<'a, Result<ExecutionScope, MeterFailure>>;
}

/// [`ExecutionMeter`] over the sandbox billing and the ledger.
pub struct SandboxExecutionMeter<B, C, S> {
    billing: Arc<SandboxBilling<B, C>>,
    scopes: S,
}

impl<B, C, S> SandboxExecutionMeter<B, C, S> {
    pub fn new(billing: Arc<SandboxBilling<B, C>>, scopes: S) -> SandboxExecutionMeter<B, C, S> {
        SandboxExecutionMeter { billing, scopes }
    }
}

fn meter_failure(error: SandboxBillingError) -> MeterFailure {
    match error {
        SandboxBillingError::BudgetExceeded => MeterFailure::BudgetDenied,
        SandboxBillingError::Unpriced(_) => MeterFailure::Unpriced,
        _ => MeterFailure::Unavailable,
    }
}

impl<B, C, S> ExecutionMeter for SandboxExecutionMeter<B, C, S>
where
    B: BillingRepo + 'static,
    C: Clock + 'static,
    S: ExecutionScopes,
{
    fn reserve<'a>(
        &'a self,
        ctx: &'a CallContextView,
        part: u32,
        max_seconds: u32,
    ) -> BoxFuture<'a, Result<Reservation, MeterFailure>> {
        Box::pin(async move {
            let target = self.scopes.scope(ctx).await?;
            let state = self
                .billing
                .reserve_execution(&target, part, max_seconds)
                .await
                .map_err(meter_failure)?;
            Ok(Reservation::new(max_seconds, (state, target)))
        })
    }

    fn settle<'a>(
        &'a self,
        reservation: Reservation,
        charge: ExecutionCharge,
    ) -> BoxFuture<'a, Result<(), MeterFailure>> {
        Box::pin(async move {
            let (state, target) = reservation
                .payload::<(SessionBillingState, ExecutionScope)>()
                .ok_or(MeterFailure::Unavailable)?;
            self.billing
                .settle_execution(target, reservation.seconds, state, charge)
                .await
                .map_err(meter_failure)
        })
    }
}

/// The wire format of the calls the loop answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wire {
    Messages,
    Chat,
    Responses,
}

impl Wire {
    /// The wire of the endpoint a request arrived on.
    pub fn of_request(request: &Value) -> Wire {
        if request.get("input").is_some() && request.get("messages").is_none() {
            Wire::Responses
        } else if proven_shape(request) == Some(Shape::Chat) {
            Wire::Chat
        } else {
            Wire::Messages
        }
    }

    fn of_response(body: &Value) -> Wire {
        if body.get("choices").is_some() {
            Wire::Chat
        } else if body.get("output").is_some() {
            Wire::Responses
        } else {
            Wire::Messages
        }
    }

    /// The tool definition in this wire's format.
    pub fn tool(self) -> Value {
        let schema = json!({
            "type": "object",
            "properties": { "code": { "type": "string", "description": "The Python code to run" } },
            "required": ["code"],
        });
        match self {
            Wire::Messages => json!({
                "name": TOOL_NAME, "description": DESCRIPTION, "input_schema": schema,
            }),
            Wire::Chat => json!({
                "type": "function",
                "function": { "name": TOOL_NAME, "description": DESCRIPTION, "parameters": schema },
            }),
            Wire::Responses => json!({
                "type": "function", "name": TOOL_NAME, "description": DESCRIPTION,
                "parameters": schema,
            }),
        }
    }
}

struct ToolUse {
    id: String,
    name: String,
    input: Value,
}

fn tool_uses(wire: Wire, body: &Value) -> Option<Vec<ToolUse>> {
    let uses: Vec<ToolUse> = match wire {
        Wire::Messages => body
            .get("content")?
            .as_array()?
            .iter()
            .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_use"))
            .map(|b| ToolUse {
                id: text_of(b, "id"),
                name: text_of(b, "name"),
                input: b.get("input").cloned().unwrap_or(Value::Null),
            })
            .collect(),
        Wire::Chat => body
            .pointer("/choices/0/message/tool_calls")?
            .as_array()?
            .iter()
            .map(|call| ToolUse {
                id: text_of(call, "id"),
                name: call
                    .pointer("/function/name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                input: call
                    .pointer("/function/arguments")
                    .and_then(Value::as_str)
                    .and_then(|args| serde_json::from_str(args).ok())
                    .unwrap_or(Value::Null),
            })
            .collect(),
        Wire::Responses => body
            .get("output")?
            .as_array()?
            .iter()
            .filter(|item| item.get("type").and_then(Value::as_str) == Some("function_call"))
            .map(|item| ToolUse {
                id: match item.get("call_id").and_then(Value::as_str) {
                    Some(id) => id.to_owned(),
                    None => text_of(item, "id"),
                },
                name: text_of(item, "name"),
                input: item
                    .get("arguments")
                    .and_then(Value::as_str)
                    .and_then(|args| serde_json::from_str(args).ok())
                    .unwrap_or(Value::Null),
            })
            .collect(),
    };
    (!uses.is_empty()).then_some(uses)
}

fn text_of(value: &Value, field: &str) -> String {
    value
        .get(field)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned()
}

/// A file the code wrote, as the response carries it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedFile {
    pub name: String,
    pub mime_type: String,
    pub content_base64: String,
}

struct Record {
    code: String,
    logs: String,
}

struct Executed {
    id: String,
    text: String,
    is_error: bool,
    attached: Vec<GeneratedFile>,
    refused: Vec<String>,
    record: Record,
}

/// Why the loop ended without an answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopFailure {
    MaxRounds,
    BudgetDenied,
    Unpriced,
    BillingUnavailable,
    NoOrganization,
    Model(RerunFailure),
}

impl LoopFailure {
    /// The refusal the caller sees.
    pub fn reject(self) -> PluginOutcome {
        let (status, code, message) = match self {
            LoopFailure::MaxRounds => (
                502,
                "code_execution_max_rounds",
                "the model kept calling the code execution tool after the last allowed round",
            ),
            LoopFailure::BudgetDenied => (
                402,
                "budget_exceeded",
                "the budget cannot hold another code execution; executions already run stay billed",
            ),
            LoopFailure::Unpriced => (
                409,
                "sandbox_unpriced",
                "the sandbox profile of code execution has no price",
            ),
            LoopFailure::BillingUnavailable => (
                503,
                "billing_unavailable",
                "code execution cannot be billed right now",
            ),
            LoopFailure::NoOrganization => (
                403,
                "organization_required",
                "code execution needs a caller that belongs to an organization",
            ),
            LoopFailure::Model(RerunFailure::BudgetDenied) => (
                402,
                "budget_exceeded",
                "the budget cannot hold another model call; executions already run stay billed",
            ),
            LoopFailure::Model(RerunFailure::Cancelled) => {
                (499, "cancelled", "the request was cancelled")
            }
            LoopFailure::Model(RerunFailure::Failed) => (
                502,
                "code_execution_model_failed",
                "the model call of the loop failed",
            ),
        };
        PluginOutcome::reject(status, code.to_owned(), message.to_owned(), None)
    }
}

/// What a finished loop hands back.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopOutput {
    pub body: Value,
    pub executions: u32,
    pub files: Vec<GeneratedFile>,
    pub refused: Vec<String>,
}

pub struct CodeExecLoop<R> {
    runner: R,
    meter: Arc<dyn ExecutionMeter>,
    rerun: Arc<dyn RerunModel>,
    ids: Arc<dyn IdGen>,
    config: CodeExecConfig,
}

fn mime_of(name: &str) -> &'static str {
    match name
        .rsplit_once('.')
        .map(|(_, ext)| ext.to_ascii_lowercase())
    {
        Some(ext) => match ext.as_str() {
            "png" => "image/png",
            "jpg" | "jpeg" => "image/jpeg",
            "gif" => "image/gif",
            "svg" => "image/svg+xml",
            "pdf" => "application/pdf",
            "csv" => "text/csv",
            "json" => "application/json",
            "txt" | "md" | "log" | "py" => "text/plain",
            "html" => "text/html",
            _ => "application/octet-stream",
        },
        None => "application/octet-stream",
    }
}

fn outcome_text(reply: &CodeExecReply, attached: &[GeneratedFile], refused: &[String]) -> String {
    let mut text = String::new();
    if !reply.stdout.is_empty() {
        text.push_str(&format!("stdout:\n{}\n", reply.stdout));
    }
    if !reply.stderr.is_empty() {
        text.push_str(&format!("stderr:\n{}\n", reply.stderr));
    }
    if let Some(error) = &reply.error {
        text.push_str(&format!("error: {}: {}\n", error.name, error.value));
    }
    if reply.truncated {
        text.push_str("[the output was truncated]\n");
    }
    if !attached.is_empty() {
        let names: Vec<&str> = attached.iter().map(|f| f.name.as_str()).collect();
        text.push_str(&format!(
            "files returned to the user: {}\n",
            names.join(", ")
        ));
    }
    if !refused.is_empty() {
        text.push_str(&format!(
            "files refused for their size or number and not returned: {}\n",
            refused.join(", ")
        ));
    }
    if text.is_empty() {
        text.push_str("(no output)");
    }
    text
}

impl<R: CodeExecRunner> CodeExecLoop<R> {
    pub fn new(
        runner: R,
        meter: Arc<dyn ExecutionMeter>,
        rerun: Arc<dyn RerunModel>,
        ids: Arc<dyn IdGen>,
        config: CodeExecConfig,
    ) -> CodeExecLoop<R> {
        CodeExecLoop {
            runner,
            meter,
            rerun,
            ids,
            config,
        }
    }

    /// Answers the code execution calls of `response` until the model stops asking. `files` are
    /// mounted read-only; `sandbox` names the sandbox lineage when the caller keeps one.
    pub async fn run(
        &self,
        ctx: &CallContextView,
        response: Value,
        files: &[CodeExecFile],
        sandbox: Option<Ulid>,
    ) -> Result<LoopOutput, LoopFailure> {
        let wire = Wire::of_response(&response);
        let mut request = ctx.request.clone();
        let mut body = response;
        let mut generated: Vec<GeneratedFile> = Vec::new();
        let mut refused: Vec<String> = Vec::new();
        let mut records: Vec<Record> = Vec::new();
        for round in 0..self.config.max_rounds {
            let Some(uses) = tool_uses(wire, &body) else {
                break;
            };
            if uses.iter().any(|call| call.name != TOOL_NAME) {
                break;
            }
            let org = ctx.principal.org_id.ok_or(LoopFailure::NoOrganization)?;
            let mut results = Vec::with_capacity(uses.len());
            for call in &uses {
                let mut executed = self.execute(ctx, org, round, files, sandbox, call).await?;
                generated.append(&mut executed.attached);
                refused.append(&mut executed.refused);
                records.push(std::mem::replace(
                    &mut executed.record,
                    Record {
                        code: String::new(),
                        logs: String::new(),
                    },
                ));
                results.push(executed);
            }
            push_exchange(wire, &mut request, &body, &results);
            body = self
                .rerun
                .rerun(ctx, request.clone(), round + 1)
                .await
                .map_err(LoopFailure::Model)?;
        }
        if tool_uses(wire, &body).is_some_and(|uses| uses.iter().any(|c| c.name == TOOL_NAME)) {
            return Err(LoopFailure::MaxRounds);
        }
        let executions = u32::try_from(records.len()).unwrap_or(u32::MAX);
        self.attach(wire, &mut body, &generated, &refused, &records, sandbox);
        Ok(LoopOutput {
            body,
            executions,
            files: generated,
            refused,
        })
    }

    async fn execute(
        &self,
        ctx: &CallContextView,
        org: OrgId,
        round: u32,
        files: &[CodeExecFile],
        sandbox: Option<Ulid>,
        call: &ToolUse,
    ) -> Result<Executed, LoopFailure> {
        let Some(code) = call
            .input
            .get("code")
            .and_then(Value::as_str)
            .filter(|code| !code.is_empty())
        else {
            return Ok(Executed {
                id: call.id.clone(),
                text: "error: the arguments must be an object with a non-empty `code` string"
                    .to_owned(),
                is_error: true,
                attached: Vec::new(),
                refused: Vec::new(),
                record: Record {
                    code: String::new(),
                    logs: String::new(),
                },
            });
        };
        let reservation = self
            .meter
            .reserve(ctx, round, self.config.timeout_secs)
            .await
            .map_err(|failure| match failure {
                MeterFailure::BudgetDenied => LoopFailure::BudgetDenied,
                MeterFailure::Unpriced => LoopFailure::Unpriced,
                MeterFailure::Unavailable => LoopFailure::BillingUnavailable,
            })?;
        let request = CodeExecBody {
            execution_id: sandbox.unwrap_or_else(|| self.ids.ulid()).to_string(),
            org,
            backend: self.config.backend.clone(),
            language: "python".to_owned(),
            code: code.to_owned(),
            files: files.to_vec(),
            timeout_secs: self.config.timeout_secs,
            allow_network: self.config.allow_network,
        };
        let reply = self.runner.execute(&request).await;
        let charge = match &reply {
            Ok(done) => ExecutionCharge::Seconds(done.elapsed_ms.div_ceil(1000).max(1)),
            Err(_) => ExecutionCharge::NotRun,
        };
        if let Err(error) = self.meter.settle(reservation, charge).await {
            tracing::error!(event = "code_execution_settlement_failed", %error);
        }
        let record = |logs: String| Record {
            code: code.to_owned(),
            logs,
        };
        match reply {
            Ok(done) => {
                let (attached, mut rejected) = self.screen_files(&done);
                rejected.extend(done.files_refused.iter().cloned());
                let text = outcome_text(&done, &attached, &rejected);
                let is_error = done.error.is_some();
                Ok(Executed {
                    id: call.id.clone(),
                    text,
                    is_error,
                    attached,
                    refused: rejected,
                    record: record(done.stdout),
                })
            }
            Err(error) => {
                tracing::warn!(event = "code_execution_runner_failed", %error);
                let text = match error {
                    RunnerError::QuotaExceeded { .. } => {
                        "error: the sandbox quota is exhausted, try again later"
                    }
                    RunnerError::Unavailable | RunnerError::Rejected(_) => {
                        "error: the sandbox is unavailable"
                    }
                };
                Ok(Executed {
                    id: call.id.clone(),
                    text: text.to_owned(),
                    is_error: true,
                    attached: Vec::new(),
                    refused: Vec::new(),
                    record: record(String::new()),
                })
            }
        }
    }

    /// The files within the caps and the names of those beyond them; a file is never cut.
    fn screen_files(&self, reply: &CodeExecReply) -> (Vec<GeneratedFile>, Vec<String>) {
        let mut kept = Vec::new();
        let mut refused = Vec::new();
        for file in &reply.files {
            let size = STANDARD
                .decode(&file.content_b64)
                .map(|bytes| bytes.len())
                .ok();
            let fits = kept.len() < self.config.max_files
                && size.is_some_and(|size| size <= self.config.max_file_bytes);
            if fits {
                kept.push(GeneratedFile {
                    name: file.path.clone(),
                    mime_type: mime_of(&file.path).to_owned(),
                    content_base64: file.content_b64.clone(),
                });
            } else {
                refused.push(file.path.clone());
            }
        }
        (kept, refused)
    }

    fn attach(
        &self,
        wire: Wire,
        body: &mut Value,
        files: &[GeneratedFile],
        refused: &[String],
        records: &[Record],
        sandbox: Option<Ulid>,
    ) {
        let Some(map) = body.as_object_mut() else {
            return;
        };
        if !files.is_empty() {
            let listed: Vec<Value> = files
                .iter()
                .map(|f| {
                    json!({ "name": f.name, "mime_type": f.mime_type, "content_base64": f.content_base64 })
                })
                .collect();
            map.insert("litellm_generated_files".to_owned(), Value::Array(listed));
        }
        if !refused.is_empty() {
            map.insert("litellm_files_refused".to_owned(), json!(refused));
        }
        if wire == Wire::Responses && !records.is_empty() {
            let calls = records.iter().filter(|r| !r.code.is_empty()).map(|r| {
                json!({
                    "id": format!("ci_{}", self.ids.ulid()),
                    "type": "code_interpreter_call",
                    "status": "completed",
                    "code": r.code,
                    "container_id": sandbox.map(|id| id.to_string()),
                    "outputs": [{ "type": "logs", "logs": r.logs }],
                })
            });
            let mut output: Vec<Value> = calls.collect();
            if let Some(existing) = map.get("output").and_then(Value::as_array) {
                output.extend(existing.iter().cloned());
            }
            map.insert("output".to_owned(), Value::Array(output));
        }
    }
}

fn push_exchange(wire: Wire, request: &mut Value, body: &Value, results: &[Executed]) {
    match wire {
        Wire::Messages => {
            let blocks: Vec<Value> = results
                .iter()
                .map(|r| {
                    json!({
                        "type": "tool_result", "tool_use_id": r.id,
                        "content": r.text, "is_error": r.is_error,
                    })
                })
                .collect();
            if let Some(messages) = request.get_mut("messages").and_then(Value::as_array_mut) {
                messages.push(json!({
                    "role": "assistant",
                    "content": body.get("content").cloned().unwrap_or(Value::Null),
                }));
                messages.push(json!({ "role": "user", "content": blocks }));
            }
        }
        Wire::Chat => {
            if let Some(messages) = request.get_mut("messages").and_then(Value::as_array_mut) {
                if let Some(message) = body.pointer("/choices/0/message") {
                    messages.push(message.clone());
                }
                messages.extend(
                    results.iter().map(
                        |r| json!({ "role": "tool", "tool_call_id": r.id, "content": r.text }),
                    ),
                );
            }
        }
        Wire::Responses => {
            let Some(map) = request.as_object_mut() else {
                return;
            };
            let mut input = match map.remove("input") {
                Some(Value::Array(items)) => items,
                Some(Value::String(text)) => vec![json!({
                    "type": "message", "role": "user",
                    "content": [{ "type": "input_text", "text": text }],
                })],
                _ => Vec::new(),
            };
            if let Some(output) = body.get("output").and_then(Value::as_array) {
                input.extend(output.iter().cloned());
            }
            input.extend(results.iter().map(
                |r| json!({ "type": "function_call_output", "call_id": r.id, "output": r.text }),
            ));
            map.insert("input".to_owned(), Value::Array(input));
        }
    }
}

/// The sandbox of a session of a caller, remembered for [`SANDBOX_CACHE`]. A cache that cannot be
/// read degrades to a new sandbox, never to a failed request.
pub async fn sandbox_for(
    cache: &dyn SandboxCache,
    identity: &str,
    session: &str,
    fresh: Ulid,
) -> Ulid {
    match cache.acquire(identity, session, fresh, SANDBOX_CACHE).await {
        Ok(id) => id,
        Err(SandboxCacheError::Unavailable) => fresh,
    }
}

/// One runner connection shared by the plugins that run code.
pub struct SharedRunner<R>(pub Arc<R>);

impl<R> Clone for SharedRunner<R> {
    fn clone(&self) -> SharedRunner<R> {
        SharedRunner(Arc::clone(&self.0))
    }
}

impl<R: CodeExecRunner> CodeExecRunner for SharedRunner<R> {
    fn execute(
        &self,
        request: &CodeExecBody,
    ) -> impl Future<Output = Result<CodeExecReply, RunnerError>> + Send {
        self.0.execute(request)
    }
}
