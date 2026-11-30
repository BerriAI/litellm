//! The tool loop harness (design §8.23.6): the loop runs inside the runner, calls the model
//! through the gateway's `/harness/v1/chat/completions` with the session key, executes the tools
//! the model asks for and stops after 100 model calls in one turn. It has no resume, its history
//! lives for the session only. Tools come from an injected executor; the runner's default refuses
//! every call.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use hyper::Method;
use litellm_domain::sandbox::harness::Permission;
use litellm_domain::sandbox::harness_wire::HarnessEventWire;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio::sync::{Mutex, mpsc, oneshot};
use url::Url;

use super::events::{Produced, reasoning_event, text_event};
use crate::backend::hosted_http::HostedHttp;

pub const MAX_MODEL_CALLS: usize = 100;
const RESPONSE_CAP: usize = 16 * 1024 * 1024;

#[async_trait]
pub trait ChatModel: Send + Sync {
    async fn complete(&self, request: Value) -> Result<Value, String>;
}

#[async_trait]
pub trait LoopTools: Send + Sync {
    fn specs(&self) -> Vec<Value>;

    async fn call(&self, name: &str, arguments: &Value) -> Result<String, String>;
}

pub struct DenyAllTools;

#[async_trait]
impl LoopTools for DenyAllTools {
    fn specs(&self) -> Vec<Value> {
        Vec::new()
    }

    async fn call(&self, name: &str, _arguments: &Value) -> Result<String, String> {
        Err(format!("unknown tool `{name}`"))
    }
}

pub struct HttpChatModel {
    http: HostedHttp,
    url: Url,
    token: SecretValue,
}

impl HttpChatModel {
    pub fn new(
        callback_base: &Url,
        token: SecretValue,
        timeout: Duration,
        allow_plain_http: bool,
    ) -> Result<HttpChatModel, String> {
        let url = Url::parse(&format!(
            "{}/v1/chat/completions",
            callback_base.as_str().trim_end_matches('/')
        ))
        .map_err(|_| "callback url".to_owned())?;
        Ok(HttpChatModel {
            http: HostedHttp::new(timeout, allow_plain_http),
            url,
            token,
        })
    }
}

#[async_trait]
impl ChatModel for HttpChatModel {
    async fn complete(&self, request: Value) -> Result<Value, String> {
        let bearer = format!("Bearer {}", self.token.expose());
        let reply = self
            .http
            .request(
                Method::POST,
                &self.url,
                &[
                    ("Authorization", bearer.as_str()),
                    ("Content-Type", "application/json"),
                ],
                Some(request.to_string().into_bytes()),
                RESPONSE_CAP,
            )
            .await
            .map_err(|e| format!("the model call failed: {e}"))?;
        if !(200..300).contains(&reply.status) {
            return Err(format!(
                "the model call was refused with status {}",
                reply.status
            ));
        }
        if reply.truncated {
            return Err("the model reply is too large".to_owned());
        }
        serde_json::from_slice(&reply.body).map_err(|_| "the model reply is not JSON".to_owned())
    }
}

pub struct ToolLoopHarness {
    model: Arc<dyn ChatModel>,
    tools: Arc<dyn LoopTools>,
    model_name: String,
    ask: bool,
    history: Mutex<Vec<Value>>,
}

struct Call {
    id: String,
    name: String,
    arguments: String,
}

fn calls_of(message: &Value) -> Vec<Call> {
    message
        .get("tool_calls")
        .and_then(Value::as_array)
        .map(|calls| {
            calls
                .iter()
                .map(|call| {
                    let function = call.get("function");
                    let field = |v: Option<&Value>, key: &str| {
                        v.and_then(|f| f.get(key))
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned()
                    };
                    Call {
                        id: field(Some(call), "id"),
                        name: field(function, "name"),
                        arguments: field(function, "arguments"),
                    }
                })
                .collect()
        })
        .unwrap_or_default()
}

fn parse_arguments(raw: &str) -> Result<Value, String> {
    match serde_json::from_str::<Value>(raw.trim()) {
        Ok(value @ Value::Object(_)) => Ok(value),
        Ok(_) => Err("ValueError: tool arguments must be a JSON object".to_owned()),
        Err(e) => Err(format!("JSONDecodeError: {e}")),
    }
}

impl ToolLoopHarness {
    pub fn new(
        model: Arc<dyn ChatModel>,
        tools: Arc<dyn LoopTools>,
        model_name: String,
        permissions: Permission,
        instructions: Option<String>,
    ) -> ToolLoopHarness {
        let history = instructions
            .filter(|i| !i.is_empty())
            .map(|i| vec![json!({"role": "system", "content": i})])
            .unwrap_or_default();
        ToolLoopHarness {
            model,
            tools,
            model_name,
            ask: permissions == Permission::Ask,
            history: Mutex::new(history),
        }
    }

    async fn send(out: &mpsc::Sender<Produced>, event: HarnessEventWire) -> Result<(), String> {
        out.send(Produced::Event(event))
            .await
            .map_err(|_| "the turn was abandoned".to_owned())
    }

    async fn approved(
        out: &mpsc::Sender<Produced>,
        tool: &str,
        input: &Value,
    ) -> Result<(), String> {
        let (reply, answer) = oneshot::channel();
        out.send(Produced::Approval {
            tool: tool.to_owned(),
            input: input.clone(),
            reply,
        })
        .await
        .map_err(|_| "the turn was abandoned".to_owned())?;
        match answer.await {
            Ok(decision) if decision.allow => Ok(()),
            Ok(decision) => Err(format!("denied: {}", decision.reason)),
            Err(_) => Err("denied: approval was not delivered".to_owned()),
        }
    }

    async fn run_call(&self, out: &mpsc::Sender<Produced>, call: &Call) -> Result<Value, String> {
        let parsed = parse_arguments(&call.arguments);
        let input = parsed.clone().unwrap_or_else(|_| json!({}));
        Self::send(
            out,
            HarnessEventWire::ToolCall {
                id: call.id.clone(),
                name: call.name.clone(),
                native_name: call.name.clone(),
                input: input.clone(),
                builtin: false,
            },
        )
        .await?;
        let outcome = match parsed {
            Err(message) => Err(message),
            Ok(arguments) => {
                let approval = if self.ask {
                    Self::approved(out, &call.name, &arguments).await
                } else {
                    Ok(())
                };
                match approval {
                    Err(message) => Err(message),
                    Ok(()) => self.tools.call(&call.name, &arguments).await,
                }
            }
        };
        let (output, is_error) = match outcome {
            Ok(text) => (text, false),
            Err(text) => (text, true),
        };
        Self::send(
            out,
            HarnessEventWire::ToolResult {
                id: call.id.clone(),
                output: output.clone(),
                is_error,
            },
        )
        .await?;
        Ok(json!({"role": "tool", "tool_call_id": call.id, "content": output}))
    }

    pub async fn run_turn(
        &self,
        prompt: &str,
        out: &mpsc::Sender<Produced>,
    ) -> Result<String, String> {
        let mut history = self.history.lock().await;
        history.push(json!({"role": "user", "content": prompt}));
        let specs = self.tools.specs();
        for _ in 0..MAX_MODEL_CALLS {
            let request = if specs.is_empty() {
                json!({"model": self.model_name, "messages": *history})
            } else {
                json!({"model": self.model_name, "messages": *history, "tools": specs})
            };
            let response = self.model.complete(request).await?;
            let message = response
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|choices| choices.first())
                .and_then(|choice| choice.get("message"))
                .ok_or_else(|| "the model reply has no message".to_owned())?;
            let content = message
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if let Some(reasoning) = message
                .get("reasoning_content")
                .and_then(Value::as_str)
                .filter(|r| !r.is_empty())
            {
                Self::send(out, reasoning_event(reasoning)).await?;
            }
            if !content.is_empty() {
                Self::send(out, text_event(content)).await?;
            }
            let calls = calls_of(message);
            if calls.is_empty() {
                history.push(json!({"role": "assistant", "content": content}));
                return Ok(content.to_owned());
            }
            let wire_calls: Vec<Value> = calls
                .iter()
                .map(|c| {
                    json!({
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": c.arguments},
                    })
                })
                .collect();
            history
                .push(json!({"role": "assistant", "content": content, "tool_calls": wire_calls}));
            for call in &calls {
                let tool_message = self.run_call(out, call).await?;
                history.push(tool_message);
            }
        }
        Err(format!(
            "tool_loop exceeded {MAX_MODEL_CALLS} model calls in one turn"
        ))
    }
}
