//! LangGraph Platform: `POST {base}/runs/wait` with the assistant the operator registered
//! (reference `litellm/llms/langgraph/chat/transformation.py`).

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_ports::a2a::{A2aError, AgentBridge, BridgeConfigError, BridgeReply, BridgeRequest};
use serde_json::{Map, Value, json};
use url::Url;

use super::{
    credential_headers, http_backend, json_bytes, json_object, origin_text, require_param,
    require_url, text_param, with_segments,
};
use crate::client::{BridgeHttp, HttpA2aClient};

pub const KIND: &str = "langgraph";

pub struct LanggraphBridge {
    client: Arc<HttpA2aClient>,
}

impl LanggraphBridge {
    pub fn new(client: Arc<HttpA2aClient>) -> LanggraphBridge {
        LanggraphBridge { client }
    }

    async fn run(&self, request: BridgeRequest<'_>) -> Result<BridgeReply, A2aError> {
        let base = http_backend(request.backend)?;
        let url = with_segments(base, &["runs", "wait"]);
        let assistant = text_param(request.params, "assistant_id").ok_or(A2aError::Refused)?;
        let mut body = json!({
            "assistant_id": assistant,
            "input": {"messages": [{"role": "human", "content": request.text}]},
        });
        for key in ["config", "metadata", "thread_id"] {
            if let (Some(value), Some(fields)) = (
                request.params.get(key).filter(|value| !value.is_null()),
                body.as_object_mut(),
            ) {
                fields.insert(key.to_owned(), value.clone());
            }
        }
        let headers = credential_headers(request.backend)?;
        let answer = self
            .client
            .exchange(
                request.backend,
                BridgeHttp {
                    method: http::Method::POST,
                    url: &url,
                    headers: &headers,
                    content_type: Some("application/json"),
                    accept: "application/json",
                    body: Some(json_bytes(&body)?),
                    sign: None,
                    agent_headers: true,
                },
            )
            .await?;
        let text = answer_text(&json_object(&answer)?).ok_or(A2aError::Malformed)?;
        Ok(BridgeReply { text, usage: None })
    }
}

/// The content of the last assistant message of the run's `messages`, else of the last `ai`
/// message of `values.messages`. An answer with neither is not one the gateway can read.
fn answer_text(answer: &Map<String, Value>) -> Option<String> {
    let last_ai = |messages: &Value, by_role: bool| -> Option<Option<String>> {
        messages.as_array()?.iter().rev().find_map(|message| {
            let kind = message.get("type").and_then(Value::as_str);
            let role = message.get("role").and_then(Value::as_str);
            let is_ai = kind == Some("ai") || (by_role && role == Some("assistant"));
            is_ai.then(|| {
                message
                    .get("content")
                    .map_or_else(|| Some(String::new()), content_text)
            })
        })
    };
    if let Some(found) = answer.get("messages").and_then(|m| last_ai(m, true)) {
        return found;
    }
    answer
        .get("values")
        .and_then(|values| values.get("messages"))
        .and_then(|m| last_ai(m, false))
        .flatten()
}

/// A message's content: a string, or the text blocks of a list of content blocks.
fn content_text(content: &Value) -> Option<String> {
    match content {
        Value::String(text) => Some(text.clone()),
        Value::Array(blocks) => Some(
            blocks
                .iter()
                .filter_map(|block| match block {
                    Value::String(text) => Some(text.as_str()),
                    Value::Object(map)
                        if map
                            .get("type")
                            .and_then(Value::as_str)
                            .is_none_or(|t| t == "text") =>
                    {
                        map.get("text").and_then(Value::as_str)
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join(""),
        ),
        _ => None,
    }
}

impl AgentBridge for LanggraphBridge {
    fn kind(&self) -> &'static str {
        KIND
    }

    fn validate(
        &self,
        params: &Map<String, Value>,
        url: Option<&Url>,
    ) -> Result<(), BridgeConfigError> {
        require_url(url)?;
        require_param(params, "assistant_id", "the agent names no assistant_id")?;
        Ok(())
    }

    fn credential_origin(&self, _params: &Map<String, Value>, url: Option<&Url>) -> Option<String> {
        url.map(origin_text)
    }

    fn call<'a>(
        &'a self,
        request: BridgeRequest<'a>,
    ) -> BoxFuture<'a, Result<BridgeReply, A2aError>> {
        Box::pin(self.run(request))
    }
}
