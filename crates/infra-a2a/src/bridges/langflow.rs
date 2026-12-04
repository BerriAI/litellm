//! LangFlow: `POST {base}/api/v1/run/{flow_id}` with the flow the operator registered
//! (reference `litellm/llms/langflow/chat/transformation.py`). A client cannot name another flow
//! or set tweaks: the flow comes from the registration and the body carries the text only.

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

pub const KIND: &str = "langflow";

pub struct LangflowBridge {
    client: Arc<HttpA2aClient>,
}

impl LangflowBridge {
    pub fn new(client: Arc<HttpA2aClient>) -> LangflowBridge {
        LangflowBridge { client }
    }

    async fn run(&self, request: BridgeRequest<'_>) -> Result<BridgeReply, A2aError> {
        let base = http_backend(request.backend)?;
        let flow = text_param(request.params, "flow_id").ok_or(A2aError::Refused)?;
        let url = with_segments(base, &["api", "v1", "run", flow]);
        let mut body = json!({
            "input_value": request.text,
            "input_type": "chat",
            "output_type": "chat",
        });
        if let (Some(session), Some(fields)) = (request.session, body.as_object_mut()) {
            fields.insert("session_id".to_owned(), json!(session));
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

/// `outputs[0].outputs[0].results.message.text`, else the first `message.text` among
/// `outputs[0].outputs[0].outputs`. A flow that does not end in a chat output has none, and the
/// gateway does not hand the client a raw JSON blob as the answer.
fn answer_text(answer: &Map<String, Value>) -> Option<String> {
    let first_inner = answer
        .get("outputs")?
        .as_array()?
        .first()?
        .get("outputs")?
        .as_array()?
        .first()?;
    let message_text = |holder: &Value| -> Option<String> {
        holder
            .get("message")?
            .get("text")?
            .as_str()
            .filter(|text| !text.is_empty())
            .map(str::to_owned)
    };
    if let Some(text) = first_inner.get("results").and_then(message_text) {
        return Some(text);
    }
    first_inner
        .get("outputs")?
        .as_object()?
        .values()
        .find_map(message_text)
}

impl AgentBridge for LangflowBridge {
    fn kind(&self) -> &'static str {
        KIND
    }

    fn validate(
        &self,
        params: &Map<String, Value>,
        url: Option<&Url>,
    ) -> Result<(), BridgeConfigError> {
        require_url(url)?;
        require_param(params, "flow_id", "the agent names no flow_id")?;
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
