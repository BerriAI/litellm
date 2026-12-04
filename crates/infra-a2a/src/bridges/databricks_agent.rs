//! Databricks ResponsesAgent endpoints (reference `litellm/llms/databricks/agent/`):
//! `POST {workspace}/serving-endpoints/{endpoint}/invocations`, the unified
//! `POST {workspace}/serving-endpoints/responses` with the endpoint as the body `model`, and
//! `POST {app}/responses` of a Databricks App. The credential is a bearer token in a header: a
//! stored token, or the OAuth M2M token of a `databricks_oauth` credential, which the credential
//! resolver mints for the workspace the request goes to and for no other address.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_ports::a2a::{
    A2aError, AgentBridge, BridgeConfigError, BridgeReply, BridgeRequest, BridgeUsage,
};
use litellm_protocol::agent_platforms::{databricks_reply, databricks_target};
use serde_json::{Map, Value, json};
use url::Url;

use super::{
    credential_headers, http_backend, json_bytes, json_object, origin_text, require_url, text_param,
};
use crate::client::{BridgeHttp, HttpA2aClient};

pub const KIND: &str = "databricks_agent";

pub struct DatabricksAgentBridge {
    client: Arc<HttpA2aClient>,
}

impl DatabricksAgentBridge {
    pub fn new(client: Arc<HttpA2aClient>) -> DatabricksAgentBridge {
        DatabricksAgentBridge { client }
    }

    async fn run(&self, request: BridgeRequest<'_>) -> Result<BridgeReply, A2aError> {
        let base = http_backend(request.backend)?;
        let endpoint = text_param(request.params, "endpoint");
        let target = databricks_target(base, endpoint).map_err(|_| A2aError::Refused)?;
        let mut body = json!({
            "input": [{"role": "user", "content": request.text}],
        });
        if let (Some(model), Some(fields)) = (&target.body_model, body.as_object_mut()) {
            fields.insert("model".to_owned(), json!(model));
        }
        let headers = credential_headers(request.backend)?;
        let answer = self
            .client
            .exchange(
                request.backend,
                BridgeHttp {
                    method: http::Method::POST,
                    url: &target.url,
                    headers: &headers,
                    content_type: Some("application/json"),
                    accept: "application/json",
                    body: Some(json_bytes(&body)?),
                    sign: None,
                    agent_headers: true,
                },
            )
            .await?;
        reply_of(&json_object(&answer)?)
    }
}

/// The bridge reply of a ResponsesAgent answer; an answer without an `output` list is malformed.
fn reply_of(answer: &Map<String, Value>) -> Result<BridgeReply, A2aError> {
    let reply = databricks_reply(answer).ok_or(A2aError::Malformed)?;
    Ok(BridgeReply {
        text: reply.text,
        usage: reply.tokens.map(|tokens| BridgeUsage {
            input_tokens: tokens.input,
            output_tokens: tokens.output,
        }),
    })
}

impl AgentBridge for DatabricksAgentBridge {
    fn kind(&self) -> &'static str {
        KIND
    }

    fn validate(
        &self,
        params: &Map<String, Value>,
        url: Option<&Url>,
    ) -> Result<(), BridgeConfigError> {
        databricks_target(require_url(url)?, text_param(params, "endpoint"))
            .map(|_| ())
            .map_err(BridgeConfigError)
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
