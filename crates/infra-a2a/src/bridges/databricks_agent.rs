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
use serde_json::{Map, Value, json};
use url::Url;

use super::{
    credential_headers, http_backend, json_bytes, json_object, origin_text, require_url, text_param,
};
use crate::client::{BridgeHttp, HttpA2aClient};

pub const KIND: &str = "databricks_agent";
const APP_HOST_SUFFIX: &str = ".databricksapps.com";
const MESSAGE_SEPARATOR: &str = "\n\n";

pub struct DatabricksAgentBridge {
    client: Arc<HttpA2aClient>,
}

/// Where a call goes and whether the endpoint is named in the body.
struct Target {
    url: Url,
    body_model: Option<String>,
}

fn path_of(url: &Url) -> &str {
    url.path().trim_end_matches('/')
}

fn is_unified(url: &Url) -> bool {
    path_of(url).ends_with("/serving-endpoints/responses")
}

fn replace_path(base: &Url, path: &str) -> Url {
    let mut url = base.clone();
    url.set_query(None);
    url.set_fragment(None);
    url.set_path(path);
    url
}

/// The target the registered address and the `endpoint` parameter name.
fn target_of(base: &Url, endpoint: Option<&str>) -> Result<Target, BridgeConfigError> {
    let need_endpoint = || {
        endpoint.ok_or(BridgeConfigError(
            "the agent names no endpoint and its address is not an endpoint address",
        ))
    };
    let path = path_of(base);
    if is_unified(base) {
        return Ok(Target {
            url: replace_path(base, path),
            body_model: Some(need_endpoint()?.to_owned()),
        });
    }
    if path.ends_with("/invocations") || path.ends_with("/responses") {
        return Ok(Target {
            url: replace_path(base, path),
            body_model: None,
        });
    }
    if base
        .host_str()
        .is_some_and(|host| host.ends_with(APP_HOST_SUFFIX))
    {
        let full = if path.is_empty() {
            "/responses".to_owned()
        } else {
            path.to_owned()
        };
        return Ok(Target {
            url: replace_path(base, &full),
            body_model: None,
        });
    }
    if path.contains("/serving-endpoints/") {
        return Ok(Target {
            url: replace_path(base, &format!("{path}/invocations")),
            body_model: None,
        });
    }
    let workspace = path.strip_suffix("/serving-endpoints").unwrap_or(path);
    let mut url = replace_path(base, workspace);
    if let Ok(mut segments) = url.path_segments_mut() {
        segments
            .pop_if_empty()
            .extend(["serving-endpoints", need_endpoint()?, "invocations"]);
    }
    Ok(Target {
        url,
        body_model: None,
    })
}

impl DatabricksAgentBridge {
    pub fn new(client: Arc<HttpA2aClient>) -> DatabricksAgentBridge {
        DatabricksAgentBridge { client }
    }

    async fn run(&self, request: BridgeRequest<'_>) -> Result<BridgeReply, A2aError> {
        let base = http_backend(request.backend)?;
        let endpoint = text_param(request.params, "endpoint");
        let target = target_of(base, endpoint).map_err(|_| A2aError::Refused)?;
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

/// The text of the `message` items of the answer's `output` (their `output_text` parts, items
/// separated by a blank line) and the usage it reports. An answer without an `output` list is not
/// a ResponsesAgent answer.
fn reply_of(answer: &Map<String, Value>) -> Result<BridgeReply, A2aError> {
    let items = answer
        .get("output")
        .and_then(Value::as_array)
        .ok_or(A2aError::Malformed)?;
    let text = items
        .iter()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("message"))
        .map(|item| {
            item.get("content")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter(|part| part.get("type").and_then(Value::as_str) == Some("output_text"))
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect::<String>()
        })
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join(MESSAGE_SEPARATOR);
    let usage = answer
        .get("usage")
        .filter(|usage| usage.is_object())
        .and_then(|usage| {
            Some(BridgeUsage {
                input_tokens: usage.get("input_tokens")?.as_u64()?,
                output_tokens: usage.get("output_tokens")?.as_u64()?,
            })
        });
    Ok(BridgeReply { text, usage })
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
        target_of(require_url(url)?, text_param(params, "endpoint")).map(|_| ())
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
