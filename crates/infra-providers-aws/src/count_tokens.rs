//! Token counting through `POST /model/{modelId}/count-tokens` with an `invokeModel` input: the
//! Anthropic body the request would be sent as, base64 encoded. CountTokens is free and, per the
//! documentation, returns the number the model is billed for (design §7.3.8).

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{Call, DeploymentView, UpstreamError, upstream_model_of};
use litellm_protocol::{Extra, messages};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use crate::invoke::anthropic_version;
use crate::transport::{ACCEPT_JSON, Attempt};
use crate::{BedrockAdapter, is_claude, malformed, refused, unexpressible};

/// `max_tokens` the Anthropic schema requires; counting reads only the input.
const PLACEHOLDER_MAX_TOKENS: u64 = 1024;
/// Largest count-tokens reply read: it is one number.
const MAX_COUNT_BYTES: usize = 64 * 1024;

#[derive(Serialize)]
struct InvokeInput<'a> {
    anthropic_version: &'a str,
    max_tokens: u64,
    messages: &'a [messages::Message],
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<&'a RawValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a [messages::Tool]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<&'a messages::ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<&'a messages::ThinkingConfig>,
}

#[derive(Serialize)]
struct InvokeModelInput {
    body: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CountInput {
    invoke_model: InvokeModelInput,
}

#[derive(Serialize)]
struct CountBody {
    input: CountInput,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Counted {
    input_tokens: u64,
}

/// A thinking budget must stay below `max_tokens`.
fn placeholder_max_tokens(req: &messages::CountTokensRequest) -> u64 {
    req.thinking
        .as_ref()
        .and_then(|thinking| thinking.budget_tokens)
        .map_or(PLACEHOLDER_MAX_TOKENS, |budget| {
            budget.saturating_add(1).max(PLACEHOLDER_MAX_TOKENS)
        })
}

fn request_body(
    req: &messages::CountTokensRequest,
    d: &DeploymentView<'_>,
) -> Result<Bytes, UpstreamError> {
    let server = || refused(UpstreamErrorClass::Server);
    let invoke = serde_json::to_vec(&InvokeInput {
        anthropic_version: anthropic_version(d),
        max_tokens: placeholder_max_tokens(req),
        messages: &req.messages,
        system: req.system.as_deref(),
        tools: req.tools.as_deref(),
        tool_choice: req.tool_choice.as_ref(),
        thinking: req.thinking.as_ref(),
    })
    .map_err(|_| server())?;
    let body = CountBody {
        input: CountInput {
            invoke_model: InvokeModelInput {
                body: STANDARD.encode(invoke),
            },
        },
    };
    serde_json::to_vec(&body)
        .map(Bytes::from)
        .map_err(|_| server())
}

impl BedrockAdapter {
    pub(crate) async fn count_call(
        &self,
        call: Call<'_, messages::CountTokensRequest>,
    ) -> Result<messages::CountTokensResponse, UpstreamError> {
        litellm_infra_providers_core::media::gate_content("bedrock", &call.request.messages)?;
        if !is_claude(call.deployment) {
            return Err(unexpressible("count_tokens_family"));
        }
        let attempt = Attempt::of(&call);
        let model = upstream_model_of(call.deployment.row, call.deployment.captured_model);
        let body = request_body(&call.request, call.deployment)?;
        let out = self
            .outbound(&attempt, &model, "count-tokens", body, ACCEPT_JSON)
            .await?;
        let bytes = self.exchange(out, &attempt, MAX_COUNT_BYTES).await?;
        let counted: Counted = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
        Ok(messages::CountTokensResponse {
            input_tokens: counted.input_tokens,
            extra: Extra::new(),
        })
    }
}
