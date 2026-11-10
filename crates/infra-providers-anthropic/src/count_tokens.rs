//! `POST /v1/messages/count_tokens`: free, rate limited apart from message creation, and an
//! estimate (design §7.3.8 matrix, [A2]); the cost bound widens it by the safety margin.

use litellm_ports::provider::{Call, UpstreamError, upstream_model_of};
use litellm_protocol::messages as wire;

use crate::{AnthropicAdapter, Attempt, JSON, MAX_RESPONSE_BYTES, malformed};

pub(crate) const COUNT_TOKENS_PATH: &str = "/v1/messages/count_tokens";

impl AnthropicAdapter {
    pub(crate) async fn count_tokens_call(
        &self,
        call: Call<'_, wire::CountTokensRequest>,
    ) -> Result<wire::CountTokensResponse, UpstreamError> {
        litellm_infra_providers_core::media::gate_content("anthropic", &call.request.messages)?;
        let attempt = Attempt::of(&call);
        let model =
            upstream_model_of(call.deployment.row, call.deployment.captured_model).into_owned();
        let body = wire::CountTokensRequest {
            model,
            ..call.request
        };
        let out = self.post(&attempt, COUNT_TOKENS_PATH, &body, JSON)?;
        let bytes = self.exchange(out, &attempt, MAX_RESPONSE_BYTES).await?;
        serde_json::from_slice(&bytes).map_err(|_| malformed())
    }
}
