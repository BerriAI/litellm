use http::Method;
use litellm_protocol::messages::{CountTokensRequest, CountTokensResponse};
use litellm_protocol::utils::{
    SupportedParams, TokenCounterRequest, TokenCounterResponse, TransformRequest,
};
use serde_json::Value;

use super::DataClient;
use crate::builder::Client;
use crate::error::ClientError;
use crate::write::WriteOptions;

/// The gateway's `/v1/utils/*` tool endpoints (design A.4.1).
pub struct UtilsClient<'a> {
    pub(crate) client: &'a Client,
}

impl UtilsClient<'_> {
    async fn post<Req: serde::Serialize, Resp: serde::de::DeserializeOwned>(
        &self,
        path: &str,
        body: &Req,
    ) -> Result<Resp, ClientError> {
        self.client
            .request_json(Method::POST, path, Some(body), &WriteOptions::default())
            .await
    }

    pub async fn token_counter(
        &self,
        request: &TokenCounterRequest,
    ) -> Result<TokenCounterResponse, ClientError> {
        self.post("/v1/utils/token_counter", request).await
    }

    /// `body` is `{"model": ..., ...}`; the answer is the gateway's, unchanged.
    pub async fn tokenize(&self, body: &Value) -> Result<Value, ClientError> {
        self.post("/v1/utils/tokenize", body).await
    }

    pub async fn detokenize(&self, body: &Value) -> Result<Value, ClientError> {
        self.post("/v1/utils/detokenize", body).await
    }

    /// `body` is `{"model": ..., "usage": ...}` or a whole response body.
    pub async fn cost(&self, body: &Value) -> Result<Value, ClientError> {
        self.post("/v1/utils/cost", body).await
    }

    pub async fn supported_params(
        &self,
        model: &str,
        protocol: Option<&str>,
    ) -> Result<SupportedParams, ClientError> {
        let mut query = url::form_urlencoded::Serializer::new(String::new());
        query.append_pair("model", model);
        if let Some(protocol) = protocol {
            query.append_pair("protocol", protocol);
        }
        let path = format!("/v1/utils/supported_params?{}", query.finish());
        self.client
            .request_json(Method::GET, &path, None::<&()>, &WriteOptions::default())
            .await
    }

    pub async fn transform_request(
        &self,
        request: &TransformRequest,
    ) -> Result<Value, ClientError> {
        self.post("/v1/utils/transform_request", request).await
    }
}

impl DataClient<'_> {
    /// `POST /v1/messages/count_tokens`.
    pub async fn count_tokens(
        &self,
        request: &CountTokensRequest,
    ) -> Result<CountTokensResponse, ClientError> {
        self.utils()
            .post("/v1/messages/count_tokens", request)
            .await
    }
}
