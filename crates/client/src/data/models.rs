use http::Method;
use litellm_protocol::models::{Model, ModelList};

use super::DataClient;
use crate::error::ClientError;
use crate::request::encode_path;
use crate::write::WriteOptions;

impl DataClient<'_> {
    /// `GET /v1/models`: the model groups the key may use, each with its `x_litellm` extension.
    pub async fn models(&self) -> Result<ModelList, ClientError> {
        self.client
            .request_json(
                Method::GET,
                "/v1/models",
                None::<&()>,
                &WriteOptions::default(),
            )
            .await
    }

    /// `GET /v1/models/{id}`, with `?expand=model_info` for the full model information.
    pub async fn model(&self, id: &str, expand_model_info: bool) -> Result<Model, ClientError> {
        let mut path = encode_path(&["v1", "models", id]);
        if expand_model_info {
            path.push_str("?expand=model_info");
        }
        self.client
            .request_json(Method::GET, &path, None::<&()>, &WriteOptions::default())
            .await
    }
}
