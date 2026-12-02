use http::Method;
use serde::Deserialize;

use super::DataClient;
use crate::error::ClientError;
use crate::request::encode_path;
use crate::write::WriteOptions;

/// The tally of one session, as `GET /v1/sessions/{id}/summary` answers it.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct SessionSummary {
    pub session_id: String,
    pub requests: u64,
    pub cost_display: String,
    pub last_served_model: String,
}

impl DataClient<'_> {
    pub async fn session_summary(&self, session_id: &str) -> Result<SessionSummary, ClientError> {
        let path = encode_path(&["v1", "sessions", session_id, "summary"]);
        self.client
            .request_json(Method::GET, &path, None::<&()>, &WriteOptions::default())
            .await
    }
}
