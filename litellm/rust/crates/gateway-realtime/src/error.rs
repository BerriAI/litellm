use axum::{
    Json,
    http::{StatusCode, header::InvalidHeaderValue},
    response::{IntoResponse, Response},
};
use litellm_error::Report;
use serde_json::json;

use crate::Provider;

/// Why a session did not open. Once it is open the provider and the client close it themselves.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("this route only opens a WebSocket")]
    NotAHandshake,
    #[error("{} is not set, so the gateway holds no key for this provider", .0.key_variable())]
    MissingKey(Provider),
    #[error("{0} is not an http(s) or ws(s) URL")]
    InvalidBase(&'static str),
    #[error("the provider's key cannot be sent in a header")]
    UnsendableKey(#[source] InvalidHeaderValue),
    #[error("the provider did not open the session")]
    Upstream(#[from] litellm_http::Error),
}

impl Error {
    /// A provider's refusal keeps the provider's status, since it judges the session the client
    /// asked for.
    pub fn status(&self) -> StatusCode {
        match self {
            Self::NotAHandshake => StatusCode::BAD_REQUEST,
            Self::MissingKey(_) | Self::InvalidBase(_) | Self::UnsendableKey(_) => {
                StatusCode::INTERNAL_SERVER_ERROR
            }
            Self::Upstream(error) => match error.upstream_response() {
                Some((status, _)) => {
                    StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY)
                }
                None if error.is_timeout() => StatusCode::GATEWAY_TIMEOUT,
                None => StatusCode::BAD_GATEWAY,
            },
        }
    }

    fn message(&self) -> String {
        match self {
            Self::Upstream(error) => match error.upstream_response() {
                Some((_, body)) => body.to_owned(),
                None => Report::new(self).to_string(),
            },
            Self::NotAHandshake
            | Self::MissingKey(_)
            | Self::InvalidBase(_)
            | Self::UnsendableKey(_) => Report::new(self).to_string(),
        }
    }
}

impl IntoResponse for Error {
    fn into_response(self) -> Response {
        let status = self.status();
        if status.is_server_error() {
            tracing::warn!(error = %Report::new(&self), "realtime session did not open");
        }
        let body = json!({"error": {
            "message": self.message(),
            "type": status.canonical_reason(),
            "param": null,
            "code": status.as_str(),
        }});
        (status, Json(body)).into_response()
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::not_a_handshake(Error::NotAHandshake, StatusCode::BAD_REQUEST)]
    #[case::missing_key(
        Error::MissingKey(Provider::Mistral),
        StatusCode::INTERNAL_SERVER_ERROR
    )]
    #[case::provider_refusal(
        Error::Upstream(litellm_http::Error::upstream(403, "no access".to_owned())),
        StatusCode::FORBIDDEN
    )]
    #[case::provider_closed(
        Error::Upstream(litellm_http::Error::websocket_closed()),
        StatusCode::BAD_GATEWAY
    )]
    fn each_failure_has_its_status(#[case] error: Error, #[case] status: StatusCode) {
        assert_eq!(error.status(), status);
    }

    #[test]
    fn a_provider_refusal_is_told_in_the_providers_words() {
        let error = Error::Upstream(litellm_http::Error::upstream(400, "bad model".to_owned()));
        assert_eq!(error.message(), "bad model");
    }

    #[test]
    fn a_missing_key_names_the_variable_to_set() {
        assert!(
            Error::MissingKey(Provider::AssemblyAiEu)
                .message()
                .contains("ASSEMBLYAI_API_KEY")
        );
    }
}
