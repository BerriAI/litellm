//! The OpenAI-style `error` event a Live client is sent before a failure closes its session, or when the gate denies
//! one of its frames

use litellm_ws_relay::ErrorKind;
use serde::Serialize;

#[derive(Serialize)]
struct ErrorEvent<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    error: ErrorDetail<'a>,
}

#[derive(Serialize)]
struct ErrorDetail<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    message: &'a str,
}

pub(crate) fn error_event(message: &str, kind: ErrorKind) -> String {
    let event = ErrorEvent {
        kind: "error",
        error: ErrorDetail {
            kind: match kind {
                ErrorKind::InvalidRequest => "invalid_request_error",
                ErrorKind::Server => "server_error",
            },
            message,
        },
    };
    serde_json::to_string(&event).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    #[rstest]
    #[case::denied(ErrorKind::InvalidRequest, "invalid_request_error")]
    #[case::failed(ErrorKind::Server, "server_error")]
    fn an_error_event_names_its_type_and_message(#[case] kind: ErrorKind, #[case] name: &str) {
        let event: serde_json::Value =
            serde_json::from_str(&error_event("denied", kind)).expect("json");
        assert_eq!(
            event,
            json!({"type": "error", "error": {"type": name, "message": "denied"}})
        );
    }
}
