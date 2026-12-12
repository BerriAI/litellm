//! The client frames a Live relay reads: the opening `session.start` and the closing `session.close`

use std::borrow::Cow;

use serde_json::{Map, Value};

/// The first frame a client sends, with every field it sent kept for the provider
#[macro_rules_attribute::apply(crate::wire_type)]
pub struct SessionStart {
    #[serde(rename = "type")]
    kind: SessionStartType,
    pub session: StartSession,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
enum SessionStartType {
    #[serde(rename = "session.start")]
    SessionStart,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct StartSession {
    pub model: String,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl SessionStart {
    /// Reads a client's first frame. Line breaks are dropped before decoding, so a frame a client pretty-printed is
    /// still a start, and a model of only whitespace is no model
    pub fn parse(text: &str) -> Option<Self> {
        let unbroken: String = text.chars().filter(|c| !matches!(c, '\r' | '\n')).collect();
        serde_json::from_str::<Self>(&unbroken)
            .ok()
            .filter(|start| !start.session.model.trim().is_empty())
    }
}

/// Whether a client frame asks the provider to end the session
pub fn is_session_close(text: &str) -> bool {
    frame_type(text).as_deref() == Some("session.close")
}

#[derive(serde::Deserialize)]
struct FrameType<'a> {
    #[serde(rename = "type", borrow, default)]
    kind: Option<Cow<'a, str>>,
}

/// The `type` of a JSON object frame, read without decoding the rest of it
pub(super) fn frame_type(text: &str) -> Option<Cow<'_, str>> {
    serde_json::from_str::<FrameType<'_>>(text).ok()?.kind
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    #[rstest]
    #[case::plain(
        r#"{"type":"session.start","session":{"model":"gpt-live-1"}}"#,
        "gpt-live-1"
    )]
    #[case::pretty_printed(
        "{\r\n  \"type\": \"session.start\",\n  \"session\": {\"model\": \"m\"}\n}",
        "m"
    )]
    #[case::padded_model(r#"{"type":"session.start","session":{"model":" m "}}"#, " m ")]
    fn a_start_frame_names_its_model(#[case] text: &str, #[case] model: &str) {
        assert_eq!(
            SessionStart::parse(text).map(|start| start.session.model),
            Some(model.to_owned())
        );
    }

    #[rstest]
    #[case::other_type(r#"{"type":"session.update","session":{"model":"m"}}"#)]
    #[case::no_type(r#"{"session":{"model":"m"}}"#)]
    #[case::session_not_an_object(r#"{"type":"session.start","session":"m"}"#)]
    #[case::no_session(r#"{"type":"session.start"}"#)]
    #[case::model_not_a_string(r#"{"type":"session.start","session":{"model":1}}"#)]
    #[case::blank_model(r#"{"type":"session.start","session":{"model":" \t "}}"#)]
    #[case::not_an_object(r#"["session.start"]"#)]
    #[case::not_json("session.start")]
    fn a_frame_that_is_not_a_usable_start_is_refused(#[case] text: &str) {
        assert_eq!(SessionStart::parse(text), None);
    }

    #[rstest]
    fn a_start_frame_keeps_every_field_the_client_sent() {
        let text = r#"{"type":"session.start","event_id":"e1","session":{"model":"m","voice":"marin","tools":[]}}"#;
        let start = SessionStart::parse(text).expect("a start frame");
        assert_eq!(
            serde_json::to_value(&start).expect("serializes"),
            json!({"type": "session.start", "event_id": "e1", "session": {"model": "m", "voice": "marin", "tools": []}})
        );
    }

    #[rstest]
    #[case::close(r#"{"type":"session.close"}"#, true)]
    #[case::close_with_fields(r#"{"event_id":"e","type":"session.close"}"#, true)]
    #[case::other(r#"{"type":"input_audio_buffer.append","audio":"AAAA"}"#, false)]
    #[case::type_not_a_string(r#"{"type":1}"#, false)]
    #[case::not_json("session.close", false)]
    fn only_a_session_close_frame_ends_the_session(#[case] text: &str, #[case] closes: bool) {
        assert_eq!(is_session_close(text), closes);
    }
}
