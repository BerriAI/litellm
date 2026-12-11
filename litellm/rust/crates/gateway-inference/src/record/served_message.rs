//! The answer that served a `/v1/messages` call, kept for the `response` of its logging payload:
//! a complete answer's body as the provider sent it, or what a stream's events add up to as they
//! pass. `litellm_standard_logging::messages_response` turns either into the chat
//! `ModelResponse` Python logs for the call.

use litellm_inference_messages::stream_usage;
use litellm_llms_types::formats::messages::MessagesUsage;
use litellm_standard_logging::messages_response::{
    Error, LoggedResponse, ResponseContext, StreamedMessage, complete_response,
};
use serde_json::{Map, Value};

/// A stream's events so far, with the usage they fold to, the one the stream is priced on.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ServedStream {
    message: StreamedMessage,
    usage: MessagesUsage,
}

impl ServedStream {
    fn see(&mut self, data: &str) {
        let usage = &mut self.usage;
        self.message.see(data, |reported| {
            let later = serde_json::from_value::<MessagesUsage>(Value::Object(reported)).ok()?;
            *usage = stream_usage::over(later, std::mem::take(usage));
            match serde_json::to_value(&*usage) {
                Ok(Value::Object(fields)) => Some(fields),
                _ => None,
            }
        });
    }
}

/// The served Messages answer, before the route renders it for the client.
#[derive(Clone, Debug, PartialEq)]
pub enum ServedMessage {
    /// A complete answer's body, which Python's `AnthropicConfig.transform_response` reads.
    Complete(Map<String, Value>),
    /// A stream's events so far, read as the Anthropic passthrough logging handler reads them.
    Streamed(Box<ServedStream>),
}

impl ServedMessage {
    /// Adds one stream event's `data` to the stream `served` keeps, starting it on the first.
    pub fn see(served: &mut Option<Self>, data: &str) {
        match served.get_or_insert_with(|| Self::Streamed(Box::default())) {
            Self::Streamed(stream) => stream.see(data),
            Self::Complete(_) => {}
        }
    }

    /// The `ModelResponse.model_dump()` Python logs for the answer. `streamed_model` is the model
    /// a stream's response is named by, the one Python priced the call with; a complete answer
    /// keeps the model its body names.
    pub fn logged_response(
        &self,
        streamed_model: &str,
        context: &ResponseContext<'_>,
    ) -> Result<LoggedResponse, Error> {
        match self {
            Self::Complete(body) => complete_response(body, context),
            Self::Streamed(stream) => stream.message.response(streamed_model, context),
        }
    }
}

#[cfg(test)]
mod tests {
    use litellm_inference_messages::stream_usage::testing::{ending, final_shapes, started};
    use rstest::rstest;
    use rstest_reuse::apply;
    use serde_json::json;

    use super::*;

    const START: &str = r#"{"type":"message_start","message":{"id":"msg_1","model":"claude","usage":{"input_tokens":3,"output_tokens":1}}}"#;
    const TEXT: &str =
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}"#;
    const DELTA: &str = r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}"#;

    fn context() -> ResponseContext<'static> {
        ResponseContext {
            created: 1,
            fallback_id: "fallback",
            requested_speed: None,
            count_tokens: &|_, _| 0,
        }
    }

    fn logged(served: &ServedMessage) -> Value {
        json!(
            served
                .logged_response("claude-priced", &context())
                .expect("loggable")
        )
    }

    #[rstest]
    fn a_stream_is_kept_event_by_event() {
        let mut served = None;
        ServedMessage::see(&mut served, START);
        ServedMessage::see(&mut served, TEXT);
        ServedMessage::see(&mut served, DELTA);
        let logged = logged(&served.expect("kept"));
        assert_eq!(
            (
                &logged["id"],
                &logged["model"],
                &logged["choices"][0]["message"]["content"],
                &logged["usage"]["total_tokens"]
            ),
            (
                &json!("msg_1"),
                &json!("claude-priced"),
                &json!("Hi"),
                &json!(5)
            )
        );
    }

    fn logged_usage(last: &Value) -> Value {
        let mut served = None;
        for event in [
            json!({"type": "message_start", "message": {"id": "msg_1", "model": "claude", "usage": started()}}),
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}}),
            json!({"type": "content_block_stop", "index": 0}),
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": last}),
        ] {
            ServedMessage::see(&mut served, &event.to_string());
        }
        logged(&served.expect("served"))["usage"].clone()
    }

    /// However a stream's last `message_delta` states its usage, the stream logs what one restating the usage it
    /// ends on logs
    #[apply(final_shapes)]
    fn a_stream_logs_the_usage_its_final_shape_ends_on(
        #[case] last: Value,
        #[case] ends_on: Value,
    ) {
        assert_eq!(logged_usage(&last), logged_usage(&ends_on));
    }

    #[rstest]
    fn a_complete_answer_keeps_the_model_its_body_names() {
        let body = json!({
            "id": "msg_2", "type": "message", "role": "assistant", "model": "claude-served",
            "content": [{"type": "text", "text": "Hi"}], "stop_reason": "end_turn",
            "stop_sequence": null, "usage": {"input_tokens": 3, "output_tokens": 2}
        });
        let served = ServedMessage::Complete(body.as_object().cloned().unwrap_or_default());
        assert_eq!(logged(&served)["model"], json!("claude-served"));
    }

    #[rstest]
    fn an_event_after_a_complete_answer_changes_nothing() {
        let mut served = Some(ServedMessage::Complete(Map::new()));
        ServedMessage::see(&mut served, START);
        assert_eq!(served, Some(ServedMessage::Complete(Map::new())));
    }
}
