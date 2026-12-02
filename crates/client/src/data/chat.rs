use bytes::BytesMut;
use futures_util::Stream;
use litellm_protocol::chat::{Chunk, Request, Response};
use litellm_util::framer::sse::SseCodec;
use serde_json::Value;
use tokio_util::codec::Decoder as _;

use super::DataClient;
use crate::error::ClientError;
use crate::request::{decode, describe};
use http::Method;
use crate::write::WriteOptions;

const DONE: &str = "[DONE]";
const CHAT_PATH: &str = "/v1/chat/completions";

pub type ChatStream = std::pin::Pin<Box<dyn Stream<Item = Result<Chunk, ClientError>> + Send>>;

struct StreamState {
    response: reqwest::Response,
    codec: SseCodec,
    buffer: BytesMut,
    finished: bool,
}

impl DataClient<'_> {
    /// `POST /v1/chat/completions` without streaming.
    pub async fn chat(&self, request: &Request) -> Result<Response, ClientError> {
        let mut body = serde_json::to_value(request)
            .map_err(|_| ClientError::Decode { path: ".".into() })?;
        if let Some(object) = body.as_object_mut() {
            object.insert("stream".into(), Value::Bool(false));
        }
        self.client
            .request_json(
                Method::POST,
                CHAT_PATH,
                Some(&body),
                &WriteOptions::default(),
            )
            .await
    }

    /// `POST /v1/chat/completions` with `stream: true`. The stream ends at `data: [DONE]`.
    /// Dropping it drops the connection, which cancels the call upstream. An event that is not
    /// JSON, or one over the size cap of the SSE codec, is a `Decode` error; a connection that
    /// breaks is `Transport`.
    pub async fn chat_stream(&self, request: &Request) -> Result<ChatStream, ClientError> {
        let mut body = serde_json::to_value(request)
            .map_err(|_| ClientError::Decode { path: ".".into() })?;
        if let Some(object) = body.as_object_mut() {
            object.insert("stream".into(), Value::Bool(true));
        }
        let bytes = serde_json::to_vec(&body)
            .map_err(|_| ClientError::Decode { path: ".".into() })?;
        let response = self.client.post_stream(CHAT_PATH, bytes.into()).await?;
        let state = StreamState {
            response,
            codec: SseCodec::default(),
            buffer: BytesMut::new(),
            finished: false,
        };
        Ok(Box::pin(futures_util::stream::unfold(
            state,
            next_chunk,
        )))
    }
}

async fn next_chunk(mut state: StreamState) -> Option<(Result<Chunk, ClientError>, StreamState)> {
    loop {
        if state.finished {
            return None;
        }
        match state.codec.decode(&mut state.buffer) {
            Ok(Some(event)) => {
                if event.data.trim() == DONE {
                    return None;
                }
                if event.data.is_empty() {
                    continue;
                }
                let result = decode::<Chunk>(event.data.as_bytes());
                state.finished = result.is_err();
                return Some((result, state));
            }
            Ok(None) => {}
            Err(_) => {
                state.finished = true;
                return Some((Err(ClientError::Decode { path: ".".into() }), state));
            }
        }
        match state.response.chunk().await {
            Ok(Some(bytes)) => state.buffer.extend_from_slice(&bytes),
            Ok(None) => return None,
            Err(error) => {
                state.finished = true;
                return Some((Err(ClientError::Transport(describe(&error))), state));
            }
        }
    }
}
