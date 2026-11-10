//! The Messages API: `POST /v1/messages`, non-streaming and as server-sent events. The event
//! order is checked as it arrives (`message_start` first, `message_stop` last, an `error` event
//! ends the stream), usage is merged from `message_start` and the cumulative `message_delta` and
//! is yielded once after `message_stop`, and nothing after `message_stop` is read.

use std::time::Instant;

use futures_util::stream::{self, BoxStream};
use futures_util::{Stream, StreamExt};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::normalize::AnthropicUsage;
use litellm_domain::usage::{SearchTier, ServerToolKind, Usage};
use litellm_infra_providers_core::deadline::{attempt_deadline, complete_by, stream_by};
use litellm_infra_providers_core::stream::{Frame, sse_frames};
use litellm_ports::provider::{Call, Outcome, StreamItem, UpstreamError, upstream_model_of};
use litellm_protocol::messages as wire;
use serde_json::{Map, Value};

use crate::{
    AnthropicAdapter, Attempt, EVENT_STREAM, JSON, MAX_RESPONSE_BYTES, Outbound, malformed,
    sent_failure, truncated,
};

pub(crate) const MESSAGES_PATH: &str = "/v1/messages";
const MESSAGE_OBJECT: &str = "message";

impl AnthropicAdapter {
    pub(crate) async fn messages_call(
        &self,
        call: Call<'_, wire::Request>,
    ) -> Result<Outcome<wire::Response, wire::StreamEvent>, UpstreamError> {
        litellm_infra_providers_core::media::gate_content("anthropic", &call.request.messages)?;
        let attempt = Attempt::of(&call);
        let model =
            upstream_model_of(call.deployment.row, call.deployment.captured_model).into_owned();
        let streaming = call.request.stream == Some(true);
        let body = wire::Request {
            model,
            ..call.request
        };
        let out = self.post(
            &attempt,
            MESSAGES_PATH,
            &body,
            if streaming { EVENT_STREAM } else { JSON },
        )?;
        if !streaming {
            let (response, usage) = self.unary(&attempt, out).await?;
            return Ok(Outcome::Complete(response, usage));
        }
        Ok(Outcome::Stream(self.open_events(&attempt, out).await?))
    }

    /// A non-streaming exchange: the response and the usage it reports.
    pub(crate) async fn unary(
        &self,
        attempt: &Attempt<'_>,
        out: Outbound,
    ) -> Result<(wire::Response, Usage), UpstreamError> {
        let bytes = self.exchange(out, attempt, MAX_RESPONSE_BYTES).await?;
        let response: wire::Response = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
        if response.kind != MESSAGE_OBJECT {
            return Err(malformed());
        }
        let usage = response
            .usage
            .value()
            .and_then(|usage| serde_json::to_value(usage).ok())
            .map_or_else(Usage::estimated, usage_of);
        Ok((response, usage))
    }

    /// The events of a streaming exchange and, after `message_stop`, its usage. The first
    /// content delta must arrive within `ttft`, every later event within `idle`.
    pub(crate) async fn open_events(
        &self,
        attempt: &Attempt<'_>,
        out: Outbound,
    ) -> Result<
        BoxStream<'static, Result<StreamItem<wire::StreamEvent>, UpstreamError>>,
        UpstreamError,
    > {
        let first_by = attempt_deadline(
            Instant::now(),
            attempt.timeouts.ttft,
            attempt.request_budget,
        );
        let timeouts = attempt.timeouts;
        let opened = async {
            let sent = out.transport.send(out.request, &timeouts).await?;
            self.success(sent.response).await
        };
        let response = complete_by(opened, first_by).await?;
        let frames = sse_frames(response.into_stream()).boxed();
        Ok(stream_by(
            events(frames),
            first_by,
            timeouts.idle,
            |item| matches!(item, StreamItem::Event(event) if event.carries_content()),
        )
        .boxed())
    }
}

/// The class of an `error` event by the type the API names.
fn event_class(kind: &str) -> UpstreamErrorClass {
    match kind {
        "overloaded_error" => UpstreamErrorClass::Overloaded,
        "rate_limit_error" => UpstreamErrorClass::RateLimited,
        "authentication_error" | "permission_error" => UpstreamErrorClass::Auth,
        "not_found_error" => UpstreamErrorClass::NotFound,
        "billing_error" => UpstreamErrorClass::PaymentRequired,
        "timeout_error" => UpstreamErrorClass::Timeout,
        "invalid_request_error" | "request_too_large" => UpstreamErrorClass::BadRequest,
        _ => UpstreamErrorClass::Server,
    }
}

fn event_failure(kind: &str) -> UpstreamError {
    UpstreamError {
        provider_code: Some(kind.to_owned()),
        ..sent_failure(event_class(kind))
    }
}

/// The `usage` a response or a `message_start` carries, as the normalizer reads it, with the
/// web searches the server tools ran.
pub(crate) fn usage_of(raw: Value) -> Usage {
    let searches = raw
        .get("server_tool_use")
        .and_then(|tools| tools.get("web_search_requests"))
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let normalized = serde_json::from_value::<AnthropicUsage>(raw)
        .map_err(|error| error.to_string())
        .and_then(|usage| usage.normalize().map_err(|error| error.to_string()));
    match normalized {
        Ok(mut usage) => {
            if searches > 0 {
                usage.server_tool_calls.insert(
                    ServerToolKind::WebSearch {
                        tier: SearchTier::Medium,
                    },
                    searches,
                );
            }
            usage
        }
        Err(error) => {
            tracing::warn!(%error, "anthropic_usage_not_normalizable");
            Usage::estimated()
        }
    }
}

/// Counts are cumulative, so a later value replaces an earlier one; `null` never does.
fn merge_into(acc: &mut Map<String, Value>, fields: Map<String, Value>) {
    for (key, value) in fields {
        match value {
            Value::Null => {}
            Value::Object(inner) => {
                match acc.entry(key).or_insert_with(|| Value::Object(Map::new())) {
                    Value::Object(existing) => merge_into(existing, inner),
                    slot => *slot = Value::Object(inner),
                }
            }
            other => {
                acc.insert(key, other);
            }
        }
    }
}

fn merge_usage(acc: &mut Map<String, Value>, usage: Option<&wire::Usage>) {
    if let Some(Value::Object(fields)) = usage.and_then(|usage| serde_json::to_value(usage).ok()) {
        merge_into(acc, fields);
    }
}

enum Stage {
    Reading,
    /// `message_stop` was forwarded; the stream's usage is next.
    Usage,
    Over,
}

struct StreamState {
    frames: BoxStream<'static, Result<Frame, UpstreamError>>,
    usage: Map<String, Value>,
    started: bool,
    stage: Stage,
}

impl StreamState {
    /// Checks `event` against the order of the protocol and folds in its usage.
    fn accept(&mut self, event: &wire::StreamEvent) -> Result<(), UpstreamError> {
        match event {
            wire::StreamEvent::Error(failure) => return Err(event_failure(&failure.error.kind)),
            wire::StreamEvent::Ping(_) => {}
            wire::StreamEvent::MessageStart(start) => {
                if self.started {
                    return Err(malformed());
                }
                self.started = true;
                merge_usage(&mut self.usage, start.message.usage.value());
            }
            _ if !self.started => return Err(malformed()),
            wire::StreamEvent::MessageDelta(delta) => {
                merge_usage(&mut self.usage, delta.usage.as_ref());
            }
            wire::StreamEvent::MessageStop(_) => self.stage = Stage::Usage,
            wire::StreamEvent::ContentBlockStart(_)
            | wire::StreamEvent::ContentBlockDelta(_)
            | wire::StreamEvent::ContentBlockStop(_)
            | wire::StreamEvent::Other(_) => {}
        }
        Ok(())
    }
}

fn events(
    frames: BoxStream<'static, Result<Frame, UpstreamError>>,
) -> impl Stream<Item = Result<StreamItem<wire::StreamEvent>, UpstreamError>> + Send + 'static {
    let state = StreamState {
        frames,
        usage: Map::new(),
        started: false,
        stage: Stage::Reading,
    };
    stream::unfold(Some(state), |state| async move {
        let mut state = state?;
        match std::mem::replace(&mut state.stage, Stage::Over) {
            Stage::Over => None,
            Stage::Usage => {
                let usage = usage_of(Value::Object(std::mem::take(&mut state.usage)));
                Some((Ok(StreamItem::Usage(usage)), None))
            }
            Stage::Reading => {
                state.stage = Stage::Reading;
                match next_event(&mut state).await {
                    Ok(item) => Some((Ok(item), Some(state))),
                    Err(error) => Some((Err(error), None)),
                }
            }
        }
    })
}

async fn next_event(
    state: &mut StreamState,
) -> Result<StreamItem<wire::StreamEvent>, UpstreamError> {
    loop {
        let frame = match state.frames.next().await {
            None => return Err(truncated()),
            Some(Err(error)) => return Err(error),
            Some(Ok(Frame::Sse(frame))) => frame,
            Some(Ok(_)) => return Err(malformed()),
        };
        if frame.data.trim().is_empty() {
            continue;
        }
        let event: wire::StreamEvent =
            serde_json::from_str(&frame.data).map_err(|_| malformed())?;
        state.accept(&event)?;
        return Ok(StreamItem::Event(event));
    }
}
