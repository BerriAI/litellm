//! What a streamed `/v1/messages` call is charged when its client leaves before the end, and
//! whether its provider is read on.

mod support;

use std::{convert::Infallible, sync::Arc, time::Duration};

use aws_smithy_eventstream::frame::write_message_to;
use aws_smithy_types::event_stream::{Header, HeaderValue, Message};
use axum::{
    Router,
    body::{Body, Bytes},
    http::Request,
    routing::any,
};
use base64::{Engine, engine::general_purpose::STANDARD};
use futures_util::{StreamExt, future::BoxFuture, stream};
use litellm_callbacks::{
    Callback, ErasedCallback, Field, FieldSet, Hook, HookInput, HookOutput, Manifest, Selection,
    Subscription,
};
use litellm_host::protocol::DetachedDrain;
use rstest::rstest;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt;

const BEDROCK: &str = "bedrock/invoke/anthropic.claude-3-haiku-20240307-v1:0";
const ANTHROPIC: &str = "anthropic/test-model";

/// What the success log read of a call: its input and output tokens, and the failure it is marked
/// with.
type Charged = (Value, Value, Option<String>);

/// A callback that hands on what the log of the call's end reads.
struct EndLog {
    manifest: Manifest,
    charged: mpsc::UnboundedSender<Charged>,
}

impl EndLog {
    fn listening() -> (Arc<dyn ErasedCallback>, mpsc::UnboundedReceiver<Charged>) {
        let (charged, logged) = mpsc::unbounded_channel();
        let manifest = Manifest {
            selection: Selection::with_name("end_log"),
            subscriptions: vec![Subscription {
                reads: FieldSet::of(&[Field::Usage]),
                ..Subscription::on(Hook::AttemptEnded)
            }],
            has_request_state: false,
        };
        (Arc::new(Self { manifest, charged }), logged)
    }
}

impl Callback for EndLog {
    type State = ();

    fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    fn handle<'a>(
        &'a self,
        input: &'a HookInput,
        _state: Option<&'a ()>,
    ) -> BoxFuture<'a, HookOutput> {
        let usage = input.fields.raw(Field::Usage).unwrap().unwrap()["response"].clone();
        let failure = litellm_gateway_inference::record::read(|entries| {
            let failure = entries.failure.as_ref()?;
            failure.error_information(str::to_owned).error_class
        })
        .flatten();
        let _ = self.charged.send((
            usage["prompt_tokens"].clone(),
            usage["completion_tokens"].clone(),
            failure,
        ));
        Box::pin(async { Ok(None) })
    }
}

/// A provider that streams the bytes sent to it, until the sender is dropped. The sender is
/// closed once the gateway hangs up.
async fn provider() -> (String, mpsc::UnboundedSender<Bytes>) {
    let (events, sent) = mpsc::unbounded_channel::<Bytes>();
    let sent = Arc::new(tokio::sync::Mutex::new(Some(sent)));
    let answer = any(move || async move {
        let sent = sent.lock().await.take().unwrap();
        Body::from_stream(stream::unfold(sent, |mut sent| async {
            let bytes = sent.recv().await?;
            Some((Ok::<_, Infallible>(bytes), sent))
        }))
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(axum::serve(listener, Router::new().fallback(answer)).into_future());
    (base, events)
}

/// `event` as the provider of `model` frames it.
fn framed(model: &str, event: &Value) -> Bytes {
    if model == ANTHROPIC {
        let kind = event["type"].as_str().unwrap();
        return format!("event: {kind}\ndata: {event}\n\n").into();
    }
    let payload = json!({"bytes": STANDARD.encode(event.to_string())}).to_string();
    let text = |value: &'static str| HeaderValue::String(value.into());
    let message = Message::new(Bytes::from(payload))
        .add_header(Header::new(":event-type", text("chunk")))
        .add_header(Header::new(":message-type", text("event")));
    let mut wire = Vec::new();
    write_message_to(&message, &mut wire).unwrap();
    wire.into()
}

fn first_events(model: &str) -> Bytes {
    let events = [
        json!({"type": "message_start", "message": {"id": "msg_1", "type": "message",
            "role": "assistant", "model": "test-model", "content": [], "stop_reason": null,
            "stop_sequence": null, "usage": {"input_tokens": 1000, "output_tokens": 1}}}),
        json!({"type": "content_block_start", "index": 0,
            "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 0,
            "delta": {"type": "text_delta", "text": "hello"}}),
    ];
    events.map(|event| framed(model, &event)).concat().into()
}

fn last_events(model: &str) -> Bytes {
    let events = [
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn",
            "stop_sequence": null}, "usage": {"output_tokens": 500}}),
        json!({"type": "message_stop"}),
    ];
    events.map(|event| framed(model, &event)).concat().into()
}

/// What the provider does once the client left.
#[derive(Clone, Copy, PartialEq)]
enum Then {
    Ends,
    SendsNothing,
}

#[rstest]
#[case::bedrock_is_read_on(BEDROCK, 60.0, usize::MAX, Then::Ends, 500)]
#[case::bedrock_goes_silent(BEDROCK, 0.2, usize::MAX, Then::SendsNothing, 1)]
#[case::bedrock_with_no_drains_allowed(BEDROCK, 60.0, 0, Then::SendsNothing, 1)]
#[case::bedrock_with_every_drain_in_use(BEDROCK, 60.0, 1, Then::SendsNothing, 1)]
#[case::anthropic_is_closed(ANTHROPIC, 60.0, usize::MAX, Then::SendsNothing, 1)]
#[tokio::test]
async fn a_stream_its_client_leaves_is_charged_what_the_gateway_read_of_it(
    #[case] model: &str,
    #[case] timeout: f64,
    #[case] limit: usize,
    #[case] then: Then,
    #[case] output_tokens: u64,
) {
    let _another = DetachedDrain {
        timeout: Duration::ZERO,
        limit: usize::MAX,
    }
    .claim();
    let (api_base, events) = provider().await;
    let (end_log, mut logged) = EndLog::listening();
    let (app, _gateway) = support::app_with_settings_and_callbacks(
        model,
        &api_base,
        json!({"aws_region_name": "us-east-1", "timeout": 60}),
        json!({"detached_drain_timeout": timeout, "detached_drain_limit": limit}),
        vec![end_log],
    );
    let request = json!({"model": "public/model", "max_tokens": 16, "stream": true,
        "messages": [{"role": "user", "content": "hi"}]});
    let request = Request::post("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from(request.to_string()))
        .unwrap();

    events.send(first_events(model)).unwrap();
    let response = app.oneshot(request).await.unwrap();
    assert_eq!(response.status(), 200);
    let mut client = response.into_body().into_data_stream();
    let mut received = Vec::new();
    while !String::from_utf8_lossy(&received).contains("hello") {
        received.extend(client.next().await.unwrap().unwrap());
    }
    drop(client);
    if then == Then::Ends {
        events.send(last_events(model)).unwrap();
        drop(events);
    } else {
        tokio::time::timeout(Duration::from_secs(20), events.closed())
            .await
            .expect("the gateway hangs up on the provider");
    }

    let charged = tokio::time::timeout(Duration::from_secs(20), logged.recv())
        .await
        .expect("the call is logged");
    assert_eq!(
        charged,
        Some((
            json!(1000),
            json!(output_tokens),
            Some("ClientDisconnected".to_owned())
        ))
    );
}
