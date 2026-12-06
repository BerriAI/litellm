//! A `mock_response` served as a stream (plan Task 22c; design A.3.13.6): synthesized chunks go
//! through the commit point and the stream's ending, no deployment is called and the reserved
//! operation settles at zero as a mock whatever the stream's end. The deployment is a real compat
//! adapter in front of a recording proxy, which proves that nothing leaves the gateway.

use futures_util::StreamExt;
use litellm_app::error::AppError;
use litellm_app::inference::{CompletionsEndpoint, MessagesEndpoint, ResponseBody};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::controls::rules::Capability;
use litellm_domain::money::Money;
use litellm_domain::router::UpstreamErrorClass;
use litellm_test_suite::faults::{Fault, FaultProxy};
use serde_json::{Value, json};

use super::rig::{Rig, base_of, closed_port};
use super::stream::{DONE, all_frames, body_of, quick, settled_operations};
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

const TEXT: &str = "abcdefghijklmnopqrstu";

async fn mocked_rig(case: &str, name: &str, provider: &str, model: &str) -> (Rig, FaultProxy) {
    let mut rig = Rig::open(case, Setup::default()).await;
    rig.caps.0.lock().unwrap().insert(Capability::Mock);
    let proxy = FaultProxy::start(
        format!("127.0.0.1:{}", closed_port()).parse().unwrap(),
        Fault::CaptureThenReset,
    )
    .await
    .unwrap();
    let group = rig.group(name, ModelGroupKind::Exact, quick(|_| {})).await;
    rig.deployment(group, provider, base_of(proxy.addr()), model)
        .await;
    rig.publish().await;
    (rig, proxy)
}

fn request(model: &str, mock: Value, extra: Value) -> Value {
    let mut body = json!({
        "model": model, "stream": true, "max_tokens": 5,
        "messages": [{"role": "user", "content": "hi"}], "litellm": {"mock": mock},
    });
    if let (Some(body), Some(extra)) = (body.as_object_mut(), extra.as_object()) {
        extra.iter().for_each(|(k, v)| {
            body.insert(k.clone(), v.clone());
        });
    }
    body
}

fn payloads(frames: &[String]) -> Vec<Value> {
    frames
        .iter()
        .filter(|frame| frame.as_str() != DONE)
        .filter_map(|frame| frame.split_once("data: ").map(|(_, data)| data))
        .filter_map(|data| serde_json::from_str(data.trim_end()).ok())
        .collect()
}

#[tokio::test]
async fn chat_mock_streams_fixed_size_chunks_and_settles_at_zero() {
    bounded(async {
        let (rig, proxy) = mocked_rig(
            "mock_stream_chat",
            "mocked",
            "mistral",
            "mistral-small-latest",
        )
        .await;
        let response = rig
            .call(request("mocked", json!({"response": TEXT}), json!({})), &[])
            .await
            .unwrap();
        assert_eq!(response.status, 200);
        assert_eq!(response.headers.response_cost, None);
        let mut body = body_of(response);
        let mut frames = Vec::new();
        while let Some(frame) = body.next().await {
            let frame = String::from_utf8_lossy(&frame).into_owned();
            if frame == DONE {
                assert_eq!(
                    rig.stack.in_state("settled").await,
                    1,
                    "the terminator follows the confirmed settlement"
                );
            }
            frames.push(frame);
        }
        assert_eq!(frames.last().map(String::as_str), Some(DONE));
        let chunks = payloads(&frames);
        let pieces: Vec<&str> = chunks
            .iter()
            .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
            .filter(|text| !text.is_empty())
            .collect();
        assert_eq!(pieces, ["abcdefgh", "ijklmnop", "qrstu"]);
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        assert!(
            chunks
                .iter()
                .skip(1)
                .all(|chunk| chunk["choices"][0]["delta"]["role"].is_null()),
            "{frames:?}"
        );
        let finishes: Vec<&Value> = chunks
            .iter()
            .filter(|chunk| chunk["choices"][0]["finish_reason"] == "stop")
            .collect();
        assert_eq!(finishes.len(), 1);
        assert!(
            !chunks
                .iter()
                .any(|chunk| chunk.get("usage").is_some_and(Value::is_object)),
            "the client did not ask for usage: {frames:?}"
        );
        assert!(
            proxy.captured_requests().is_empty(),
            "no outbound connection"
        );
        let events = rig.events().await;
        assert_eq!(events.len(), 1);
        assert!(events[0].mock, "the usage event is marked as a mock");
        assert_eq!(events[0].credential_source, None);
        let items = super::stream::written(&rig);
        assert!(
            items.iter().all(|item| item.cost.total == Money::ZERO),
            "{items:?}"
        );
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn chat_mock_stream_sends_usage_only_when_asked_and_carries_tool_calls() {
    bounded(async {
        let (rig, _proxy) = mocked_rig(
            "mock_stream_usage",
            "mocked",
            "mistral",
            "mistral-small-latest",
        )
        .await;
        let mock = json!({
            "response": "x",
            "tool_calls": [{"id": "c1", "type": "function",
                            "function": {"name": "f", "arguments": "{}"}}],
        });
        let asked = request(
            "mocked",
            mock,
            json!({"stream_options": {"include_usage": true}}),
        );
        let frames = all_frames(body_of(rig.call(asked, &[]).await.unwrap())).await;
        let chunks = payloads(&frames);
        let usage: Vec<&Value> = chunks
            .iter()
            .map(|chunk| &chunk["usage"])
            .filter(|usage| usage.is_object())
            .collect();
        assert_eq!(usage.len(), 1, "{frames:?}");
        assert_eq!(usage[0]["total_tokens"], 0);
        assert!(
            chunks
                .last()
                .is_some_and(|chunk| chunk["choices"].as_array().is_some_and(Vec::is_empty))
        );
        let call = chunks
            .iter()
            .find_map(|chunk| chunk["choices"][0]["delta"]["tool_calls"][0].as_object())
            .expect("the tool call is streamed");
        assert!(
            chunks
                .iter()
                .any(|chunk| chunk["choices"][0]["finish_reason"] == "tool_calls"),
            "a stream that ends in a tool call says so: {frames:?}"
        );
        assert_eq!(call["index"], 0);
        assert_eq!(call["id"], "c1");
        settled_operations(&rig, 1).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_client_that_leaves_a_mock_stream_is_still_settled_at_zero() {
    bounded(async {
        let (rig, _proxy) = mocked_rig(
            "mock_stream_cut",
            "mocked",
            "mistral",
            "mistral-small-latest",
        )
        .await;
        let long = "0123456789".repeat(200);
        let response = rig
            .call(request("mocked", json!({"response": long}), json!({})), &[])
            .await
            .unwrap();
        let mut body = body_of(response);
        assert!(body.next().await.is_some());
        drop(body);
        settled_operations(&rig, 1).await;
        let events = rig.events().await;
        assert_eq!(events.len(), 1);
        assert!(events[0].mock);
        let items = super::stream::written(&rig);
        assert!(
            items.iter().all(|item| item.cost.total == Money::ZERO),
            "{items:?}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_mock_timeout_is_refused_before_a_stream_opens() {
    bounded(async {
        let (rig, proxy) = mocked_rig("mock_stream_timeout", "mocked", "mistral", "mistral-small-latest").await;
        let outcome = rig
            .call(request("mocked", json!({"timeout": true}), json!({})), &[])
            .await;
        assert!(
            matches!(&outcome, Err(AppError::Upstream(e)) if e.class == UpstreamErrorClass::Timeout),
            "{outcome:?}"
        );
        assert!(proxy.captured_requests().is_empty());
        assert_eq!(rig.stack.in_state("settled").await, 0);
        assert_eq!(rig.stack.in_state("reserved").await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn completions_and_messages_mocks_stream_in_their_own_shape() {
    bounded(async {
        // A priced model: an unpriced one is refused at admission, a mock included (user ruling 71).
        let (rig, _proxy) = mocked_rig(
            "mock_stream_shapes",
            "text",
            "fireworks_ai",
            "accounts/fireworks/models/deepseek-coder-v2-instruct",
        )
        .await;
        let group = rig.group("msgs", ModelGroupKind::Exact, quick(|_| {})).await;
        rig.deployment(
            group,
            "deepseek",
            base_of(
                FaultProxy::start(
                    format!("127.0.0.1:{}", closed_port()).parse().unwrap(),
                    Fault::CaptureThenReset,
                )
                .await
                .unwrap()
                .addr(),
            ),
            "deepseek-chat",
        )
        .await;
        let mut rig = rig;
        rig.publish().await;
        let mock = json!({"mock": {"response": TEXT}});
        let completion = rig
            .pipeline::<CompletionsEndpoint>()
            .run(rig.inbound(
                json!({"model": "text", "prompt": "hi", "max_tokens": 5, "stream": true, "litellm": mock}),
                &[],
            ))
            .await
            .unwrap();
        let ResponseBody::Stream(stream) = completion.body else {
            panic!("a stream was expected");
        };
        let frames = all_frames(stream).await;
        let text: String = payloads(&frames)
            .iter()
            .filter_map(|chunk| chunk["choices"][0]["text"].as_str())
            .collect();
        assert_eq!(text, TEXT);
        assert_eq!(frames.last().map(String::as_str), Some(DONE));
        let message = rig
            .pipeline::<MessagesEndpoint>()
            .run(rig.inbound(
                json!({"model": "msgs", "max_tokens": 5, "stream": true, "litellm": mock,
                       "messages": [{"role": "user", "content": "hi"}]}),
                &[],
            ))
            .await
            .unwrap();
        let ResponseBody::Stream(stream) = message.body else {
            panic!("a stream was expected");
        };
        let frames = all_frames(stream).await;
        let names: Vec<&str> = frames
            .iter()
            .filter_map(|frame| frame.strip_prefix("event: "))
            .filter_map(|rest| rest.split('\n').next())
            .collect();
        assert_eq!(names.first(), Some(&"message_start"));
        assert_eq!(names.last(), Some(&"message_stop"));
        assert_eq!(names.iter().filter(|name| **name == "content_block_delta").count(), 3);
        let text: String = payloads(&frames)
            .iter()
            .filter_map(|event| event["delta"]["text"].as_str())
            .collect();
        assert_eq!(text, TEXT);
        settled_operations(&rig, 2).await;
        rig.close().await;
    })
    .await;
}
