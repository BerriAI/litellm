//! The MCP tool bridge through the real HTTP surface (plan P7 Task 37; design §8.10.17): chat
//! completions and Responses, whole and streamed, over the pipeline rig. The model is the typed
//! chat stub of the plan's OD-8 exception, scripted round by round (round 0 asks for a tool, round
//! 1 answers); the MCP side is the scripted upstream of `app::mcp::round`. Each case asserts what
//! the client sees, that the tool ran, and that both rounds settled under the request's id.

use std::sync::atomic::Ordering;

use axum::Router;
use axum::http::{HeaderMap, StatusCode};
use litellm_domain::ids::RequestId;
use serde_json::{Value, json};

use super::inference::{Site, header_of, json_of, post_json};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::app::mcp::round::{ScriptedMcp, calling_message, parts_in, service};
use crate::app::subcall::drained;
use crate::support::bounded;

const MODEL: &str = "alpha";
const TOOL_RESULT: &str = "tool-answer";

fn bridge_tools() -> Value {
    json!([{ "type": "mcp", "server_url": "litellm_proxy", "require_approval": "never" }])
}

/// A site whose router serves the tool loop, with the model asking for one tool in round 0.
async fn site_and_app(case: &str) -> (Site, Router, std::sync::Arc<ScriptedMcp>) {
    let mut site = Site::open(case, Setup::default(), 100).await;
    site.stub_group(MODEL).await;
    site.rig
        .stub
        .answers
        .lock()
        .unwrap()
        .push_back(calling_message(&["c1"]));
    let mcp = ScriptedMcp::new(TOOL_RESULT);
    let app = site.app_with_tool_loop(service(&site.rig, &mcp));
    (site, app, mcp)
}

fn request_id_of(headers: &HeaderMap) -> RequestId {
    header_of(headers, "x-request-id").parse().unwrap()
}

/// The tool ran once, with the model's call, and both rounds are booked under the request's id.
async fn assert_tool_ran_and_settled(site: &Site, mcp: &ScriptedMcp, request_id: RequestId) {
    {
        let calls = mcp.calls.lock().unwrap();
        assert_eq!(calls.len(), 1, "the gateway executed the tool once");
        assert_eq!(calls[0].name, "srv-search");
    }
    drained(&site.rig).await;
    assert_eq!(parts_in(site.rig.pg(), request_id).await, [0, 1]);
    assert_eq!(site.rig.stub.calls.load(Ordering::SeqCst), 2);
}

/// The `data:` payloads of an SSE body of unnamed frames, `[DONE]` kept as text.
fn data_frames(body: &[u8]) -> Vec<String> {
    std::str::from_utf8(body)
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(str::to_owned)
        .collect()
}

/// The `(event name, data)` pairs of an SSE body of named frames.
fn named_frames(body: &[u8]) -> Vec<(String, Value)> {
    std::str::from_utf8(body)
        .unwrap()
        .split("\n\n")
        .filter_map(|frame| {
            let mut name = None;
            let mut data = None;
            for line in frame.lines() {
                if let Some(value) = line.strip_prefix("event: ") {
                    name = Some(value.to_owned());
                } else if let Some(value) = line.strip_prefix("data: ") {
                    data = serde_json::from_str::<Value>(value).ok();
                }
            }
            Some((name?, data?))
        })
        .collect()
}

#[tokio::test]
async fn chat_completions_run_the_tool_in_the_gateway_and_settle_both_rounds() {
    bounded(async {
        let (site, app, mcp) = site_and_app("http_loop_chat").await;
        let body = json!({
            "model": MODEL,
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": bridge_tools(),
        });
        let (status, headers, bytes) = send(
            &app,
            post_json("/v1/chat/completions", Some(site.key()), &body),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        let response = json_of(&bytes);
        assert_eq!(response["choices"][0]["message"]["content"], "original");
        let rounds = response["usage"]["litellm_rounds"].as_object().unwrap();
        assert_eq!(
            rounds.keys().map(String::as_str).collect::<Vec<_>>(),
            ["0", "1"]
        );
        assert_eq!(rounds["0"]["tool_calls"], 1);
        assert_tool_ran_and_settled(&site, &mcp, request_id_of(&headers)).await;
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn streamed_chat_completions_emit_the_tool_events_before_the_answer() {
    bounded(async {
        let (site, app, mcp) = site_and_app("http_loop_chat_stream").await;
        let body = json!({
            "model": MODEL,
            "stream": true,
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": bridge_tools(),
        });
        let (status, headers, bytes) = send(
            &app,
            post_json("/v1/chat/completions", Some(site.key()), &body),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert_eq!(header_of(&headers, "content-type"), "text/event-stream");
        let frames = data_frames(&bytes);
        assert_eq!(frames.last().map(String::as_str), Some("[DONE]"));
        let chunks: Vec<Value> = frames
            .iter()
            .filter_map(|frame| serde_json::from_str(frame).ok())
            .collect();
        let events: Vec<(usize, &Value)> = chunks
            .iter()
            .enumerate()
            .filter_map(|(at, chunk)| Some((at, chunk.get("litellm_tool_event")?)))
            .collect();
        assert_eq!(events.len(), 2, "{frames:?}");
        assert_eq!(events[0].1["type"], "tool_call");
        assert_eq!(events[1].1["type"], "tool_result");
        assert_eq!(events[1].1["content"], TOOL_RESULT);
        let answer = chunks
            .iter()
            .position(|chunk| chunk.to_string().contains("original"))
            .expect("the final answer is streamed");
        assert!(events[1].0 < answer, "tool events come before the answer");
        assert_tool_ran_and_settled(&site, &mcp, request_id_of(&headers)).await;
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn responses_run_the_tool_in_the_gateway_and_settle_both_rounds() {
    bounded(async {
        let (site, app, mcp) = site_and_app("http_loop_responses").await;
        let body = json!({ "model": MODEL, "input": "hi", "tools": bridge_tools() });
        let (status, headers, bytes) =
            send(&app, post_json("/v1/responses", Some(site.key()), &body)).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        let response = json_of(&bytes);
        assert_eq!(response["object"], "response");
        assert_eq!(response["status"], "completed");
        assert_eq!(response["output"][0]["content"][0]["text"], "original");
        let rounds = response["usage"]["litellm_rounds"].as_object().unwrap();
        assert_eq!(
            rounds.keys().map(String::as_str).collect::<Vec<_>>(),
            ["0", "1"]
        );
        assert_tool_ran_and_settled(&site, &mcp, request_id_of(&headers)).await;
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn streamed_responses_emit_the_tool_events_then_the_output_and_completion() {
    bounded(async {
        let (site, app, mcp) = site_and_app("http_loop_responses_stream").await;
        let body = json!({
            "model": MODEL,
            "input": "hi",
            "stream": true,
            "tools": bridge_tools(),
        });
        let (status, headers, bytes) =
            send(&app, post_json("/v1/responses", Some(site.key()), &body)).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert_eq!(header_of(&headers, "content-type"), "text/event-stream");
        let events = named_frames(&bytes);
        let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(
            names.first().copied(),
            Some("litellm.tool_call"),
            "{names:?}"
        );
        let result = names
            .iter()
            .position(|name| *name == "litellm.tool_result")
            .expect("the tool result event");
        let item = names
            .iter()
            .position(|name| *name == "response.output_item.done")
            .expect("the final output item");
        assert!(
            result < item,
            "tool events come before the answer: {names:?}"
        );
        assert_eq!(names.last().copied(), Some("response.completed"));
        assert_eq!(events[result].1["content"], TOOL_RESULT);
        let (_, completed) = events.last().unwrap();
        assert_eq!(completed["response"]["status"], "completed");
        assert_tool_ran_and_settled(&site, &mcp, request_id_of(&headers)).await;
        site.close().await;
    })
    .await;
}
