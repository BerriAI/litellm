//! `POST /v1beta/interactions` with `background=false` through the call pipeline (plan P4
//! Task 20; design §8.18.3 A table): billed like chat, always called with `store=false`, and
//! every request that would make the upstream fetch or look up something with the gateway's
//! account refused before an upstream is reached.
//!
//! D2 exception (plan Global Constraints, OD-8): the upstream is the typed `InteractionsProvider`
//! stub `StubRuns`. Its usage numbers are chosen by the tests and serve only to check this
//! repository's arithmetic and control flow; it imitates no provider's bytes.

use litellm_app::error::AppError;
use litellm_app::inference::{CallResponse, InteractionsEndpoint, ResponseBody};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::usage::Usage;
use litellm_protocol::interactions::Response;
use serde_json::{Value, json};

use super::rig::{Rig, STUB, chat, closed_base};
use super::stream::{all_frames, quick, usage_of, written};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::app::async_jobs::stub_runs::{STUB_RUNS, locked};
use crate::support::bounded;

async fn interactions_group(rig: &mut Rig, name: &str) {
    let group = rig.group(name, ModelGroupKind::Exact, quick(|_| {})).await;
    rig.deployment(group, STUB_RUNS, closed_base(), PRICED_MODEL)
        .await;
    rig.publish().await;
}

fn interaction(model: &str, stream: bool) -> Value {
    json!({ "model": model, "input": "hi", "stream": stream })
}

async fn run(rig: &Rig, body: Value) -> Result<CallResponse<InteractionsEndpoint>, AppError> {
    rig.pipeline::<InteractionsEndpoint>()
        .run(rig.inbound(body, &[]))
        .await
}

fn complete(response: CallResponse<InteractionsEndpoint>) -> Response {
    match response.body {
        ResponseBody::Complete(response) => response,
        ResponseBody::Stream(_) => panic!("a complete response was expected"),
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn interactions_sync_stream_bills_like_chat() {
    bounded(async {
        let mut rig = Rig::open("int_bills", Setup::default()).await;
        interactions_group(&mut rig, "int").await;
        let chat_group = rig
            .group("chatg", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(chat_group, STUB, closed_base(), PRICED_MODEL)
            .await;
        rig.publish().await;
        let usage: Usage = rig.stub.usage.clone();
        *locked(&rig.stub_runs.usage) = usage.clone();

        let sync = run(&rig, interaction("int", false)).await.unwrap();
        let sync_cost = sync.headers.response_cost;
        assert_eq!(complete(sync).status, "completed");
        let chatted = rig.call(chat("chatg"), &[]).await.unwrap();
        assert!(sync_cost.is_some());
        assert_eq!(
            sync_cost, chatted.headers.response_cost,
            "the same usage costs the same through interactions and chat"
        );

        let streamed = run(&rig, interaction("int", true)).await.unwrap();
        let ResponseBody::Stream(body) = streamed.body else {
            panic!("a stream was expected");
        };
        let frames = all_frames(body).await;
        assert!(
            frames.iter().any(|frame| frame.contains("hello")),
            "{frames:?}"
        );
        let items = written(&rig);
        let last = usage_of(items.last().expect("the stream settled"));
        assert_eq!(
            (last.input_uncached, last.output_text),
            (usage.input_uncached, usage.output_text),
            "a stream settles on the usage it ends with"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn interactions_call_stores_nothing_upstream_and_always_sends_an_output_cap() {
    bounded(async {
        let mut rig = Rig::open("int_store", Setup::default()).await;
        interactions_group(&mut rig, "int").await;
        run(&rig, interaction("int", false)).await.unwrap();
        let sent = locked(&rig.stub_runs.creates).last().cloned().unwrap();
        assert_eq!(sent.store, Some(false), "the upstream keeps nothing");
        assert!(
            sent.generation_config
                .and_then(|config| config.max_output_tokens)
                .is_some(),
            "no client cap, the gateway's cap goes upstream"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn interactions_refuse_what_would_reach_the_upstream_with_the_gateways_account() {
    bounded(async {
        let mut rig = Rig::open("int_gate", Setup::default()).await;
        interactions_group(&mut rig, "int").await;
        let cases = [
            (
                "previous interaction",
                json!({ "previous_interaction_id": "interactions/x" }),
            ),
            ("agent", json!({ "agent": "deep-research" })),
            ("background", json!({ "background": true })),
            ("stored", json!({ "store": true })),
            (
                "file uri",
                json!({ "input": [{ "type": "image", "uri": "gs://bucket/a.png" }] }),
            ),
            (
                "remote url",
                json!({ "input": [{ "type": "image", "url": "https://x.test/a.png" }] }),
            ),
            (
                "stored file",
                json!({ "input": [{ "type": "document", "file_id": "files/abc" }] }),
            ),
            (
                "mcp tool",
                json!({ "tools": [{ "type": "mcp_server", "name": "m" }] }),
            ),
            (
                "file search tool",
                json!({ "tools": [{ "type": "file_search" }] }),
            ),
            (
                "tool field",
                json!({ "tools": [{ "type": "function", "name": "f", "server_url": "x" }] }),
            ),
            ("unknown field", json!({ "surprise": 1 })),
            (
                "nested remote",
                json!({ "generation_config": { "stop_sequences": ["https://a.test"] } }),
            ),
        ];
        for (name, patch) in cases {
            let mut body = interaction("int", false);
            body.as_object_mut()
                .unwrap()
                .extend(patch.as_object().unwrap().clone());
            let error = run(&rig, body).await.unwrap_err();
            assert!(
                matches!(error, AppError::InvalidRequest { .. }),
                "{name}: {error:?}"
            );
        }
        assert!(
            locked(&rig.stub_runs.creates).is_empty(),
            "no refused request reached the upstream"
        );
        let allowed = json!({
            "model": "int", "input": [{ "type": "text", "text": "see https://a.test" }],
            "tools": [{ "type": "function", "name": "f", "parameters": { "type": "object" } },
                      { "type": "google_search" }],
            "system_instruction": "be brief",
        });
        run(&rig, allowed).await.unwrap();
        assert_eq!(locked(&rig.stub_runs.creates).len(), 1);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn interactions_on_a_deployment_without_the_family_need_a_bridge() {
    bounded(async {
        let mut rig = Rig::open("int_bridge", Setup::default()).await;
        let group = rig
            .group("chatonly", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
            .await;
        rig.publish().await;
        let error = run(&rig, interaction("chatonly", false)).await.unwrap_err();
        assert!(
            matches!(error, AppError::BridgeUnavailable { .. }),
            "{error:?}"
        );
        assert!(locked(&rig.stub_runs.creates).is_empty());
        rig.close().await;
    })
    .await;
}
