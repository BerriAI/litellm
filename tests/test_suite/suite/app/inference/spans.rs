//! The span tree of a call (plan Task 28; design §8.9): `request` holds `admission` and one
//! `router.attempt` per attempt, and each attempt holds its `provider.call` with the GenAI
//! semantic-convention attributes.
//!
//! D2 exception (plan E-T21-1 ruling): the upstream is the typed `StubChat` of `rig`.

use litellm_test_suite::spans::SpanCapture;

use super::rig::{Rig, STUB, chat};
use super::stream::{all_frames, body_of, streamed, stubbed};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

fn parents(cap: &SpanCapture, name: &str) -> Vec<String> {
    cap.parents_of(name).into_iter().flatten().collect()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn request_admission_attempt_provider_nesting() {
    bounded(async {
        let mut rig = Rig::open("span_tree", Setup::default()).await;
        stubbed(&mut rig, "traced").await;
        let cap = SpanCapture::install();
        rig.call(chat("traced"), &[]).await.unwrap();
        assert_eq!(cap.parents_of("request"), vec![None]);
        assert_eq!(parents(&cap, "admission"), vec!["request"]);
        assert_eq!(parents(&cap, "router.attempt"), vec!["request"]);
        assert_eq!(parents(&cap, "provider.call"), vec!["router.attempt"]);
        assert_eq!(cap.closed("router.attempt")[0]["attempt_index"], "0");
        let call = &cap.closed("provider.call")[0];
        assert_eq!(call["gen_ai.operation.name"], "chat");
        assert_eq!(call["gen_ai.provider.name"], STUB);
        assert_eq!(call["gen_ai.request.model"], PRICED_MODEL);
        let usage = rig.stub.usage.clone();
        assert_eq!(
            call["gen_ai.usage.input_tokens"],
            (usage.input_uncached + usage.cache_read).to_string()
        );
        assert_eq!(
            call["gen_ai.usage.output_tokens"],
            (usage.output_text + usage.output_reasoning).to_string()
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_stream_keeps_its_attempt_under_the_request() {
    bounded(async {
        let mut rig = Rig::open("span_stream", Setup::default()).await;
        stubbed(&mut rig, "traced").await;
        let cap = SpanCapture::install();
        let response = rig.call(streamed("traced"), &[]).await.unwrap();
        all_frames(body_of(response)).await;
        assert_eq!(parents(&cap, "router.attempt"), vec!["request"]);
        assert_eq!(parents(&cap, "provider.call"), vec!["router.attempt"]);
        rig.close().await;
    })
    .await;
}
