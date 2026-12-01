//! A string-array prompt on a deployment that serves chat only (design §7.5 B7, §8.7, UD-36): one
//! chat call per prompt, each on its own operation, answered whole or streamed with the parts in
//! prompt order.
//!
//! D2 exception (plan E-T21-1): the upstream is the typed chat stub of `rig`, whose scripted
//! chunks only drive this repository's bridging, merging and settlement.

use std::sync::atomic::Ordering;

use litellm_app::inference::{CallResponse, CompletionsEndpoint, ResponseBody};
use litellm_domain::admission::models::ModelGroupKind;
use serde_json::{Value, json};

use super::rig::{Rig, STUB, closed_base, default_script};
use super::stream::{all_frames, quick, written};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

async fn chat_only_group(rig: &mut Rig) {
    let group = rig.group("cmp", ModelGroupKind::Exact, quick(|_| {})).await;
    rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
        .await;
    rig.publish().await;
}

async fn run(rig: &Rig, body: Value) -> CallResponse<CompletionsEndpoint> {
    rig.pipeline::<CompletionsEndpoint>()
        .run(rig.inbound(body, &[]))
        .await
        .expect("the call is served")
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn array_prompt_makes_one_chat_call_per_prompt_and_merges_the_answers_in_order() {
    bounded(async {
        let mut rig = Rig::open("cmp_fan_whole", Setup::default()).await;
        chat_only_group(&mut rig).await;
        let response = run(
            &rig,
            json!({ "model": "cmp", "prompt": ["a", "b", "c"], "max_tokens": 5 }),
        )
        .await;
        let ResponseBody::Complete(merged) = response.body else {
            panic!("a complete response was expected");
        };
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            3,
            "one call per prompt"
        );
        let indices: Vec<u32> = merged.choices.iter().map(|choice| choice.index).collect();
        assert_eq!(indices, [0, 1, 2]);
        assert_eq!(
            written(&rig).len(),
            4,
            "the root that calls nothing and one operation per part settle"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn streamed_array_prompt_reaches_the_client_in_prompt_order_with_one_done() {
    bounded(async {
        let mut rig = Rig::open("cmp_fan_stream", Setup::default()).await;
        chat_only_group(&mut rig).await;
        let usage = rig.stub.usage.clone();
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .extend([default_script(&usage), default_script(&usage)]);
        let response = run(
            &rig,
            json!({ "model": "cmp", "prompt": ["a", "b"], "max_tokens": 5, "stream": true,
                    "stream_options": { "include_usage": true } }),
        )
        .await;
        let ResponseBody::Stream(body) = response.body else {
            panic!("a stream was expected");
        };
        let frames = all_frames(body).await.concat();
        assert_eq!(frames.matches("[DONE]").count(), 1, "{frames}");
        let first_of = |index: u32| frames.find(&format!("\"index\":{index}"));
        assert!(first_of(0).is_some() && first_of(1).is_some(), "{frames}");
        assert!(first_of(0) < first_of(1), "part 0 comes first: {frames}");
        assert_eq!(
            frames.matches("\"usage\":{").count(),
            1,
            "one summed usage chunk: {frames}"
        );
        assert_eq!(
            written(&rig).len(),
            3,
            "the root and each part settle on their own operation"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn streamed_array_prompt_beyond_the_part_limit_is_refused_before_anything_is_reserved() {
    bounded(async {
        let mut rig = Rig::open("cmp_fan_limit", Setup::default()).await;
        chat_only_group(&mut rig).await;
        let prompts: Vec<String> = (0..64).map(|n| n.to_string()).collect();
        let outcome = rig
            .pipeline::<CompletionsEndpoint>()
            .run(rig.inbound(
                json!({ "model": "cmp", "prompt": prompts, "max_tokens": 5, "stream": true }),
                &[],
            ))
            .await;
        assert!(outcome.is_err());
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn streamed_part_failing_before_the_commit_after_another_part_finished_is_not_retried() {
    use std::time::Duration;

    use super::rig::{Scripted, delta, finish, usage_chunk};
    use super::stream::{overloaded, usage_of};

    bounded(async {
        let mut rig = Rig::open("cmp_fan_noretry", Setup::default()).await;
        let group = rig.group("cmp", ModelGroupKind::Exact, quick(|_| {})).await;
        for _ in 0..2 {
            rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
                .await;
        }
        rig.publish().await;
        let usage = rig.stub.usage.clone();
        let silent_part = vec![
            delta(json!({"role": "assistant", "content": ""})),
            finish(),
            usage_chunk(usage.input_uncached, usage.output_text),
            Scripted::Usage(usage.clone()),
        ];
        let failing_part = vec![
            Scripted::Pause(Duration::from_millis(300)),
            Scripted::Fail(overloaded()),
        ];
        rig.stub.scripts.lock().unwrap().extend([
            silent_part,
            failing_part,
            default_script(&usage),
            default_script(&usage),
        ]);
        let outcome = rig
            .pipeline::<CompletionsEndpoint>()
            .run(rig.inbound(
                json!({ "model": "cmp", "prompt": ["a", "b"], "max_tokens": 5, "stream": true }),
                &[],
            ))
            .await;
        let error = match outcome {
            Err(error) => error,
            Ok(response) => {
                let ResponseBody::Stream(body) = response.body else {
                    panic!("a failure was expected");
                };
                all_frames(body).await;
                panic!("the call was served");
            }
        };
        assert!(
            matches!(error, litellm_app::error::AppError::Upstream(_)),
            "{error:?}"
        );
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            2,
            "no attempt on the group's other deployment follows one that already billed a part"
        );
        let billed = written(&rig)
            .iter()
            .filter(|item| usage_of(item).output_text > 0)
            .count();
        assert_eq!(billed, 1, "the finished part is billed once");
        rig.close().await;
    })
    .await;
}
