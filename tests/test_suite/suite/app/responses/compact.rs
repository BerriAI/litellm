//! `compact` and `input_tokens` (plan P4 Task 8; design §8.18.3, §8.18.4.4). Compaction is a
//! billed call served only by a deployment that declares it; the typed stub of the plan's OD-8
//! exception answers it, with usage the tests choose.

use litellm_app::admission::AdmissionFailure;
use litellm_app::error::AppError;
use litellm_app::inference::count_tokens::CountTokens;
use litellm_app::inference::{CompactEndpoint, ResponseBody};
use litellm_domain::router::policy::DeploymentParams;
use litellm_protocol::responses::Input;
use serde_json::json;

use super::{
    MODEL, ask, complete, count_rows, create, member_key, settled, world, world_declaring,
    world_limited,
};
use crate::support::bounded;

fn declares_compact() -> DeploymentParams {
    DeploymentParams {
        compact: true,
        ..DeploymentParams::default()
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn compact_without_declared_capability_is_400() {
    bounded(async {
        let w = world("resp_compact_undeclared").await;
        let refused = w
            .rig
            .pipeline::<CompactEndpoint>()
            .run(
                w.rig
                    .inbound(json!({"model": MODEL, "input": "a long history"}), &[]),
            )
            .await;
        assert!(
            matches!(refused, Err(AppError::InvalidRequest { .. })),
            "{:?}",
            refused.map(|_| ())
        );
        assert!(w.rig.stub_responses.compacted.lock().unwrap().is_empty());
        assert_eq!(w.rig.stack.operations().await, 0, "nothing was reserved");
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn compact_is_served_by_the_declaring_deployment_and_billed() {
    bounded(async {
        let w = world_declaring("resp_compact", &declares_compact()).await;
        let first = complete(create(&w.rig, ask("hi")).await.unwrap());
        let colleague = member_key(&w.rig, "colleague@example.test").await;

        let response = w
            .rig
            .pipeline::<CompactEndpoint>()
            .run(w.rig.inbound(
                json!({"model": MODEL, "input": "and then?", "previous_response_id": first.id}),
                &[],
            ))
            .await
            .unwrap();
        let ResponseBody::Complete(compacted) = response.body else {
            panic!("a compaction does not stream");
        };
        assert_eq!(compacted.output.len(), 1);

        let sent = w.rig.stub_responses.compacted.lock().unwrap().clone();
        assert_eq!(sent.len(), 1);
        assert_eq!(
            sent[0].previous_response_id, None,
            "the history is expanded"
        );
        assert!(
            !sent[0].extra.contains_key("x_litellm_output_cap"),
            "the cost bound's cap is not sent upstream"
        );
        let Some(Input::Items(history)) = &sent[0].input else {
            panic!("the upstream gets the history as items");
        };
        assert_eq!(
            history.len(),
            3,
            "the first request, its answer and the new input"
        );

        settled(&w.rig, 2).await;
        assert_eq!(
            count_rows(&w.rig).await,
            1,
            "a compaction is not a stored resource"
        );

        let again = w
            .rig
            .pipeline::<CompactEndpoint>()
            .run(w.rig.inbound(
                json!({"model": MODEL, "previous_response_id": first.id}),
                &[],
            ))
            .await;
        assert!(again.is_ok(), "the owner can compact again");
        let mut inbound = w.rig.inbound(
            json!({"model": MODEL, "previous_response_id": first.id}),
            &[],
        );
        inbound.creds = Some(litellm_app::auth::Credentials::Bearer(colleague));
        let refused = w.rig.pipeline::<CompactEndpoint>().run(inbound).await;
        assert!(
            matches!(
                refused,
                Err(AppError::Admission(
                    AdmissionFailure::PreviousResponseNotFound
                ))
            ),
            "{:?}",
            refused.map(|_| ())
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn input_tokens_counts_rpm_only_no_operation() {
    bounded(async {
        let w = world_limited("resp_input_tokens", 100).await;
        let first = complete(create(&w.rig, ask("hi")).await.unwrap());
        let colleague = member_key(&w.rig, "colleague@example.test").await;
        let count = |body: serde_json::Value| {
            let counting = CountTokens::new(w.rig.services());
            let inbound = w.rig.inbound(body, &[]);
            async move { counting.run_input(inbound).await }
        };
        let scope = w.rig.stack.team_scope();
        let (requests, tokens, permits) = w.rig.stack.counters(&scope).await;
        let operations = w.rig.stack.operations().await;

        let plain =
            count(json!({"model": MODEL, "input": "hello there", "instructions": "be brief"}))
                .await
                .unwrap();
        assert!(
            plain.estimated,
            "the gateway counts with a public tokenizer"
        );
        assert!(plain.response.input_tokens > 0);
        assert_eq!(
            w.rig.stack.counters(&scope).await,
            (requests + 1, tokens, permits),
            "one request, no tokens, no permit"
        );
        assert_eq!(
            w.rig.stack.operations().await,
            operations,
            "nothing is billed"
        );

        let with_history = count(json!({
            "model": MODEL, "input": "hello there", "instructions": "be brief",
            "previous_response_id": first.id,
        }))
        .await
        .unwrap();
        assert!(
            with_history.response.input_tokens > plain.response.input_tokens,
            "the history of the parent is part of the input"
        );

        let nameless = count(json!({"input": "hello"})).await;
        assert!(matches!(nameless, Err(AppError::InvalidRequest { .. })));
        let mut inbound = w.rig.inbound(
            json!({"model": MODEL, "input": "x", "previous_response_id": first.id}),
            &[],
        );
        inbound.creds = Some(litellm_app::auth::Credentials::Bearer(colleague));
        let refused = CountTokens::new(w.rig.services()).run_input(inbound).await;
        assert!(
            matches!(
                refused,
                Err(AppError::Admission(
                    AdmissionFailure::PreviousResponseNotFound
                ))
            ),
            "{:?}",
            refused.map(|_| ())
        );
        w.rig.close().await;
    })
    .await;
}
