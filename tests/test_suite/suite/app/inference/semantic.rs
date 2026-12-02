//! The semantic cache layer inside the call pipeline: step 5b after an exact miss. A near-identical
//! question is served at zero cost while its embedding is admitted and billed as an operation of
//! its own; streamed requests and results stitched from two deployments never reach the layer.
//!
//! The embeddings stub answers a one-dimensional vector holding the number its input parses as
//! (`-1` for any other text), so "5" and "7" are the same question to it and "hi" is not.

use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::cache::{CachePolicy, SemanticPolicy, ThresholdMilli};
use litellm_domain::ids::ModelGroupId;
use litellm_test_suite::semantic_store::MemStore;
use litellm_test_suite::tenant::GroupPolicy;
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::attached::{call, events, ops};
use super::rig::{Rig, STUB, closed_base};
use super::stream::{all_frames, body_of};
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

pub(super) fn semantic_cache_policy(embedding: ModelGroupId) -> CachePolicy {
    CachePolicy {
        enabled: true,
        ttl_s: NonZeroU32::new(600).unwrap(),
        semantic: Some(SemanticPolicy {
            threshold_milli: ThresholdMilli::try_from(900).unwrap(),
            embedding_group: embedding,
        }),
        cache_control_injection_points: Vec::new(),
        auto_cache_control: false,
    }
}

pub(super) fn ask(model: &str, question: &str, stream: bool) -> Value {
    json!({
        "model": model,
        "stream": stream,
        "messages": [{"role": "user", "content": question}],
    })
}

/// A rig with a caching group `main` that has a semantic layer over an in-memory store.
async fn open(case: &str) -> (Rig, Arc<MemStore>) {
    let mut rig = Rig::open(case, Setup::default()).await;
    let embedding = rig.semantic_embedder().await;
    let policy = GroupPolicy {
        cache: semantic_cache_policy(embedding),
        ..GroupPolicy::default()
    };
    let main = rig.group("main", ModelGroupKind::Exact, policy).await;
    rig.deployment(main, STUB, closed_base(), "gpt-4o").await;
    rig.publish().await;
    let store = Arc::new(MemStore::default());
    rig.install_semantic(
        Arc::clone(&store) as Arc<dyn litellm_ports::semantic_cache::SemanticStore>
    );
    (rig, store)
}

/// `(origin, state, settled amount)` of the operations booked as children of the main operation of
/// `request`: the embeddings the semantic lookup made for it.
async fn children_of(
    rig: &Rig,
    request: litellm_domain::ids::RequestId,
) -> Vec<(String, String, Option<Decimal>)> {
    let main = ops(rig, request).await.remove(0).14;
    sqlx::query!(
        "SELECT origin, state, settled_amount FROM billing_operations WHERE parent_operation_id = $1",
        main
    )
    .fetch_all(rig.pg())
    .await
    .unwrap()
    .into_iter()
    .map(|row| (row.origin, row.state, row.settled_amount))
    .collect()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn semantic_hit_settles_zero_cost_for_main_and_still_bills_the_embedding_operation() {
    bounded(async {
        let (rig, store) = open("sem_hit").await;
        let (first_request, first) = call(&rig, ask("main", "5", false)).await;
        first.unwrap();
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        assert_eq!(store.count(), 1, "the answer is stored after the commit");
        let first_children = children_of(&rig, first_request).await;
        assert_eq!(first_children.len(), 1, "the miss billed its embedding too");

        let (request, hit) = call(&rig, ask("main", "7", false)).await;
        let response = hit.unwrap();
        assert!(matches!(
            response.body,
            litellm_app::inference::ResponseBody::Complete(_)
        ));
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            1,
            "the similar question is served from the semantic layer"
        );

        let recorded = events(&rig, request).await;
        assert_eq!(recorded.len(), 1, "{recorded:?}");
        assert_eq!(
            (recorded[0].1.as_str(), recorded[0].6, recorded[0].9),
            ("primary", Decimal::ZERO, true),
            "the main operation settles at zero as a cache hit"
        );
        let children = children_of(&rig, request).await;
        assert_eq!(children.len(), 1, "{children:?}");
        let (origin, state, settled) = &children[0];
        assert_eq!((origin.as_str(), state.as_str()), ("system", "settled"));
        assert!(
            settled.is_some_and(|amount| amount > Decimal::ZERO),
            "the embedding is billed: {settled:?}"
        );
        let seen = rig.stub_embed.seen.lock().unwrap().clone();
        assert_eq!(seen, vec![vec!["5".to_owned()], vec!["7".to_owned()]]);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_dissimilar_question_misses_and_a_refused_embedding_does_not_fail_the_call() {
    bounded(async {
        let (rig, store) = open("sem_miss").await;
        call(&rig, ask("main", "5", false)).await.1.unwrap();
        call(&rig, ask("main", "hi", false)).await.1.unwrap();
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            2,
            "a question that is not near goes upstream"
        );
        assert_eq!(store.count(), 2);

        *rig.stub_embed.fail_on.lock().unwrap() = Some((
            "9".to_owned(),
            litellm_ports::provider::UpstreamError {
                class: litellm_domain::router::UpstreamErrorClass::BadRequest,
                status: Some(400),
                provider_code: None,
                retry_after: None,
                sent: true,
            },
        ));
        call(&rig, ask("main", "9", false)).await.1.unwrap();
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 3);
        assert_eq!(
            store.count(),
            2,
            "nothing is stored under a failed embedding"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stream_requests_neither_read_nor_write_the_semantic_cache() {
    bounded(async {
        let (rig, store) = open("sem_stream").await;
        call(&rig, ask("main", "5", false)).await.1.unwrap();
        assert_eq!(store.count(), 1);
        let embedded = rig.stub_embed.calls.load(Ordering::SeqCst);
        let searched = store.searched.lock().unwrap().len();
        let upstream = rig.stub.calls.load(Ordering::SeqCst);

        for question in ["7", "hi"] {
            let response = rig.call(ask("main", question, true), &[]).await.unwrap();
            let frames = all_frames(body_of(response)).await;
            assert!(
                frames.iter().any(|frame| frame.contains("hello")),
                "{frames:?}"
            );
        }
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            upstream + 2,
            "a streamed question that is near a stored one still goes upstream"
        );
        assert_eq!(
            rig.stub_embed.calls.load(Ordering::SeqCst),
            embedded,
            "nothing is embedded"
        );
        assert_eq!(
            store.searched.lock().unwrap().len(),
            searched,
            "nothing is searched"
        );
        assert_eq!(store.count(), 1, "nothing is written");
        rig.close().await;
    })
    .await;
}
