//! Embeddings (plan Task 23; design §7.2, §8.4): the batches an input list divides into, their
//! merge and the encoding conversion, and the fan-out of a call into parts that are admitted in
//! one transaction and settled each on its own.
//!
//! D2 exception (plan E-T21-1, control-side ruling): the upstream of the fan-out cases is a typed
//! `EmbeddingsProvider` stub (`rig::StubEmbeddings`) injected through the provider port. It
//! answers `[n]` for the input `n` and three tokens per input, only so that this repository's
//! batching, merge and settlement arithmetic can be checked; it imitates no provider's bytes. The
//! authorization cases run through the real compat adapter against a recorder.

use std::ops::Range;
use std::sync::atomic::Ordering;

use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::inference::{
    CallResponse, EmbeddingsEndpoint, ResponseBody, convert_encoding, effective_batch,
    merge_embeddings, split_embeddings,
};
use litellm_app::integrations::RequestEventControls;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::billing::BillingEvent;
use litellm_domain::controls::ControlError;
use litellm_domain::controls::RequestControls;
use litellm_domain::controls::rules::Capability;
use litellm_domain::cost::apply::{PricingContext, apply};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{ModelGroupId, RequestId};
use litellm_domain::money::Money;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::{
    ClientCredentials, ClientCredentialsMode, DeploymentParams, RoutingPolicy,
};
use litellm_domain::usage::Usage;
use litellm_domain::usage::event::EventControls;
use litellm_ports::billing::AdmitEffect;
use litellm_ports::provider::{Capabilities, ParamMatrix, UpstreamError};
use litellm_protocol::embeddings::{Embedding, EncodingFormat, Response, Vector};
use litellm_test_suite::faults::{Fault, FaultProxy};
use litellm_test_suite::spans::SpanCapture;
use litellm_test_suite::tenant::GroupPolicy;
use rust_decimal::prelude::ToPrimitive;
use serde_json::{Value, json};

use super::metrics::{tokens_series, value_of};
use super::rig::{
    Edit, Rig, STUB_COUNT, STUB_EMBED, TOKENS_PER_INPUT, base_of, binding, closed_base, closed_port,
};
use crate::app::admission::e2e::{Setup, policy, rates};
use crate::infra_postgres::billing::monthly;
use crate::support::bounded;

const MODEL: &str = "text-embedding-3-small";

fn caps(max_batch: Option<u32>) -> Capabilities {
    Capabilities {
        native: Default::default(),
        params: ParamMatrix::default(),
        usage_source: Default::default(),
        max_batch,
        tokenizer: None,
        count_tokens_native: false,
        assistant_prefill: false,
    }
}

fn embedding(index: u32, value: f64) -> Embedding {
    Embedding {
        object: "embedding".to_owned(),
        index,
        embedding: Vector::Floats(vec![value]),
        extra: Default::default(),
    }
}

fn answer(data: Vec<Embedding>, prompt: Option<u64>, total: Option<u64>) -> Response {
    Response {
        object: "list".to_owned(),
        data,
        model: "m".to_owned(),
        usage: litellm_protocol::embeddings::Usage {
            prompt_tokens: prompt,
            total_tokens: total,
            extra: Default::default(),
        },
        extra: Default::default(),
    }
}

fn floats(response: &Response) -> Vec<f64> {
    response
        .data
        .iter()
        .flat_map(|e| match &e.embedding {
            Vector::Floats(values) => values.clone(),
            Vector::Base64(_) => Vec::new(),
        })
        .collect()
}

#[test]
fn split_respects_max_batch() {
    assert_eq!(split_embeddings(0, 4), Vec::<Range<usize>>::new());
    assert_eq!(split_embeddings(5, 2), vec![0..2, 2..4, 4..5]);
    assert_eq!(split_embeddings(4, 4), vec![0..4]);
    assert_eq!(split_embeddings(3, 100), vec![0..3]);
    assert_eq!(split_embeddings(3, 1), vec![0..1, 1..2, 2..3]);
    assert_eq!(
        split_embeddings(3, 0),
        vec![0..1, 1..2, 2..3],
        "a batch of zero is read as one"
    );
    assert_eq!(split_embeddings(2048, 1).len(), 2048);
}

#[test]
fn merge_keeps_order_and_sums_usage() {
    let parts = vec![
        (4..5, answer(vec![embedding(0, 40.0)], Some(5), Some(5))),
        (
            0..2,
            answer(
                vec![embedding(0, 0.0), embedding(1, 10.0)],
                Some(7),
                Some(7),
            ),
        ),
        (
            2..4,
            answer(
                vec![embedding(0, 20.0), embedding(1, 30.0)],
                Some(11),
                Some(11),
            ),
        ),
    ];
    let merged = merge_embeddings(parts).unwrap();
    assert_eq!(floats(&merged), vec![0.0, 10.0, 20.0, 30.0, 40.0]);
    assert_eq!(
        merged.data.iter().map(|e| e.index).collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4],
        "indexes are the inputs' positions"
    );
    assert_eq!(merged.usage.prompt_tokens, Some(23));
    assert_eq!(merged.usage.total_tokens, Some(23));
}

#[test]
fn merge_keeps_a_usage_a_part_leaves_out() {
    let merged = merge_embeddings(vec![
        (0..1, answer(vec![embedding(0, 1.0)], Some(2), None)),
        (1..2, answer(vec![embedding(0, 2.0)], None, None)),
    ])
    .unwrap();
    assert_eq!(merged.usage.prompt_tokens, Some(2));
    assert_eq!(merged.usage.total_tokens, None);
}

#[test]
fn merge_refuses_what_does_not_line_up() {
    let one = || answer(vec![embedding(0, 1.0)], Some(1), Some(1));
    assert!(merge_embeddings(Vec::new()).is_none());
    assert!(
        merge_embeddings(vec![(0..2, one())]).is_none(),
        "a part answers fewer inputs than its range holds"
    );
    assert!(
        merge_embeddings(vec![(0..1, one()), (2..3, one())]).is_none(),
        "a gap"
    );
    assert!(
        merge_embeddings(vec![(0..1, one()), (0..1, one())]).is_none(),
        "an overlap"
    );
    assert!(
        merge_embeddings(vec![(1..2, one())]).is_none(),
        "the first range starts past the first input"
    );
}

#[test]
fn base64_float_conversion() {
    let floats_response = answer(
        vec![embedding(0, 1.0), embedding(1, -2.5)],
        Some(1),
        Some(1),
    );
    let base64 = convert_encoding(floats_response.clone(), EncodingFormat::Base64).unwrap();
    let Vector::Base64(text) = &base64.data[0].embedding else {
        panic!("base64 was asked for");
    };
    assert_eq!(text, "AACAPw==", "1.0f32 little endian");
    let back = convert_encoding(base64, EncodingFormat::Float).unwrap();
    assert_eq!(floats(&back), vec![1.0, -2.5]);
    let same = convert_encoding(floats_response, EncodingFormat::Float).unwrap();
    assert_eq!(floats(&same), vec![1.0, -2.5]);
    assert_eq!(back.usage.prompt_tokens, Some(1));
    assert_eq!(back.data[1].index, 1);
}

#[test]
fn float_decoding_reads_a_float32_as_its_shortest_decimal() {
    let encoded = convert_encoding(
        answer(vec![embedding(0, 0.1f32 as f64)], None, None),
        EncodingFormat::Base64,
    )
    .unwrap();
    let decoded = convert_encoding(encoded, EncodingFormat::Float).unwrap();
    assert_eq!(floats(&decoded), vec![0.1]);
}

#[test]
fn an_unreadable_vector_is_refused() {
    let broken = |text: &str| {
        let mut response = answer(vec![embedding(0, 0.0)], None, None);
        response.data[0].embedding = Vector::Base64(text.to_owned());
        response
    };
    assert!(convert_encoding(broken("not base64!"), EncodingFormat::Float).is_none());
    assert!(
        convert_encoding(broken("AAAAAAA="), EncodingFormat::Float).is_none(),
        "five bytes are not whole floats"
    );
    assert!(
        convert_encoding(broken("AACAfw=="), EncodingFormat::Float).is_none(),
        "infinity is not an embedding"
    );
}

#[test]
fn deployment_may_narrow_max_batch_only() {
    let narrow = |batch: u32| DeploymentParams {
        embeddings_max_batch: std::num::NonZeroU32::new(batch),
        ..DeploymentParams::default()
    };
    let batch = |caps: &Capabilities, params: &DeploymentParams| {
        effective_batch(caps, params).map(std::num::NonZeroU32::get)
    };
    assert_eq!(batch(&caps(Some(10)), &narrow(4)), Some(4));
    assert_eq!(
        batch(&caps(Some(10)), &narrow(20)),
        Some(10),
        "a deployment cannot raise the adapter's batch"
    );
    assert_eq!(batch(&caps(Some(10)), &narrow(0)), Some(10));
    assert_eq!(batch(&caps(None), &narrow(5)), Some(5));
    assert_eq!(
        batch(&caps(Some(96)), &DeploymentParams::default()),
        Some(96)
    );
    assert_eq!(batch(&caps(None), &DeploymentParams::default()), None);
    assert_eq!(
        batch(&caps(Some(0)), &DeploymentParams::default()),
        Some(1),
        "an adapter batch of zero is read as one"
    );
}

fn quick() -> GroupPolicy {
    let mut routing = RoutingPolicy::default();
    routing.retry.base_ms = 1;
    routing.retry.max_ms = 1;
    GroupPolicy {
        routing,
        ..GroupPolicy::default()
    }
}

fn limited(
    inputs: u32,
    concurrency: usize,
) -> impl FnOnce(&mut litellm_app::inference::InferenceConfig) {
    move |cfg| {
        cfg.embeddings_max_inputs = inputs;
        cfg.part_concurrency = std::num::NonZeroUsize::new(concurrency).unwrap();
    }
}

async fn open(case: &str, setup: Setup, inputs: u32, concurrency: usize) -> Rig {
    Rig::open_tuned(
        case,
        setup,
        false,
        Vec::new(),
        std::time::Duration::from_secs(30),
        limited(inputs, concurrency),
    )
    .await
}

/// A group served by one stub deployment per entry of `params`.
async fn stub_group(rig: &mut Rig, name: &str, params: &[DeploymentParams]) -> ModelGroupId {
    let group = rig.group(name, ModelGroupKind::Exact, quick()).await;
    for params in params {
        rig.deployment_with(group, STUB_EMBED, closed_base(), MODEL, params)
            .await;
    }
    rig.publish().await;
    group
}

fn texts(count: usize) -> Vec<String> {
    (0..count).map(|n| n.to_string()).collect()
}

fn body(model: &str, input: &[String]) -> Value {
    json!({ "model": model, "input": input })
}

async fn embed(
    rig: &Rig,
    body: Value,
) -> (
    RequestId,
    Result<CallResponse<EmbeddingsEndpoint>, AppError>,
) {
    let inbound = rig.inbound(body, &[]);
    let request = inbound.request_id;
    let outcome = rig.pipeline::<EmbeddingsEndpoint>().run(inbound).await;
    (request, outcome)
}

fn complete(
    response: CallResponse<EmbeddingsEndpoint>,
) -> (CallResponse<EmbeddingsEndpoint>, Response) {
    let ResponseBody::Complete(body) = &response.body else {
        panic!("a complete response was expected");
    };
    let body = body.clone();
    (response, body)
}

/// What `tokens` input tokens cost under the catalog row of the priced embeddings model.
fn priced(rig: &Rig, tokens: u64) -> Money {
    let snapshot = rig.stack.running.handle.load();
    let entry = snapshot.catalog.as_deref().unwrap().entry(MODEL).unwrap();
    let version = PriceVersion {
        catalog: snapshot.global.active_catalog.as_ref().unwrap().id,
        overrides: OverridesRevision(0),
    };
    apply(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        &Usage {
            input_uncached: tokens,
            requests: 1,
            ..Usage::default()
        },
        &PricingContext {
            at: jiff::Timestamp::now(),
            explicit_cache: false,
            price_version: version,
        },
    )
    .unwrap()
    .total
}

fn spans(cap: &SpanCapture) -> (usize, usize, usize) {
    (
        cap.closed("billing.admit_txn").len(),
        cap.closed("billing.dispatch_txn").len(),
        cap.closed("billing.settle_txn").len(),
    )
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn fan_out_plan_2048_parts_one_admission() {
    bounded(async {
        let mut rig = open("emb_2048", Setup::default(), 2048, 8).await;
        rig.stub_embed.max_batch.store(1, Ordering::SeqCst);
        stub_group(&mut rig, "embedder", &[DeploymentParams::default()]).await;
        let cap = SpanCapture::install();
        let (request, outcome) = embed(&rig, body("embedder", &texts(2048))).await;
        let (response, merged) = complete(outcome.unwrap());
        assert_eq!(spans(&cap), (1, 1, 1), "one transaction each way");
        let plans = rig.plans.lock().unwrap().clone();
        assert_eq!(plans.len(), 1);
        let ops = &plans[0].ops;
        assert_eq!(ops.len(), 2049, "the root and one operation per part");
        assert!(ops.iter().all(|op| op.key.request_id == request));
        assert_eq!(
            ops.iter().map(|op| op.key.part_index).collect::<Vec<_>>(),
            (0..=2048).collect::<Vec<u32>>()
        );
        assert_eq!(
            ops[0].bound.amount,
            Money::ZERO,
            "the root reserves nothing"
        );
        assert!(ops[1..].iter().all(|op| op.bound.amount > Money::ZERO));
        assert_eq!(rig.stub_embed.calls.load(Ordering::SeqCst), 2048);
        assert_eq!(merged.data.len(), 2048);
        assert_eq!(
            floats(&merged),
            (0..2048).map(f64::from).collect::<Vec<_>>(),
            "the vectors are in input order"
        );
        assert_eq!(
            merged.data.iter().map(|e| e.index).collect::<Vec<_>>(),
            (0..2048).collect::<Vec<u32>>()
        );
        let tokens = TOKENS_PER_INPUT * 2048;
        assert_eq!(merged.usage.prompt_tokens, Some(tokens));
        assert_eq!(response.headers.response_cost, Some(priced(&rig, tokens)));
        assert_eq!(rig.stack.in_state("settled").await, 2049);
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        rig.close().await;
    })
    .await;
}

struct Asks(EventControls);

impl RequestEventControls for Asks {
    fn resolve(&self, _: &Principal, _: &RequestControls) -> EventControls {
        self.0.clone()
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_fanned_out_call_is_admitted_with_what_the_request_asked_of_the_destinations() {
    bounded(async {
        let mut rig = open("emb_fan_controls", Setup::default(), 8, 2).await;
        rig.stub_embed.max_batch.store(1, Ordering::SeqCst);
        stub_group(&mut rig, "embedder", &[DeploymentParams::default()]).await;
        let asked = EventControls {
            no_log: true,
            mask_input: true,
            ..EventControls::default()
        };
        rig.event_controls
            .install(std::sync::Arc::new(Asks(asked.clone())));
        let (_, outcome) = embed(&rig, body("embedder", &texts(3))).await;
        outcome.unwrap();
        let plans = rig.plans.lock().unwrap().clone();
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].ops.len(), 4, "the root and one operation per part");
        assert!(
            plans[0].admit_effects.iter().any(|effect| matches!(
                effect,
                AdmitEffect::StoreEventControls { controls } if *controls == asked
            )),
            "{:?}",
            plans[0].admit_effects
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn embeddings_max_batch_1_is_2_plus_1_txns() {
    bounded(async {
        let mut rig = open("emb_batch_1", Setup::default(), 2048, 8).await;
        stub_group(
            &mut rig,
            "embedder",
            &[DeploymentParams {
                embeddings_max_batch: std::num::NonZeroU32::new(1),
                ..DeploymentParams::default()
            }],
        )
        .await;
        let cap = SpanCapture::install();
        let (request, outcome) = embed(&rig, body("embedder", &texts(3))).await;
        let (_, merged) = complete(outcome.unwrap());
        assert_eq!(spans(&cap), (1, 1, 1));
        assert_eq!(floats(&merged), vec![0.0, 1.0, 2.0]);
        let mut calls = rig.stub_embed.seen.lock().unwrap().clone();
        calls.sort();
        assert_eq!(
            calls,
            vec![
                vec!["0".to_owned()],
                vec!["1".to_owned()],
                vec!["2".to_owned()]
            ],
            "each part carries one input"
        );
        assert_eq!(rig.attempts(request).await, (4, 0));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn batches_follow_the_smallest_batch_of_the_group() {
    bounded(async {
        let mut rig = open("emb_group_min", Setup::default(), 2048, 8).await;
        rig.stub_embed.max_batch.store(4, Ordering::SeqCst);
        stub_group(
            &mut rig,
            "embedder",
            &[
                DeploymentParams::default(),
                DeploymentParams {
                    embeddings_max_batch: std::num::NonZeroU32::new(2),
                    ..DeploymentParams::default()
                },
            ],
        )
        .await;
        let (_, outcome) = embed(&rig, body("embedder", &texts(5))).await;
        let (_, merged) = complete(outcome.unwrap());
        assert_eq!(floats(&merged), vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        let plans = rig.plans.lock().unwrap().clone();
        assert_eq!(plans[0].ops.len(), 4, "the root and three parts of two");
        let mut sizes: Vec<usize> = rig
            .stub_embed
            .seen
            .lock()
            .unwrap()
            .iter()
            .map(Vec::len)
            .collect();
        sizes.sort_unstable();
        assert_eq!(
            sizes,
            vec![1, 2, 2],
            "no deployment is asked for more than the smallest batch"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn inputs_within_one_batch_are_one_plain_call() {
    bounded(async {
        let mut rig = open("emb_plain", Setup::default(), 2048, 8).await;
        rig.stub_embed.max_batch.store(8, Ordering::SeqCst);
        stub_group(&mut rig, "embedder", &[DeploymentParams::default()]).await;
        let (request, outcome) = embed(&rig, body("embedder", &texts(5))).await;
        let (response, merged) = complete(outcome.unwrap());
        assert_eq!(rig.stub_embed.calls.load(Ordering::SeqCst), 1);
        assert_eq!(rig.plans.lock().unwrap()[0].ops.len(), 1);
        assert_eq!(rig.attempts(request).await, (1, 0));
        assert_eq!(
            response.headers.response_cost,
            Some(priced(&rig, TOKENS_PER_INPUT * 5))
        );
        assert_eq!(floats(&merged).len(), 5);
        rig.close().await;
    })
    .await;
}

fn failure(sent: bool) -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Server,
        status: Some(500),
        provider_code: Some("secret-internal-code".to_owned()),
        retry_after: None,
        sent,
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn embeddings_sub_batch_failure_fails_whole_and_bills_successes() {
    bounded(async {
        let mut rig = open("emb_partial", Setup::default(), 2048, 1).await;
        rig.stub_embed.max_batch.store(1, Ordering::SeqCst);
        stub_group(
            &mut rig,
            "embedder",
            &[DeploymentParams::default(), DeploymentParams::default()],
        )
        .await;
        *rig.stub_embed.fail_on.lock().unwrap() = Some(("1".to_owned(), failure(true)));
        let (request, outcome) = embed(&rig, body("embedder", &texts(4))).await;
        assert!(
            matches!(&outcome, Err(AppError::Upstream(e)) if e.class == UpstreamErrorClass::Server),
            "{outcome:?}"
        );
        assert_eq!(
            rig.stub_embed.calls.load(Ordering::SeqCst),
            2,
            "no part is started once one has failed"
        );
        assert_eq!(
            rig.attempts(request).await,
            (5, 0),
            "a failure after a success is not tried again, which would bill the success twice"
        );
        let settled = rig.settled.lock().unwrap().clone();
        assert_eq!(
            settled.len(),
            5,
            "every operation of the attempt is settled"
        );
        let paid: Vec<_> = settled
            .iter()
            .filter(|item| item.cost.total > Money::ZERO)
            .collect();
        assert_eq!(paid.len(), 1, "only the part that succeeded is billed");
        assert_eq!(paid[0].cost.total, priced(&rig, TOKENS_PER_INPUT));
        assert_eq!(
            settled
                .iter()
                .filter(|item| matches!(item.event, BillingEvent::SettleNotInvoked))
                .count(),
            3,
            "the root and the two parts never started settle as not invoked"
        );
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        assert_eq!(
            rig.stack.in_state("uncertain").await,
            1,
            "the part that failed after the send cannot prove it was not billed"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_error_body_names_nothing_the_upstream_said() {
    bounded(async {
        let mut rig = open("emb_error", Setup::default(), 2048, 1).await;
        rig.stub_embed.max_batch.store(1, Ordering::SeqCst);
        stub_group(&mut rig, "embedder", &[DeploymentParams::default()]).await;
        *rig.stub_embed.fail_on.lock().unwrap() = Some(("1".to_owned(), failure(true)));
        let (_, outcome) = embed(&rig, body("embedder", &texts(2))).await;
        let rendered = litellm_api_http::error::render(
            &outcome.unwrap_err(),
            litellm_api_http::error::ErrorProtocol::OpenAi,
        );
        let text = String::from_utf8_lossy(&rendered.2).to_lowercase();
        assert!(!text.contains("secret-internal-code"), "{text}");
        assert!(!text.contains("stubembed"), "{text}");
        assert!(!text.contains("127.0.0.1"), "{text}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_failed_attempt_without_a_success_is_tried_on_another_deployment() {
    bounded(async {
        let mut rig = open("emb_retry", Setup::default(), 2048, 8).await;
        rig.stub_embed.max_batch.store(1, Ordering::SeqCst);
        stub_group(
            &mut rig,
            "embedder",
            &[DeploymentParams::default(), DeploymentParams::default()],
        )
        .await;
        *rig.stub_embed.fail_on.lock().unwrap() = Some(("0".to_owned(), failure(true)));
        let (request, outcome) =
            embed(&rig, body("embedder", &["0".to_owned(), "0".to_owned()])).await;
        assert!(matches!(outcome, Err(AppError::Upstream(_))), "{outcome:?}");
        assert_eq!(
            rig.attempts(request).await,
            (6, 1),
            "two attempts, each its own root and two parts"
        );
        assert!(
            rig.settled
                .lock()
                .unwrap()
                .iter()
                .all(|item| item.cost.total == Money::ZERO),
            "nothing succeeded, so nothing is billed"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_part_that_answers_short_fails_the_call_but_bills_its_usage() {
    bounded(async {
        let mut rig = open("emb_short", Setup::default(), 2048, 8).await;
        rig.stub_embed.max_batch.store(1, Ordering::SeqCst);
        rig.stub_embed.short.store(true, Ordering::SeqCst);
        stub_group(&mut rig, "embedder", &[DeploymentParams::default()]).await;
        let (_, outcome) = embed(&rig, body("embedder", &texts(2))).await;
        assert!(matches!(outcome, Err(AppError::Upstream(_))), "{outcome:?}");
        let settled = rig.settled.lock().unwrap().clone();
        assert_eq!(
            settled
                .iter()
                .filter(|item| item.cost.total == priced(&rig, TOKENS_PER_INPUT))
                .count(),
            2,
            "the upstream billed both parts"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_encoding_the_client_asked_for_is_what_it_gets() {
    bounded(async {
        let mut rig = open("emb_encoding", Setup::default(), 2048, 8).await;
        stub_group(&mut rig, "embedder", &[DeploymentParams::default()]).await;
        let asked = |format: &str| {
            json!({ "model": "embedder", "input": ["7"], "encoding_format": format })
        };
        let (_, outcome) = embed(&rig, asked("base64")).await;
        let (_, merged) = complete(outcome.unwrap());
        assert!(
            matches!(&merged.data[0].embedding, Vector::Base64(text) if text == "AADgQA=="),
            "7.0f32 as base64, converted from the floats the upstream sent"
        );
        rig.stub_embed.base64.store(true, Ordering::SeqCst);
        let (_, outcome) = embed(&rig, asked("float")).await;
        let (_, merged) = complete(outcome.unwrap());
        assert_eq!(floats(&merged), vec![7.0], "converted from the base64 the upstream sent");
        let (_, outcome) = embed(&rig, json!({ "model": "embedder", "input": ["7"] })).await;
        let (_, merged) = complete(outcome.unwrap());
        assert_eq!(floats(&merged), vec![7.0], "float is the default");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn inputs_beyond_the_limit_are_refused_before_admission() {
    bounded(async {
        let mut rig = open("emb_limit", Setup::default(), 3, 8).await;
        rig.stub_embed.max_batch.store(1, Ordering::SeqCst);
        stub_group(&mut rig, "embedder", &[DeploymentParams::default()]).await;
        for refused in [texts(4), Vec::new()] {
            let (_, outcome) = embed(&rig, body("embedder", &refused)).await;
            assert!(
                matches!(outcome, Err(AppError::InvalidRequest { .. })),
                "{outcome:?}"
            );
        }
        let tokens = embed(
            &rig,
            json!({ "model": "embedder", "input": [[1, 2], [3], [4], [5]] }),
        )
        .await;
        assert!(matches!(tokens.1, Err(AppError::InvalidRequest { .. })));
        assert_eq!(rig.stack.operations().await, 0, "nothing was admitted");
        assert!(rig.plans.lock().unwrap().is_empty());
        assert_eq!(rig.stub_embed.calls.load(Ordering::SeqCst), 0);
        let (_, outcome) = embed(&rig, body("embedder", &texts(3))).await;
        assert!(outcome.is_ok(), "the limit itself is accepted: {outcome:?}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn key_models_gate_embeddings_like_every_other_path() {
    bounded(async {
        let mut rig = open(
            "emb_allowed",
            Setup {
                key_models: vec!["somewhere-else".to_owned()],
                ..Setup::default()
            },
            2048,
            8,
        )
        .await;
        stub_group(&mut rig, "embedder", &[DeploymentParams::default()]).await;
        let (_, outcome) = embed(&rig, body("embedder", &texts(2))).await;
        assert!(
            matches!(
                outcome,
                Err(AppError::ModelNotFound | AppError::Admission(_))
            ),
            "{outcome:?}"
        );
        assert_eq!(rig.stub_embed.calls.load(Ordering::SeqCst), 0);
        assert_eq!(rig.stack.operations().await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn another_organizations_private_group_is_not_found() {
    bounded(async {
        let mut rig = open("emb_private", Setup::default(), 2048, 8).await;
        let other = rig.other_org().await;
        let group = rig.private_group(other, "theirs").await;
        rig.deployment(group, STUB_EMBED, super::rig::public_base(), MODEL)
            .await;
        rig.bump_org(other).await;
        rig.publish().await;
        let (_, outcome) = embed(&rig, body("theirs", &texts(1))).await;
        assert!(
            matches!(outcome, Err(AppError::ModelNotFound)),
            "{outcome:?}"
        );
        assert_eq!(rig.stub_embed.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

async fn recorder() -> FaultProxy {
    FaultProxy::start(
        format!("127.0.0.1:{}", closed_port()).parse().unwrap(),
        Fault::CaptureThenReset,
    )
    .await
    .unwrap()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn byok_follows_the_same_rules_as_chat() {
    bounded(async {
        let mut rig = open("emb_byok", Setup::default(), 2048, 8).await;
        let plain = rig.group("plain", ModelGroupKind::Exact, quick()).await;
        let plain_proxy = recorder().await;
        rig.deployment(
            plain,
            "mistral",
            base_of(plain_proxy.addr()),
            "mistral-embed",
        )
        .await;
        let open_group = rig.group("open", ModelGroupKind::Exact, quick()).await;
        let open_proxy = recorder().await;
        rig.deployment_with(
            open_group,
            "mistral",
            base_of(open_proxy.addr()),
            "mistral-embed",
            &DeploymentParams {
                clientside_credentials: Some(ClientCredentials {
                    mode: ClientCredentialsMode::ApiKey,
                    allowed_origins: Vec::new(),
                }),
                ..DeploymentParams::default()
            },
        )
        .await;
        rig.publish().await;
        let with = |model: &str| {
            json!({ "model": model, "input": ["hello"],
                    "litellm": {"credentials": {"api_key": "caller-own-key"}, "num_retries": 0} })
        };
        let (_, denied) = embed(&rig, with("open")).await;
        assert!(
            matches!(
                denied,
                Err(AppError::Control(ControlError::NotPermitted { .. }))
            ),
            "{denied:?}"
        );
        rig.caps.0.lock().unwrap().insert(Capability::ByokRequest);
        let (_, not_opted_in) = embed(&rig, with("plain")).await;
        assert!(
            matches!(not_opted_in, Err(AppError::InvalidRequest { .. })),
            "{not_opted_in:?}"
        );
        assert!(plain_proxy.captured_requests().is_empty());
        let (_, sent) = embed(&rig, with("open")).await;
        assert!(matches!(sent, Err(AppError::Upstream(_))), "{sent:?}");
        let captured = String::from_utf8_lossy(&open_proxy.captured_requests()[0]).to_lowercase();
        assert!(captured.contains("bearer caller-own-key"), "{captured}");
        assert!(captured.contains("post /v1/embeddings"), "{captured}");
        assert!(
            !captured.contains("upstream-test-key"),
            "the platform credential is not used"
        );
        assert!(
            !captured.contains("\"litellm\""),
            "the controls never reach the upstream: {captured}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_mock_settles_the_root_and_releases_every_part() {
    bounded(async {
        let mut rig = open("emb_mock", Setup::default(), 2048, 8).await;
        rig.caps.0.lock().unwrap().insert(Capability::Mock);
        rig.stub_embed.max_batch.store(1, Ordering::SeqCst);
        stub_group(&mut rig, "embedder", &[DeploymentParams::default()]).await;
        let (request, outcome) = embed(
            &rig,
            json!({ "model": "embedder", "input": texts(3), "litellm": {"mock": {"response": "x"}} }),
        )
        .await;
        let (response, mocked) = complete(outcome.unwrap());
        assert_eq!(
            mocked.data.iter().map(|e| e.index).collect::<Vec<_>>(),
            vec![0, 1, 2],
            "one zero vector for each input"
        );
        assert_eq!(floats(&mocked), vec![0.0; 3]);
        assert_eq!(response.headers.response_cost, Some(Money::ZERO));
        assert_eq!(rig.stub_embed.calls.load(Ordering::SeqCst), 0);
        assert_eq!(rig.attempts(request).await, (4, 0));
        assert_eq!(rig.stack.in_state("settled").await, 1);
        assert_eq!(rig.stack.in_state("cancelled").await, 3, "the parts never ran");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_cache_hit_settles_the_root_and_releases_every_part() {
    bounded(async {
        let mut rig = open("emb_cache", Setup::default(), 2048, 8).await;
        rig.stub_embed.max_batch.store(1, Ordering::SeqCst);
        stub_group(&mut rig, "embedder", &[DeploymentParams::default()]).await;
        let (_, first) = embed(&rig, body("embedder", &texts(3))).await;
        let (_, first) = complete(first.unwrap());
        rig.cache_reuse.store(true, Ordering::SeqCst);
        let (request, second) = embed(&rig, body("embedder", &texts(3))).await;
        let (response, second) = complete(second.unwrap());
        assert_eq!(floats(&second), floats(&first));
        assert_eq!(response.headers.response_cost, Some(Money::ZERO));
        assert_eq!(
            rig.stub_embed.calls.load(Ordering::SeqCst),
            3,
            "the hit made no upstream call"
        );
        assert_eq!(rig.attempts(request).await, (4, 0));
        assert_eq!(rig.stack.in_state("cancelled").await, 3);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_token_limit_counts_the_whole_request_once() {
    bounded(async {
        let mut rig = open(
            "emb_tpm",
            Setup {
                team_policy: Some(policy(None, Some(rates(Some(100), Some(1_000_000), None)))),
                ..Setup::default()
            },
            2048,
            8,
        )
        .await;
        rig.stub_embed.max_batch.store(1, Ordering::SeqCst);
        stub_group(&mut rig, "embedder", &[DeploymentParams::default()]).await;
        let (_, outcome) = embed(&rig, body("embedder", &texts(6))).await;
        assert!(outcome.is_ok(), "{outcome:?}");
        let scope = rig.stack.team_scope();
        let (requests, _, _) = rig.stack.counters(&scope).await;
        assert_eq!(requests, 1, "six parts are one request in the rate limit");
        rig.close().await;
    })
    .await;
}

async fn plugged(case: &str, edit: Edit) -> Rig {
    let mut rig = Rig::open_tuned(
        case,
        Setup::default(),
        false,
        vec![binding(edit)],
        std::time::Duration::from_secs(30),
        limited(2048, 8),
    )
    .await;
    rig.stub_embed.max_batch.store(1, Ordering::SeqCst);
    stub_group(&mut rig, "embedder", &[DeploymentParams::default()]).await;
    rig
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_plugin_that_rejects_still_bills_the_parts_that_ran() {
    bounded(async {
        let rig = plugged("emb_plugin_reject", Edit::RejectDuring).await;
        let (_, outcome) = embed(&rig, body("embedder", &texts(2))).await;
        assert!(matches!(outcome, Err(AppError::Plugin(_))), "{outcome:?}");
        let settled = rig.settled.lock().unwrap().clone();
        assert_eq!(
            settled
                .iter()
                .filter(|item| item.cost.total == priced(&rig, TOKENS_PER_INPUT))
                .count(),
            2,
            "the upstream answered both parts before the verdict, and both are billed"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_plugin_that_stops_the_upstream_leaves_the_parts_unknown() {
    bounded(async {
        let rig = plugged("emb_plugin_stop", Edit::RejectDuring).await;
        rig.stub_embed.delay_ms.store(5_000, Ordering::SeqCst);
        let (_, outcome) = embed(&rig, body("embedder", &texts(2))).await;
        assert!(matches!(outcome, Err(AppError::Plugin(_))), "{outcome:?}");
        assert_eq!(
            rig.stack.in_state("uncertain").await,
            2,
            "a call the plugin stopped cannot prove it was not billed"
        );
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_unpriceable_part_settles_every_operation_as_unknown() {
    bounded(async {
        let mut rig = open("emb_overflow", Setup::default(), 2048, 8).await;
        rig.stub_embed.max_batch.store(1, Ordering::SeqCst);
        rig.stub_embed.overflow.store(true, Ordering::SeqCst);
        stub_group(&mut rig, "embedder", &[DeploymentParams::default()]).await;
        let (_, outcome) = embed(&rig, body("embedder", &texts(2))).await;
        assert!(matches!(outcome, Err(AppError::Internal(_))), "{outcome:?}");
        assert_eq!(
            rig.stack.in_state("uncertain").await,
            3,
            "the root and both parts"
        );
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_client_that_leaves_stops_the_parts_not_yet_started() {
    bounded(async {
        let mut rig = open("emb_client_gone", Setup::default(), 2048, 1).await;
        rig.stub_embed.max_batch.store(1, Ordering::SeqCst);
        stub_group(&mut rig, "embedder", &[DeploymentParams::default()]).await;
        let inbound = rig.inbound(body("embedder", &texts(3)), &[]);
        let gone = inbound.cancel.clone();
        *rig.stub_embed.on_call.lock().unwrap() = Some(Box::new(move || gone.cancel()));
        let outcome = rig.pipeline::<EmbeddingsEndpoint>().run(inbound).await;
        assert!(matches!(outcome, Err(AppError::Cancelled)), "{outcome:?}");
        assert_eq!(rig.stub_embed.calls.load(Ordering::SeqCst), 1);
        let settled = rig.settled.lock().unwrap().clone();
        assert_eq!(
            settled
                .iter()
                .filter(|item| item.cost.total > Money::ZERO)
                .count(),
            1,
            "the part that ran is billed"
        );
        assert_eq!(
            settled
                .iter()
                .filter(|item| matches!(item.event, BillingEvent::SettleNotInvoked))
                .count(),
            3,
            "the root and the two parts never started"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn fan_out_calls_are_never_hedged() {
    bounded(async {
        let mut rig = open("emb_hedge", Setup::default(), 2048, 8).await;
        rig.stub_embed.max_batch.store(1, Ordering::SeqCst);
        rig.stub_embed.delay_ms.store(300, Ordering::SeqCst);
        let routing = RoutingPolicy {
            fastest_response: Some(litellm_domain::router::policy::Hedge {
                max_parallel: 2,
                hedge_delay_ms: 1,
            }),
            ..RoutingPolicy::default()
        };
        let group = rig
            .group(
                "embedder",
                ModelGroupKind::Exact,
                GroupPolicy {
                    routing,
                    ..GroupPolicy::default()
                },
            )
            .await;
        for _ in 0..2 {
            rig.deployment(group, STUB_EMBED, closed_base(), MODEL)
                .await;
        }
        rig.publish().await;
        let (request, outcome) = embed(&rig, body("embedder", &texts(2))).await;
        assert!(outcome.is_ok(), "{outcome:?}");
        assert_eq!(
            rig.attempts(request).await,
            (3, 0),
            "one attempt, not two racing"
        );
        assert_eq!(rig.stub_embed.calls.load(Ordering::SeqCst), 2);
        rig.close().await;
    })
    .await;
}

#[test]
fn merge_refuses_indexes_that_are_not_the_parts_positions() {
    let numbered = |indexes: &[u32]| {
        answer(
            indexes.iter().map(|index| embedding(*index, 0.0)).collect(),
            Some(1),
            Some(1),
        )
    };
    assert!(merge_embeddings(vec![(0..2, numbered(&[0, 1]))]).is_some());
    for wrong in [&[1, 0][..], &[0, 0], &[0, 2], &[1, 2]] {
        assert!(
            merge_embeddings(vec![(0..2, numbered(wrong))]).is_none(),
            "{wrong:?}"
        );
    }
    let second = merge_embeddings(vec![(0..1, numbered(&[0])), (1..3, numbered(&[0, 1]))]).unwrap();
    assert_eq!(
        second.data.iter().map(|e| e.index).collect::<Vec<_>>(),
        vec![0, 1, 2],
        "a later part's own indexes start at zero and are moved to its position"
    );
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_part_that_numbers_its_embeddings_wrongly_fails_the_call_but_bills_its_usage() {
    bounded(async {
        let mut rig = open("emb_index", Setup::default(), 2048, 8).await;
        rig.stub_embed.max_batch.store(3, Ordering::SeqCst);
        stub_group(&mut rig, "embedder", &[DeploymentParams::default()]).await;
        let (_, ok) = embed(&rig, body("embedder", &texts(6))).await;
        assert!(ok.is_ok(), "{ok:?}");
        for (mode, case) in [(1, "reversed"), (2, "repeated"), (3, "one missing and one repeated")] {
            rig.stub_embed.index_mode.store(mode, Ordering::SeqCst);
            rig.settled.lock().unwrap().clear();
            let (request, outcome) = embed(&rig, body("embedder", &texts(6))).await;
            assert!(
                matches!(&outcome, Err(AppError::Upstream(e)) if e.class == UpstreamErrorClass::Server),
                "{case}: {outcome:?}"
            );
            assert_eq!(
                rig.attempts(request).await,
                (3, 0),
                "{case}: a malformed answer is not tried again"
            );
            let paid = rig
                .settled
                .lock()
                .unwrap()
                .iter()
                .filter(|item| item.cost.total == priced(&rig, TOKENS_PER_INPUT * 3))
                .count();
            assert_eq!(paid, 2, "{case}: both parts are billed");
        }
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_deployment_that_does_not_embed_does_not_set_the_batch() {
    bounded(async {
        let mut rig = open("emb_non_native", Setup::default(), 2048, 8).await;
        rig.stub_count.max_batch.store(1, Ordering::SeqCst);
        let group = rig.group("embedder", ModelGroupKind::Exact, quick()).await;
        rig.deployment(group, STUB_EMBED, closed_base(), MODEL)
            .await;
        rig.deployment(group, STUB_COUNT, closed_base(), "claude-x")
            .await;
        rig.publish().await;
        let (request, outcome) = embed(&rig, body("embedder", &texts(3))).await;
        assert!(outcome.is_ok(), "{outcome:?}");
        assert_eq!(rig.stub_embed.calls.load(Ordering::SeqCst), 1);
        assert_eq!(rig.attempts(request).await, (1, 0));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_part_that_cannot_be_bounded_is_refused_under_a_hard_budget() {
    bounded(async {
        let mut rig = open(
            "emb_unbounded",
            Setup {
                team_policy: Some(policy(Some(monthly("1000.00")), None)),
                ..Setup::default()
            },
            2048,
            8,
        )
        .await;
        rig.stub_embed.max_batch.store(1, Ordering::SeqCst);
        rig.stub_embed.unboundable.store(true, Ordering::SeqCst);
        stub_group(&mut rig, "embedder", &[DeploymentParams::default()]).await;
        let (_, outcome) = embed(&rig, body("embedder", &texts(2))).await;
        assert!(
            matches!(
                outcome,
                Err(AppError::Admission(
                    litellm_app::admission::AdmissionFailure::Unboundable(_)
                ))
            ),
            "{outcome:?}"
        );
        assert_eq!(rig.stub_embed.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_estimated_part_makes_the_calls_usage_estimated() {
    bounded(async {
        let mut rig = open("emb_estimated", Setup::default(), 2048, 8).await;
        rig.stub_embed.max_batch.store(1, Ordering::SeqCst);
        stub_group(&mut rig, "embedder", &[DeploymentParams::default()]).await;
        let source = |rig: &Rig| {
            rig.cache_slot
                .lock()
                .unwrap()
                .as_ref()
                .map(|entry| entry.usage.usage_source)
        };
        let (_, outcome) = embed(&rig, body("embedder", &texts(3))).await;
        assert!(outcome.is_ok());
        assert_eq!(
            source(&rig),
            Some(litellm_domain::usage::UsageSource::Upstream)
        );
        for marker in ["0", "2"] {
            *rig.stub_embed.estimated_on.lock().unwrap() = Some(marker.to_owned());
            let (_, outcome) = embed(&rig, body("embedder", &texts(3))).await;
            assert!(outcome.is_ok());
            assert_eq!(
                source(&rig),
                Some(litellm_domain::usage::UsageSource::Estimated),
                "part {marker}"
            );
        }
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_fan_out_is_one_request_and_its_root_operation_is_not_counted() {
    bounded(async {
        let mut rig = open("emb_metrics", Setup::default(), 2048, 8).await;
        stub_group(
            &mut rig,
            "embedder",
            &[DeploymentParams {
                embeddings_max_batch: std::num::NonZeroU32::new(1),
                ..DeploymentParams::default()
            }],
        )
        .await;
        let (request, outcome) = embed(&rig, body("embedder", &texts(3))).await;
        outcome.unwrap();
        assert_eq!(
            rig.attempts(request).await,
            (4, 0),
            "the root and three parts are operations"
        );
        let text = rig.metrics.render();
        let group = format!(
            r#"model_group="embedder",org="global",protocol="embeddings",provider="{STUB_EMBED}""#
        );
        assert_eq!(
            value_of(
                &text,
                &format!("litellm_requests_total{{{group},status_class=\"2xx\"}}")
            ),
            1.0,
            "{text}"
        );
        assert_eq!(
            value_of(
                &text,
                &tokens_series("input", "embedder", "embeddings", STUB_EMBED)
            ),
            (3 * TOKENS_PER_INPUT).to_f64().unwrap(),
            "{text}"
        );
        let series =
            format!(r#"{{model_group="embedder",protocol="embeddings",provider="{STUB_EMBED}"}}"#);
        assert_eq!(
            value_of(
                &text,
                &format!("litellm_request_duration_seconds_count{series}")
            ),
            1.0,
            "{text}"
        );
        assert_eq!(
            value_of(
                &text,
                &format!("litellm_upstream_duration_seconds_count{series}")
            ),
            1.0,
            "{text}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_failed_fan_out_still_counts_the_parts_it_billed() {
    bounded(async {
        let mut rig = open("emb_metrics_partial", Setup::default(), 2048, 1).await;
        rig.stub_embed.max_batch.store(1, Ordering::SeqCst);
        stub_group(&mut rig, "embedder", &[DeploymentParams::default()]).await;
        let mut gateway_error = failure(true);
        gateway_error.status = Some(502);
        *rig.stub_embed.fail_on.lock().unwrap() = Some(("2".to_owned(), gateway_error));
        let (_, outcome) = embed(&rig, body("embedder", &texts(3))).await;
        assert!(
            matches!(&outcome, Err(AppError::Upstream(_))),
            "{outcome:?}"
        );
        let text = rig.metrics.render();
        let group = r#"model_group="embedder",org="global",protocol="embeddings",provider="none""#;
        assert_eq!(
            value_of(
                &text,
                &format!("litellm_requests_total{{{group},status_class=\"5xx\"}}")
            ),
            1.0,
            "{text}"
        );
        assert_eq!(
            value_of(
                &text,
                &tokens_series("input", "embedder", "embeddings", "none")
            ),
            (2 * TOKENS_PER_INPUT).to_f64().unwrap(),
            "the two parts that succeeded were billed: {text}"
        );
        let billed = priced(&rig, 2 * TOKENS_PER_INPUT)
            .amount()
            .to_f64()
            .unwrap();
        assert!(billed > 0.0);
        let spend = value_of(
            &text,
            r#"litellm_spend_total{model_group="embedder",protocol="embeddings",provider="none"}"#,
        );
        assert!(
            (spend - billed).abs() <= 1e-9 * billed,
            "spend {spend} against billed {billed}: {text}"
        );
        rig.close().await;
    })
    .await;
}
