//! `e2e::recorded::cohere::*`: the recorded cells of the cohere adapter (adr_010 section 2, plan
//! Task 38) and its live cases, replayed by the harness of `super::azure_ai`. Without samples or
//! credentials a case skips in `local` mode (recorded in `skipped.tsv`) and fails in `release`
//! and `record` mode (E-LIVE-1). The cases are registered in
//! `docs/superpowers/live-acceptance-register.md` (G16).

use std::sync::Arc;
use std::time::{Duration, Instant};

use litellm_domain::router::Timeouts;
use litellm_infra_providers_native::cohere::{CohereAdapter, CohereDeps, EMBED_MAX_BATCH};
use litellm_ports::provider::{
    Call, ChatProvider, DeploymentView, EmbeddingsProvider, Outcome, Provider,
};
use litellm_protocol::{chat, embeddings};
use litellm_test_suite::live;
use litellm_test_suite::replay::Sample;
use litellm_util::secret::SecretValue;
use serde_json::json;
use tokio_util::sync::CancellationToken;
use url::Url;

use super::azure_ai::{Family, Mode, Target, deployment_row, recorded, run_cell, samples};
use super::deps;

const KEY_VAR: &str = "LITELLM_TEST_COHERE_API_KEY";
const MODEL_VAR: &str = "LITELLM_TEST_COHERE_MODEL";
const EMBED_MODEL_VAR: &str = "LITELLM_TEST_COHERE_EMBED_MODEL";
const API_BASE: &str = "https://api.cohere.com";

macro_rules! cell {
    ($name:ident, $family:expr, $mode:expr) => {
        #[tokio::test]
        async fn $name() {
            run_cell(
                concat!("e2e::recorded::cohere::", stringify!($name)),
                Target::Cohere,
                $family,
                $mode,
            )
            .await;
        }
    };
}

cell!(chat_non_stream, Family::Chat, Mode::NonStream);
cell!(chat_stream, Family::Chat, Mode::Stream);
cell!(emb_non_stream, Family::Emb, Mode::NonStream);

fn adapter() -> CohereAdapter {
    let shared = deps();
    CohereAdapter::new(CohereDeps {
        http: shared.http.clone(),
        global_policy: shared.global_policy.clone(),
        prices: Arc::clone(&shared.prices),
        clock: Arc::clone(&shared.clock),
    })
}

/// A recorded embeddings exchange never carries more than 96 texts: the adapter says so in its
/// capabilities, and the fan-out of a larger client batch splits at that figure.
#[tokio::test]
async fn cohere_embeddings_split_at_96() {
    let test = "e2e::recorded::cohere::cohere_embeddings_split_at_96";
    let Some(dirs) = recorded(test, Target::Cohere, Family::Emb, Mode::NonStream) else {
        return;
    };
    let base = Url::parse(API_BASE).unwrap();
    let row = deployment_row(Target::Cohere, API_BASE, "x");
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    assert_eq!(
        adapter().capabilities(&view).max_batch,
        Some(EMBED_MAX_BATCH)
    );
    for dir in &dirs {
        let sample = Sample::load(dir).unwrap();
        let texts = sample.request["input"].as_array().map_or(1, Vec::len);
        assert!(
            texts <= EMBED_MAX_BATCH as usize,
            "{}: {texts} texts in one recorded call",
            dir.display()
        );
    }
    assert!(!samples(Target::Cohere, Family::Emb, Mode::NonStream).is_empty());
    run_cell(test, Target::Cohere, Family::Emb, Mode::NonStream).await;
}

/// A real RAG chat: the answer carries `url_citation` annotations and the usage is billed units.
#[tokio::test]
async fn live_chat_citations_and_billed_units() {
    let test = "e2e::recorded::cohere::live_chat_citations_and_billed_units";
    let Some(env) = live::require(test, &[KEY_VAR, MODEL_VAR]).unwrap() else {
        return;
    };
    let adapter = adapter();
    let creds = adapter
        .credentials_for(&SecretValue::new(env[KEY_VAR].clone()))
        .unwrap();
    let model = &env[MODEL_VAR];
    let base = Url::parse(API_BASE).unwrap();
    let row = deployment_row(Target::Cohere, API_BASE, "x");
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let span = tracing::Span::none();
    let request: chat::Request = serde_json::from_value(json!({
        "model": model,
        "max_tokens": 200,
        "messages": [{"role": "user", "content": "How long is the Great Barrier Reef?"}],
        "documents": [{"id": "reef", "data": {"title": "Reef facts", "text": "The Great Barrier Reef is 2,300 kilometres long."}}]
    }))
    .unwrap();
    let outcome = adapter
        .chat(Call {
            request,
            deployment: &view,
            credentials: &creds,
            timeouts: Timeouts::default(),
            request_budget: Instant::now() + Duration::from_secs(120),
            cancel: CancellationToken::new(),
            span: &span,
            attempt_index: 0,
            session_id: None,
            client_headers: litellm_ports::provider::ClientHeaders::default(),
        })
        .await
        .unwrap();
    let Outcome::Complete(response, usage) = outcome else {
        panic!("a complete response expected");
    };
    assert!(
        response.choices[0]
            .message
            .extra
            .contains_key("annotations")
    );
    assert!(usage.input_uncached > 0 && usage.output_text > 0);
}

/// A real embed call at the limit: 96 texts are answered with 96 vectors.
#[tokio::test]
async fn live_embeddings_at_the_limit() {
    let test = "e2e::recorded::cohere::live_embeddings_at_the_limit";
    let Some(env) = live::require(test, &[KEY_VAR, EMBED_MODEL_VAR]).unwrap() else {
        return;
    };
    let adapter = adapter();
    let creds = adapter
        .credentials_for(&SecretValue::new(env[KEY_VAR].clone()))
        .unwrap();
    let model = &env[EMBED_MODEL_VAR];
    let base = Url::parse(API_BASE).unwrap();
    let row = deployment_row(Target::Cohere, API_BASE, "x");
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let span = tracing::Span::none();
    let request: embeddings::Request = serde_json::from_value(
        json!({"model": model, "input": vec!["hello"; EMBED_MAX_BATCH as usize]}),
    )
    .unwrap();
    let (response, usage) = adapter
        .embed(Call {
            request,
            deployment: &view,
            credentials: &creds,
            timeouts: Timeouts::default(),
            request_budget: Instant::now() + Duration::from_secs(120),
            cancel: CancellationToken::new(),
            span: &span,
            attempt_index: 0,
            session_id: None,
            client_headers: litellm_ports::provider::ClientHeaders::default(),
        })
        .await
        .unwrap();
    assert_eq!(response.data.len(), EMBED_MAX_BATCH as usize);
    assert!(usage.input_uncached > 0);
}
