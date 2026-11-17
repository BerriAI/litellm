//! `e2e::recorded::gemini::*`: the recorded cells of the gemini adapter (Google AI Studio,
//! adr_010 section 2, plan Task 37) and its live cases (`LITELLM_TEST_GEMINI_API_KEY`,
//! `LITELLM_TEST_GEMINI_CHAT_MODEL`, `LITELLM_TEST_GEMINI_EMBEDDINGS_MODEL`). The runner is the
//! one of `e2e::recorded::vertex`; the cells read `fixtures/replay/gemini/<family>/<mode>/`. With
//! no sample or credential a case skips in `local` mode (recorded in `skipped.tsv`) and fails in
//! `release` and `record` mode (E-LIVE-1). Registered in
//! `docs/superpowers/live-acceptance-register.md`.
//!
//! The record plan also lists a `gemini` `ct` cell. The adapter has no `CountTokensProvider`
//! (design §7.3.8: Gemini's countTokens is not documented as free, so it is not
//! `count_tokens_native`), so `ct_non_stream` pins that capability and the cell has no adapter to
//! replay through.

use litellm_ports::provider::{DeploymentView, Provider};

use super::vertex::{Family, Mode, Which, run_cell, run_grounding};

const GEMINI: Which = Which::Gemini;

macro_rules! cell {
    ($name:ident, $family:expr, $mode:expr) => {
        #[tokio::test]
        async fn $name() {
            run_cell(
                concat!("e2e::recorded::gemini::", stringify!($name)),
                GEMINI,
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

#[tokio::test]
async fn grounding_server_tool_counted() {
    run_grounding(
        "e2e::recorded::gemini::grounding_server_tool_counted",
        GEMINI,
    )
    .await;
}

#[test]
fn ct_non_stream() {
    let adapter =
        litellm_infra_providers_google::gemini::GeminiAdapter::new(super::vertex::replay_deps());
    let ports = adapter.clone().ports();
    assert!(ports.count_tokens.is_none());
    let row = super::vertex::replay_row(GEMINI, "http://127.0.0.1:1", "gemini-2.5-flash");
    let base = url::Url::parse("http://127.0.0.1:1").unwrap();
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    assert!(!adapter.capabilities(&view).count_tokens_native);
}

#[tokio::test]
async fn chat_live() {
    super::vertex::live_chat("e2e::recorded::gemini::chat_live", GEMINI).await;
}

#[tokio::test]
async fn embeddings_live() {
    super::vertex::live_embeddings("e2e::recorded::gemini::embeddings_live", GEMINI).await;
}

#[tokio::test]
async fn grounding_live() {
    super::vertex::live_grounding("e2e::recorded::gemini::grounding_live", GEMINI).await;
}

#[tokio::test]
async fn thought_signature_live() {
    super::vertex::live_thought_signature("e2e::recorded::gemini::thought_signature_live", GEMINI)
        .await;
}
