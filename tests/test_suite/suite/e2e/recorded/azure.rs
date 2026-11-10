//! `e2e::recorded::azure::*`: the recorded cells of the Azure OpenAI adapter (adr_010 section 2).
//! Without recordings they skip (`local`) or fail (`release`, `record`), registered in
//! `docs/superpowers/live-acceptance-register.md` (G16).

use super::{Family, Mode, Provider, recorded, run_cell};

const AZURE: Provider = Provider::Azure;

#[tokio::test]
async fn chat_non_stream() {
    run_cell(
        "e2e::recorded::azure::chat_non_stream",
        AZURE,
        Family::Chat,
        Mode::NonStream,
    )
    .await;
}

#[tokio::test]
async fn chat_stream() {
    run_cell(
        "e2e::recorded::azure::chat_stream",
        AZURE,
        Family::Chat,
        Mode::Stream,
    )
    .await;
}

#[tokio::test]
async fn resp_non_stream() {
    run_cell(
        "e2e::recorded::azure::resp_non_stream",
        AZURE,
        Family::Resp,
        Mode::NonStream,
    )
    .await;
}

#[tokio::test]
async fn resp_stream() {
    run_cell(
        "e2e::recorded::azure::resp_stream",
        AZURE,
        Family::Resp,
        Mode::Stream,
    )
    .await;
}

#[tokio::test]
async fn tc_non_stream() {
    run_cell(
        "e2e::recorded::azure::tc_non_stream",
        AZURE,
        Family::Tc,
        Mode::NonStream,
    )
    .await;
}

#[tokio::test]
async fn tc_stream() {
    run_cell(
        "e2e::recorded::azure::tc_stream",
        AZURE,
        Family::Tc,
        Mode::Stream,
    )
    .await;
}

#[tokio::test]
async fn emb_non_stream() {
    run_cell(
        "e2e::recorded::azure::emb_non_stream",
        AZURE,
        Family::Emb,
        Mode::NonStream,
    )
    .await;
}

/// The recorded content-filter 400 of the chat cell classifies as a content-policy rejection.
#[tokio::test]
async fn content_filter_sample() {
    let test = "e2e::recorded::azure::content_filter_sample";
    let Some(dirs) = recorded(test, AZURE, Family::Chat, Mode::NonStream) else {
        return;
    };
    let filtered = dirs.iter().any(|dir| {
        litellm_test_suite::replay::Sample::load(dir)
            .map(|s| s.expect.error.and_then(|e| e.code).as_deref() == Some("content_filter"))
            .unwrap_or(false)
    });
    assert!(filtered, "no recorded content_filter sample");
    run_cell(test, AZURE, Family::Chat, Mode::NonStream).await;
}
