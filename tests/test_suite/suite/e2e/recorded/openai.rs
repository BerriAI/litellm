//! `e2e::recorded::openai::*`: the recorded cells of the openai adapter (adr_010 section 2).
//! Without recordings they skip (`local`) or fail (`release`, `record`); the live cases need
//! `LITELLM_TEST_OPENAI_API_KEY` and `LITELLM_TEST_OPENAI_FLEX_MODEL` and are registered in
//! `docs/superpowers/live-acceptance-register.md` (G16).

use std::time::{Duration, Instant};

use litellm_domain::router::Timeouts;
use litellm_domain::usage::ServiceTier;
use litellm_infra_providers_openai::OpenAiAdapter;
use litellm_ports::provider::{Call, ChatProvider, DeploymentView, Outcome};
use litellm_protocol::chat;
use litellm_test_suite::live;
use litellm_util::secret::SecretValue;
use serde_json::json;
use tokio_util::sync::CancellationToken;
use url::Url;

use super::{Family, Mode, Provider, deployment_row, deps, run_cell};

const OPENAI: Provider = Provider::OpenAi;

#[tokio::test]
async fn chat_non_stream() {
    run_cell(
        "e2e::recorded::openai::chat_non_stream",
        OPENAI,
        Family::Chat,
        Mode::NonStream,
    )
    .await;
}

#[tokio::test]
async fn chat_stream() {
    run_cell(
        "e2e::recorded::openai::chat_stream",
        OPENAI,
        Family::Chat,
        Mode::Stream,
    )
    .await;
}

#[tokio::test]
async fn resp_non_stream() {
    run_cell(
        "e2e::recorded::openai::resp_non_stream",
        OPENAI,
        Family::Resp,
        Mode::NonStream,
    )
    .await;
}

#[tokio::test]
async fn resp_stream() {
    run_cell(
        "e2e::recorded::openai::resp_stream",
        OPENAI,
        Family::Resp,
        Mode::Stream,
    )
    .await;
}

#[tokio::test]
async fn tc_non_stream() {
    run_cell(
        "e2e::recorded::openai::tc_non_stream",
        OPENAI,
        Family::Tc,
        Mode::NonStream,
    )
    .await;
}

#[tokio::test]
async fn tc_stream() {
    run_cell(
        "e2e::recorded::openai::tc_stream",
        OPENAI,
        Family::Tc,
        Mode::Stream,
    )
    .await;
}

#[tokio::test]
async fn emb_non_stream() {
    run_cell(
        "e2e::recorded::openai::emb_non_stream",
        OPENAI,
        Family::Emb,
        Mode::NonStream,
    )
    .await;
}

/// The recorded error samples of the chat cell cover a 401, a 400, a 404 and a context-window 400.
#[tokio::test]
async fn error_samples_401_400_404_context() {
    let test = "e2e::recorded::openai::error_samples_401_400_404_context";
    let Some(dirs) = super::recorded(test, OPENAI, Family::Chat, Mode::NonStream) else {
        return;
    };
    let mut seen = std::collections::BTreeSet::new();
    for dir in &dirs {
        let sample = litellm_test_suite::replay::Sample::load(dir).unwrap();
        if sample.expect.status != 200 {
            let code = sample.expect.error.as_ref().and_then(|e| e.code.clone());
            seen.insert((sample.expect.status, code.unwrap_or_default()));
        }
    }
    for wanted in [401, 400, 404] {
        assert!(
            seen.iter().any(|(status, _)| *status == wanted),
            "no recorded {wanted} sample in {seen:?}"
        );
    }
    assert!(
        seen.iter()
            .any(|(_, code)| code == "context_length_exceeded"),
        "no recorded context-window sample in {seen:?}"
    );
    run_cell(test, OPENAI, Family::Chat, Mode::NonStream).await;
}

/// A real flex-tier call: the response reports the tier it billed under and the adapter writes it
/// to the usage, which is what prices the call at the flex rate.
#[tokio::test]
async fn service_tier_flex_priced() {
    let test = "e2e::recorded::openai::service_tier_flex_priced";
    let Some(env) = live::require(
        test,
        &[
            "LITELLM_TEST_OPENAI_API_KEY",
            "LITELLM_TEST_OPENAI_FLEX_MODEL",
        ],
    )
    .unwrap() else {
        return;
    };
    let adapter = OpenAiAdapter::openai(&deps()).unwrap();
    let creds = adapter
        .credentials_for(&SecretValue::new(
            env["LITELLM_TEST_OPENAI_API_KEY"].clone(),
        ))
        .unwrap();
    let model = &env["LITELLM_TEST_OPENAI_FLEX_MODEL"];
    let row = deployment_row(OPENAI, "https://api.openai.com/v1", model);
    let base = Url::parse("https://api.openai.com/v1").unwrap();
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
        "messages": [{"role": "user", "content": "Say ok."}],
        "max_tokens": 64,
        "service_tier": "flex"
    }))
    .unwrap();
    let outcome = adapter
        .chat(Call {
            request,
            deployment: &view,
            credentials: &creds,
            timeouts: Timeouts::default(),
            request_budget: Instant::now() + Duration::from_secs(900),
            cancel: CancellationToken::new(),
            span: &span,
            attempt_index: 0,
            session_id: None,
            client_headers: litellm_ports::provider::ClientHeaders::default(),
        })
        .await
        .unwrap();
    let Outcome::Complete(_, usage) = outcome else {
        panic!("a complete response expected");
    };
    assert_eq!(usage.service_tier, ServiceTier::Flex);
}
