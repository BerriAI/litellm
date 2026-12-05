//! The P4 SDK contracts that need a real provider (plan P4 Task 28, E-LIVE-1): file upload and
//! batch creation through the official SDK, a Realtime session through the SDK class (wss) with a
//! real upstream, and the Responses lifecycle. The gateway side of each flow is a process case in
//! `e2e::p4_exit` against local protocol peers; what only a real provider proves (its bytes, the
//! SDK class over TLS) stays live debt in `docs/parity/live_debts.toml` (group G16). Without the
//! variables the cases skip; with them the provider run is not written, so `local` records a skip
//! and `release` and `record` fail: a skip is never counted as a pass.

use litellm_test_suite::live;

const FILES_BATCHES: &str = "e2e::p4_sdk_live::files_batches_create_roundtrip";
const REALTIME: &str = "e2e::p4_sdk_live::realtime_session_turn";
const RESPONSES: &str = "e2e::p4_sdk_live::responses_lifecycle";
/// The `skipped.tsv` reason once the variables are present (live register section 25).
const PROVIDER_RUN: &str = "the live provider run (live register section 25)";

/// Records the unwritten provider run: a skip in `local`, an error in `release` and `record`.
fn provider_run_pending(test: &str) {
    let ran = live::evaluate(
        live::mode().unwrap(),
        test,
        &[PROVIDER_RUN],
        live::skip_log().unwrap(),
    )
    .unwrap();
    assert!(!ran, "{test}: a missing dependency never evaluates as run");
}

#[tokio::test]
async fn files_batches_create_roundtrip() {
    let Some(env) = live::require(
        FILES_BATCHES,
        &[
            "LITELLM_TEST_OPENAI_API_KEY",
            "LITELLM_TEST_OPENAI_BATCH_MODEL",
        ],
    )
    .unwrap() else {
        return;
    };
    assert!(env.contains_key("LITELLM_TEST_OPENAI_API_KEY"));
    provider_run_pending(FILES_BATCHES);
}

#[tokio::test]
async fn realtime_session_turn() {
    let Some(env) = live::require(
        REALTIME,
        &[
            "LITELLM_TEST_OPENAI_API_KEY",
            "LITELLM_TEST_OPENAI_REALTIME_MODEL",
        ],
    )
    .unwrap() else {
        return;
    };
    assert!(env.contains_key("LITELLM_TEST_OPENAI_API_KEY"));
    provider_run_pending(REALTIME);
}

#[tokio::test]
async fn responses_lifecycle() {
    let Some(env) = live::require(
        RESPONSES,
        &[
            "LITELLM_TEST_OPENAI_API_KEY",
            "LITELLM_TEST_OPENAI_RESPONSES_MODEL",
        ],
    )
    .unwrap() else {
        return;
    };
    assert!(env.contains_key("LITELLM_TEST_OPENAI_API_KEY"));
    provider_run_pending(RESPONSES);
}
