//! The P4 SDK contracts that need a real provider (plan P4 Task 28, E-LIVE-1): file upload and
//! batch creation through the official SDK, and a Realtime session with an upstream. Without the
//! variables the cases are skipped and recorded in `skipped.tsv`; the acceptance rows stay
//! "implementing" until they run.

use litellm_test_suite::live;

const FILES_BATCHES: &str = "e2e::p4_sdk_live::files_batches_create_roundtrip";
const REALTIME: &str = "e2e::p4_sdk_live::realtime_session_turn";
const RESPONSES: &str = "e2e::p4_sdk_live::responses_lifecycle";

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
    panic!(
        "{FILES_BATCHES}: the SDK upload, batch create and poll against a provider is not written yet"
    );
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
    panic!("{REALTIME}: the SDK Realtime turn against a provider is not written yet");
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
    panic!(
        "{RESPONSES}: the SDK create, retrieve, continue and delete against a provider is not written yet"
    );
}
