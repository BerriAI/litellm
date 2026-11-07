//! Provider-executed batches against a real provider (plan P4 Task 17, E-LIVE-1): upload, create,
//! poll and settlement with the upstream's own bytes. Without the variables the case is skipped
//! and recorded in `skipped.tsv`; the acceptance row stays "implementing" until it runs.

use litellm_test_suite::live;

const TEST: &str = "e2e::p4_batches_live::openai_roundtrip";

#[tokio::test]
async fn openai_roundtrip() {
    let Some(env) = live::require(
        TEST,
        &[
            "LITELLM_TEST_OPENAI_API_KEY",
            "LITELLM_TEST_OPENAI_BATCH_MODEL",
        ],
    )
    .unwrap() else {
        return;
    };
    assert!(
        env.contains_key("LITELLM_TEST_OPENAI_API_KEY"),
        "the OpenAI batches adapter and the server wiring this case drives arrive with plan Task 21c and Task 27"
    );
    panic!("{TEST}: the live provider path is not wired yet (Task 21c, Task 27)");
}
