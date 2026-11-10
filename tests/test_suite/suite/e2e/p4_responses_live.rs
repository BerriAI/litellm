//! The Responses endpoint against a real provider (plan P4 Task 7, E-LIVE-1): creation, storage
//! and continuation with the upstream's own bytes. Without the variables the case is skipped and
//! recorded in `skipped.tsv`; the acceptance row stays "implementing" until it runs.

use litellm_test_suite::live;

const TEST: &str = "e2e::p4_responses_live::create_continue_openai";

#[tokio::test]
async fn create_continue_openai() {
    let Some(env) = live::require(
        TEST,
        &[
            "LITELLM_TEST_OPENAI_API_KEY",
            "LITELLM_TEST_OPENAI_RESPONSES_MODEL",
        ],
    )
    .unwrap() else {
        return;
    };
    assert!(
        env.contains_key("LITELLM_TEST_OPENAI_API_KEY"),
        "the OpenAI Responses adapter and the server wiring this case drives arrive with plan Task 21b and Task 27"
    );
    panic!("{TEST}: the live provider path is not wired yet (Task 21b, Task 27)");
}

const BACKGROUND_TEST: &str = "e2e::p4_responses_live::background_openai";

#[tokio::test]
async fn background_openai() {
    let Some(env) = live::require(
        BACKGROUND_TEST,
        &[
            "LITELLM_TEST_OPENAI_API_KEY",
            "LITELLM_TEST_OPENAI_RESPONSES_MODEL",
        ],
    )
    .unwrap() else {
        return;
    };
    assert!(
        env.contains_key("LITELLM_TEST_OPENAI_API_KEY"),
        "the OpenAI Responses adapter and the server wiring this case drives arrive with plan Task 21b and Task 27"
    );
    panic!("{BACKGROUND_TEST}: the live provider path is not wired yet (Task 21b, Task 27)");
}
