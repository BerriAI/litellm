//! Realtime sessions against a real provider (plan P4 Task 10, E-LIVE-1): per-turn billing with
//! the upstream's own `response.done` and `usageMetadata` bytes. Without the variables the cases
//! are skipped and recorded in `skipped.tsv`; the acceptance rows stay "implementing" until they
//! run.

use litellm_test_suite::live;

const OPENAI_TEST: &str = "e2e::p4_realtime_live::openai_turn_billing";

#[tokio::test]
async fn openai_turn_billing() {
    let Some(env) = live::require(
        OPENAI_TEST,
        &[
            "LITELLM_TEST_OPENAI_API_KEY",
            "LITELLM_TEST_OPENAI_REALTIME_MODEL",
        ],
    )
    .unwrap() else {
        return;
    };
    assert!(
        env.contains_key("LITELLM_TEST_OPENAI_API_KEY"),
        "the OpenAI realtime adapter and the server wiring this case drives arrive with plan Task 11 and Task 27"
    );
    panic!("{OPENAI_TEST}: the live provider path is not wired yet (Task 11, Task 27)");
}

const GEMINI_TEST: &str = "e2e::p4_realtime_live::gemini_live_turn_billing";

#[tokio::test]
async fn gemini_live_turn_billing() {
    let Some(env) = live::require(
        GEMINI_TEST,
        &[
            "LITELLM_TEST_GEMINI_API_KEY",
            "LITELLM_TEST_GEMINI_LIVE_MODEL",
        ],
    )
    .unwrap() else {
        return;
    };
    assert!(
        env.contains_key("LITELLM_TEST_GEMINI_API_KEY"),
        "the Gemini Live adapter and the server wiring this case drives arrive with plan Task 21e and Task 27"
    );
    panic!("{GEMINI_TEST}: the live provider path is not wired yet (Task 21e, Task 27)");
}
