//! The Gemini and Anthropic adapters against the real APIs (plan P4 Task 21e, E-LIVE-1):
//! generateContent with its stream, the Live API and skills, with the upstream's own bytes.
//! Without the variables the cases are skipped and recorded in `skipped.tsv`; the acceptance rows
//! stay "implementing" until they run.

use litellm_test_suite::live;

macro_rules! live_case {
    ($name:ident, $test:literal, [$($var:literal),+], $arrives:literal) => {
        #[tokio::test]
        async fn $name() {
            let Some(env) = live::require($test, &[$($var),+]).unwrap() else {
                return;
            };
            assert!(
                env.values().all(|value| !value.is_empty()),
                "{}: a variable is set but empty",
                $test
            );
            panic!(concat!($test, ": the live provider path is not wired yet (", $arrives, ")"));
        }
    };
}

live_case!(
    gemini_generate_content_stream,
    "e2e::p4_native_live::gemini_generate_content_stream",
    ["LITELLM_TEST_GEMINI_API_KEY", "LITELLM_TEST_GEMINI_MODEL"],
    "Task 27"
);

live_case!(
    gemini_live_session,
    "e2e::p4_native_live::gemini_live_session",
    [
        "LITELLM_TEST_GEMINI_API_KEY",
        "LITELLM_TEST_GEMINI_LIVE_MODEL"
    ],
    "Task 27"
);

live_case!(
    anthropic_skill_roundtrip,
    "e2e::p4_native_live::anthropic_skill_roundtrip",
    ["LITELLM_TEST_ANTHROPIC_API_KEY"],
    "Task 27"
);
