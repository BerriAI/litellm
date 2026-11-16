//! The OpenAI resource adapters against the real API (plan P4 Task 21c, 21e, E-LIVE-1): files,
//! vector stores, assistants, containers and evals with the upstream's own bytes. Realtime, media,
//! batches, fine-tuning and video are covered by `p4_realtime_live`, `p4_media_live`,
//! `p4_batches_live` and `p4_jobs_live`. Without the variables the cases are skipped and recorded
//! in `skipped.tsv`; the acceptance rows stay "implementing" until they run.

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
    files_and_vector_store_roundtrip,
    "e2e::p4_openai_live::files_and_vector_store_roundtrip",
    ["LITELLM_TEST_OPENAI_API_KEY"],
    "Task 27"
);

live_case!(
    assistants_run_roundtrip,
    "e2e::p4_openai_live::assistants_run_roundtrip",
    [
        "LITELLM_TEST_OPENAI_API_KEY",
        "LITELLM_TEST_OPENAI_ASSISTANT_MODEL"
    ],
    "Task 27"
);

live_case!(
    assistants_run_usage_is_cumulative_across_requires_action,
    "e2e::p4_openai_live::assistants_run_usage_is_cumulative_across_requires_action",
    [
        "LITELLM_TEST_OPENAI_API_KEY",
        "LITELLM_TEST_OPENAI_ASSISTANT_MODEL"
    ],
    "UD-44 usage settlement"
);

live_case!(
    containers_roundtrip,
    "e2e::p4_openai_live::containers_roundtrip",
    ["LITELLM_TEST_OPENAI_API_KEY"],
    "Task 27"
);

live_case!(
    evals_roundtrip,
    "e2e::p4_openai_live::evals_roundtrip",
    [
        "LITELLM_TEST_OPENAI_API_KEY",
        "LITELLM_TEST_OPENAI_EVAL_MODEL"
    ],
    "Task 27"
);

live_case!(
    azure_files_roundtrip,
    "e2e::p4_openai_live::azure_files_roundtrip",
    [
        "LITELLM_TEST_AZURE_OPENAI_ENDPOINT",
        "LITELLM_TEST_AZURE_OPENAI_API_KEY"
    ],
    "Task 27"
);
