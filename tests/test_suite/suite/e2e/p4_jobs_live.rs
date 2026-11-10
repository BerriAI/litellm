//! Video and fine-tuning jobs against a real provider (plan P4 Task 19, E-LIVE-1): create, poll
//! and settlement with the upstream's own bytes and billing terms. Without the variables the
//! cases are skipped and recorded in `skipped.tsv`; the acceptance rows stay "implementing"
//! until they run.

use litellm_test_suite::live;

const VIDEO: &str = "e2e::p4_jobs_live::video_openai";
const FINE_TUNE: &str = "e2e::p4_jobs_live::fine_tune_openai";

#[tokio::test]
async fn video_openai() {
    let Some(_env) = live::require(
        VIDEO,
        &[
            "LITELLM_TEST_OPENAI_API_KEY",
            "LITELLM_TEST_OPENAI_VIDEO_MODEL",
        ],
    )
    .unwrap() else {
        return;
    };
    panic!("{VIDEO}: the live provider path is not wired yet (Task 21e, Task 27)");
}

#[tokio::test]
async fn fine_tune_openai() {
    let Some(_env) = live::require(
        FINE_TUNE,
        &[
            "LITELLM_TEST_OPENAI_API_KEY",
            "LITELLM_TEST_OPENAI_FINE_TUNE_MODEL",
        ],
    )
    .unwrap() else {
        return;
    };
    panic!("{FINE_TUNE}: the live provider path is not wired yet (Task 21c, Task 27)");
}
