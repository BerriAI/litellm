//! OAuth device flow against the real providers (plan P5 Task 16, E-LIVE-1). Each case needs a
//! person to confirm the user code in a browser. Without the variables a case is skipped and
//! recorded in `skipped.tsv`; the acceptance rows stay "implementing" until they run.

use litellm_test_suite::live;

fn require(test: &str, variable: &str) -> bool {
    live::require(test, &[variable]).unwrap().is_some()
}

#[tokio::test]
async fn chatgpt() {
    const TEST: &str = "e2e::p5_device_live::chatgpt";
    if !require(TEST, "LITELLM_TEST_CHATGPT_DEVICE_CLIENT_ID") {
        return;
    }
    panic!("{TEST}: the live provider path is not wired yet (the chatgpt family task)");
}

#[tokio::test]
async fn github_copilot() {
    const TEST: &str = "e2e::p5_device_live::github_copilot";
    if !require(TEST, "LITELLM_TEST_GITHUB_COPILOT_CLIENT_ID") {
        return;
    }
    panic!("{TEST}: the live provider path is not wired yet (the github_copilot family task)");
}

#[tokio::test]
async fn xai_oauth() {
    const TEST: &str = "e2e::p5_device_live::xai_oauth";
    if !require(TEST, "LITELLM_TEST_XAI_DEVICE_CLIENT_ID") {
        return;
    }
    panic!("{TEST}: the live provider path is not wired yet (the xai family task)");
}
