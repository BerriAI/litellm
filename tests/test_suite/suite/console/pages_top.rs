//! The top-level console pages and change-password against a real gateway process (plan P10
//! Task 37): the vitest suite in `console/src/pages/top.test.tsx`.

use serial_test::serial;

use super::pages_common::run_batch;

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn top_level_pages_vitest_suite_passes_against_a_real_gateway() {
    run_batch(
        "console_pages::top",
        "src/pages/top.test.tsx",
        &[
            "login",
            "onboarding",
            "chat",
            "chat-api-keys",
            "chat-usage",
            "chat-models",
            "chat-integrations",
            "chat-logs",
            "chat-credentials",
            "connect",
            "mcp-oauth-callback",
            "model_hub",
            "model_hub_table",
            "moyai",
            "change-password",
        ],
        &[
            "pages_top::onboarding_uses_the_p6_routes_not_a_second_set",
            "pages_top::chat_never_uses_the_session_cookie_for_inference",
            "pages_top::playground_key_is_never_written_to_browser_storage",
        ],
    )
    .await;
}
