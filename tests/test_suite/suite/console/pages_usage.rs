//! The usage, log and analytics console pages against a real gateway process (plan P10 Task 41):
//! the vitest suite in `console/src/pages/usage.test.tsx`.

use serial_test::serial;

use super::pages_common::run_batch;

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn usage_pages_vitest_suite_passes_against_a_real_gateway() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "src/pages/usage.test.tsx",
        &[
            "home",
            "usage",
            "model-insights",
            "logs",
            "cost-optimization",
            "guardrails-monitor",
            "tool-policies",
            "lens",
        ],
        &[
            "pages_usage::request_body_viewer_requires_the_read_body_permission_and_renders_as_text",
            "pages_usage::money_comes_only_from_spend_endpoints",
            "pages_usage::windows_longer_than_the_api_cap_are_blocked_in_the_form",
            "pages_usage::window_rules_match_the_gateway_caps",
            "pages_usage::sampled_rows_show_the_sampled_data_notice",
            "pages_usage::request_logs_follow_the_cursor",
            "pages_usage::spend_export_shows_its_progress",
            "pages_usage::window_caps_of_each_list_match_its_route",
            "pages_usage::evaluation_settings_saved_by_one_user_are_not_read_by_another_user_of_the_browser",
        ],
    )
    .await;
}
