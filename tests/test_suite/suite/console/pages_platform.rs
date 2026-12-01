//! The platform feature pages against a real gateway process (plan P10 Task 43): the vitest suite
//! in `console/src/pages/platform.test.tsx`.

use serial_test::serial;

use super::pages_common::run_batch;

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn platform_pages_vitest_suite_passes_against_a_real_gateway() {
    run_batch(
        "console_pages::platform",
        "src/pages/platform.test.tsx",
        &[
            "agents",
            "memory",
            "skills",
            "workflows",
            "search-tools",
            "model-hub-table",
            "telemetry",
            "ui-theme",
            "playground",
        ],
        &[
            "pages_platform::playground_uses_a_short_lived_key_and_never_the_session_cookie",
            "pages_platform::ui_theme_upload_rejects_svg_and_oversize_with_the_server_error_shown",
            "pages_platform::telemetry_and_moyai_nav_hidden_unless_flags_are_on",
        ],
    )
    .await;
}
