//! The console shell against a real gateway process (plan P10 Task 36; D13): the vitest suite in
//! `console/src/shell` signs in over real HTTP as seeded principals.

use litellm_test_suite::console::{ensure_installed, run_vitest};
use serial_test::serial;

use super::gateway_seed::seed;
use crate::server::Fixture;
use crate::server::p6_wiring::with_master_key;

const CASES: [&str; 22] = [
    "nav_hides_items_without_permission_but_the_server_still_returns_403",
    "brand_logo_and_banner_from_the_ui_config_render_as_an_image_url_and_as_text",
    "brand_theme_and_favicon_apply_to_the_document_and_clear_when_unset",
    "nav_visibility_lists_only_the_named_pages_to_a_caller_without_ui_settings_write",
    "page_access_closes_unlisted_pages_in_the_console_but_the_server_still_decides_each_call",
    "page_lists_come_with_the_signed_in_caller_and_never_with_the_public_ui_config",
    "unreadable_page_lists_open_no_page_and_list_nothing",
    "landing_goes_to_the_first_page_page_access_opens_when_the_preferred_one_is_closed",
    "landing_shows_the_closed_notice_only_when_page_access_opens_no_page_the_caller_may_use",
    "license_required_403_shows_the_banner_and_only_narrowing_actions",
    "tenant_text_renders_as_text_not_markup",
    "csrf_header_is_sent_on_unsafe_requests_and_never_on_get",
    "data_plane_calls_omit_credentials_and_use_bearer",
    "unauthorized_redirects_to_login_with_a_same_origin_return_to",
    "off_origin_return_to_is_ignored",
    "if_match_comes_from_the_last_etag_and_a_conflict_prompts_a_reload",
    "rate_limited_shows_retry_after_and_does_not_retry_unsafe_requests",
    "axe_has_no_serious_or_critical_violations_on_the_shell",
    "keyboard_navigation_reaches_the_skip_link_nav_and_main",
    "focus_returns_to_the_trigger_when_a_dialog_closes",
    "missing_i18n_key_fails_the_test",
    "legacy_bookmarks_redirect",
];

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn shell_vitest_suite_passes_against_a_real_gateway() {
    if !ensure_installed(&litellm_test_suite::test_id!()).unwrap() {
        return;
    }
    let fx = Fixture::new("console_shell");
    let server = fx.spawn("console_shell", &with_master_key(&fx), &[]);
    server.wait_ready(crate::server::STARTUP).await.unwrap();
    let seed = seed(&fx, &server).await;
    let report = tokio::task::spawn_blocking(move || {
        run_vitest(
            "src/shell/shell.test.tsx",
            &[("LITELLM_CONSOLE_SEED", seed.as_str())],
        )
        .unwrap()
    })
    .await
    .unwrap();
    assert_eq!(report.failed, 0, "{:#?}", report.failures);
    assert_eq!(report.skipped, 0);
    for case in CASES {
        assert!(
            report.names.iter().any(|name| name == case),
            "{case} did not run: {:?}",
            report.names
        );
    }
}
