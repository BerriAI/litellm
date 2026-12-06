//! The admin panel against a real gateway process (plan P10 Task 39): the vitest suite in
//! `console/src/pages/adminPanel.test.tsx`.

use serial_test::serial;

use super::pages_common::run_batch;

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn admin_panel_vitest_suite_passes_against_a_real_gateway() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "src/pages/adminPanel.test.tsx",
        &["admin-panel"],
        &[
            "pages_admin_panel::secret_values_never_render_in_any_tab",
            "pages_admin_panel::scim_token_plaintext_is_shown_once_and_not_after_reload",
        ],
    )
    .await;
}
