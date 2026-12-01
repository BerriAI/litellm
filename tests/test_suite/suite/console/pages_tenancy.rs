//! The identity and tenancy console pages against a real gateway process (plan P10 Task 38): the
//! vitest suite in `console/src/pages/tenancy.test.tsx`.

use serial_test::serial;

use super::pages_common::run_batch;

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn tenancy_pages_vitest_suite_passes_against_a_real_gateway() {
    run_batch(
        "console_pages::tenancy",
        "src/pages/tenancy.test.tsx",
        &[
            "api-keys",
            "access-groups",
            "budgets",
            "organizations",
            "projects",
            "tag-management",
            "teams",
            "users",
        ],
        &[
            "pages_tenancy::keys_page_shows_the_secret_once_and_never_after_reload",
            "pages_tenancy::rotate_shows_the_new_secret_once",
            "pages_tenancy::org_admin_does_not_see_other_orgs_in_any_selector",
            "pages_tenancy::stale_version_conflict_prompts_reload_on_every_edit_form",
        ],
    )
    .await;
}
