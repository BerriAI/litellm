//! The identity and tenancy console pages against a real gateway process (plan P10 Task 38): the
//! vitest suite in `console/src/pages/tenancy.test.tsx`.

use serial_test::serial;

use super::pages_common::run_batch;

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn tenancy_pages_vitest_suite_passes_against_a_real_gateway() {
    run_batch(
        &litellm_test_suite::test_id!(),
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

/// The reset-spend and member-budget forms of the keys and teams pages: the vitest suite in
/// `console/src/pages/budgetAdjustments.test.tsx`, which writes a credit, never a zeroing call.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn budget_adjustment_forms_vitest_suite_passes_against_a_real_gateway() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "src/pages/budgetAdjustments.test.tsx",
        &[],
        &[
            "api-keys::reset_spend_sends_one_credit_with_a_reason_and_an_idempotency_key_and_no_zeroing_call",
            "api-keys::reset_spend_is_not_offered_to_a_caller_without_billing_adjust",
            "teams::member_budget_adjustment_sends_the_same_credit_route_and_nothing_else",
        ],
    )
    .await;
}
