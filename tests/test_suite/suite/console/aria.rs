//! The console assistant against a real gateway process (plan P10 Task 44): the vitest suite in
//! `console/src/aria` signs in as seeded principals, mints real playground keys and calls the
//! real management API; only the model behind the data plane is scripted.

use litellm_test_suite::console::{ensure_installed, run_vitest};
use serial_test::serial;
use sqlx::PgPool;

use super::gateway_seed::seed;
use crate::server::Fixture;
use crate::server::p6_wiring::with_master_key;

const CASES: [&str; 11] = [
    "read_only_questions_work_for_every_console_role",
    "mutation_requires_a_confirm_card_and_cancel_executes_nothing",
    "confirm_executes_exactly_one_admin_call_with_session_and_csrf",
    "unlicensed_console_admin_assistant_falls_back_to_read_only",
    "mutation_without_write_permission_is_rejected_by_the_server_and_the_card_shows_the_error",
    "inference_request_carries_the_playground_key_and_no_cookie",
    "playground_key_stays_in_memory_only",
    "tool_results_and_model_text_render_as_text_not_markup",
    "default_model_comes_from_visible_models_and_can_be_switched",
    "shortcut_opens_and_local_disable_is_per_user",
    "axe_has_no_serious_or_critical_violations",
];

async fn playground_keys(pool: &PgPool) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM api_keys WHERE origin = 'playground'"#)
        .fetch_one(pool)
        .await
        .unwrap()
}

async fn invitation_audit_rows(pool: &PgPool) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'invitation.create'"#
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn aria_vitest_suite_passes_against_a_real_gateway() {
    if !ensure_installed(&litellm_test_suite::test_id!()).unwrap() {
        return;
    }
    let fx = Fixture::new("console_aria");
    let server = fx.spawn("console_aria", &with_master_key(&fx), &[]);
    server.wait_ready(crate::server::STARTUP).await.unwrap();
    let seed = seed(&fx, &server).await;
    let report = tokio::task::spawn_blocking(move || {
        run_vitest(
            "src/aria/aria.test.tsx",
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
    let pool = fx.db.pool().await.unwrap();
    assert!(
        playground_keys(&pool).await >= 1,
        "the assistant minted real keys"
    );
    assert_eq!(
        invitation_audit_rows(&pool).await,
        1,
        "one confirmed change is one audit row"
    );
}
