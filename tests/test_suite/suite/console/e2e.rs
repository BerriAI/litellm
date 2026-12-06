//! The console in a real browser (plan P10 Task 45; D13, OD-9): Playwright specs against a real
//! gateway process serving the built console. Without `LITELLM_TEST_BROWSER=1`, the installed
//! Chromium, `node` and `npm` a case is skipped in `local` mode (recorded in `skipped.tsv`) and
//! fails in `release` and `record` mode.

use litellm_test_suite::console::{
    console_dir, ensure_browser_ready, playwright_available, run_playwright,
};
use litellm_test_suite::live::{TestMode, evaluate};
use serial_test::serial;

use super::gateway_seed::seed;
use crate::server::p6_wiring::with_master_key;
use crate::server::{Fixture, STARTUP, set};

/// Builds the console and runs the specs named `file` against a gateway that serves it.
async fn run_batch(test: &str, file: &str, expected: &[&str]) {
    if !ensure_browser_ready(test).unwrap() {
        return;
    }
    let build = std::process::Command::new("npm")
        .args(["run", "build"])
        .current_dir(console_dir())
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let fx = Fixture::new(test);
    let mut config = with_master_key(&fx);
    let dist = console_dir().join("dist");
    set(
        &mut config,
        "console.dist_dir",
        toml::Value::String(dist.display().to_string()),
    );
    set(
        &mut config,
        "request_log.policy_refresh",
        toml::Value::String("1s".to_owned()),
    );
    let server = fx.spawn(test, &config, &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let seed = seed(&fx, &server).await;
    let file = file.to_owned();
    let report = tokio::task::spawn_blocking(move || {
        run_playwright(&file, &[("LITELLM_CONSOLE_SEED", seed.as_str())]).unwrap()
    })
    .await
    .unwrap();
    assert_eq!(report.failed, 0, "{:#?}", report.failures);
    assert_eq!(report.skipped, 0);
    for case in expected {
        assert!(
            report.names.iter().any(|name| name == case),
            "{case} did not run: {:?}",
            report.names
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn shell() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "shell.spec.ts",
        &[
            "cookie_login_sets_csrf_and_survives_reload",
            "csp_violation_count_is_zero",
            "color_contrast_has_no_violations",
        ],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn session_flow_with_real_cookies() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "shell.spec.ts",
        &["session_flow_with_real_cookies"],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn aria() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "aria.spec.ts",
        &["aria_opens_with_the_shortcut_and_reaches_the_playground_key_route"],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn api_keys_page() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "api-keys.spec.ts",
        &[
            "api_key_create_shows_the_secret_once_and_never_after_reload",
            "api_key_rotate_shows_the_new_secret_once",
        ],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn change_password_page() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "change-password.spec.ts",
        &["change_password_with_real_cookies_and_back"],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn prompts_page() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "prompts.spec.ts",
        &["prompt_page_offers_create_to_a_writer_only"],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn credentials_page() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "credentials.spec.ts",
        &["credential_create_shows_no_secret_afterwards"],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn cost_tracking_page() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "cost-tracking.spec.ts",
        &["price_override_and_cost_adjustment_edits_are_written_and_the_adjustment_under_if_match"],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn logs_page() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "logs.spec.ts",
        &["request_log_body_view_is_for_the_platform_admin_only"],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn spend_export_page() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "spend-export.spec.ts",
        &["spend_export_create_progress_and_download"],
    )
    .await;
}

#[test]
fn missing_browser_skips_in_local_mode_and_fails_in_release_mode() {
    let missing = ["LITELLM_TEST_BROWSER", "playwright_browsers"];
    let log = std::env::temp_dir().join("console_e2e_skip.tsv");
    assert!(!evaluate(TestMode::Local, "console_e2e::probe", &missing, &log).unwrap());
    assert!(evaluate(TestMode::Release, "console_e2e::probe", &missing, &log).is_err());
    assert!(evaluate(TestMode::Record, "console_e2e::probe", &missing, &log).is_err());
    // The probe the cases use names exactly what is missing, or nothing.
    if let Err(names) = playwright_available() {
        assert!(
            names.iter().all(
                |n| ["LITELLM_TEST_BROWSER", "playwright_browsers", "node", "npm"].contains(n)
            )
        );
    }
}

/// The case title of a page batch's spec: one per batch, see `console/e2e/support/pages.ts`.
fn batch_case(batch: &str) -> String {
    format!("{batch}_pages_show_every_declared_function_to_the_platform_administrator")
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn top() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "top.spec.ts",
        &[&batch_case("top")],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn tenancy() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "tenancy.spec.ts",
        &[&batch_case("tenancy")],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn admin_panel() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "admin-panel.spec.ts",
        &[&batch_case("admin_panel")],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn models() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "models.spec.ts",
        &[&batch_case("models")],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn usage() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "usage.spec.ts",
        &[&batch_case("usage")],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn integrations() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "integrations.spec.ts",
        &[&batch_case("integrations")],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn platform() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "platform.spec.ts",
        &[&batch_case("platform")],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn csp_has_zero_violations_on_every_route() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "routes.spec.ts",
        &["csp_has_zero_violations_on_every_route"],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn color_contrast_and_focus_visibility() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "routes.spec.ts",
        &["color_contrast_and_focus_visibility"],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn three_states_for_every_page() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "routes.spec.ts",
        &["three_states_for_every_page"],
    )
    .await;
}
