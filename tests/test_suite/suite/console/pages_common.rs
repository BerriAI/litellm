//! What every console page batch asserts: the vitest file ran against a real gateway process
//! with nothing failed or skipped, and every case `pages.json` declares for the batch's pages
//! passed under its own name.

use std::collections::BTreeSet;

use litellm_test_suite::console::{ensure_installed, run_vitest};
use litellm_test_suite::workspace_root;
use serde_json::Value;

use super::gateway_seed::seed;
use crate::server::Fixture;
use crate::server::p6_wiring::with_master_key;

fn pages() -> Vec<Value> {
    let text = std::fs::read_to_string(workspace_root().join("console/pages.json")).unwrap();
    let registry: Value = serde_json::from_str(&text).unwrap();
    registry["pages"].as_array().unwrap().clone()
}

/// The case names the conventions require for `page`: allowed, denied, the license case, one per
/// function key, and the accessibility case.
fn declared_cases(page: &Value) -> Vec<String> {
    let id = page["id"].as_str().unwrap();
    let license = if page["gated"].as_array().unwrap().is_empty() {
        "no_license_controls"
    } else {
        "license_required"
    };
    let mut cases: Vec<String> = [
        "allowed",
        "denied",
        license,
        "axe_has_no_serious_or_critical_violations",
    ]
    .iter()
    .map(|case| format!("{id}::{case}"))
    .collect();
    for function in page["functions"].as_array().unwrap() {
        cases.push(format!("{id}::{}", function.as_str().unwrap()));
    }
    cases
}

/// Runs `file` (a vitest file under `console/src/pages`) against a gateway seeded with one
/// principal per role, then checks the declared cases of `page_ids` and the `extra` names.
pub(crate) async fn run_batch(test: &str, file: &'static str, page_ids: &[&str], extra: &[&str]) {
    if !ensure_installed(test).unwrap() {
        return;
    }
    let slug = test.replace("::", "_");
    let fx = Fixture::new(&slug);
    let mut config = with_master_key(&fx);
    // A policy the console writes reaches the request path at the next refresh; the cases that read a
    // kept body wait on it.
    crate::server::set(
        &mut config,
        "request_log.policy_refresh",
        toml::Value::String("1s".to_owned()),
    );
    // One vitest file renders the public catalog pages many times from one address in a few seconds
    // (every case of `model_hub` and `model_hub_table` reads the model and agent hubs and the
    // info): far more than the 60 reads a minute one anonymous client is allowed. The limit itself is
    // asserted by `http_identity::public_model_hub`, not by the page suites.
    crate::server::set(
        &mut config,
        "public_catalog.rate_limit_per_window",
        toml::Value::Integer(10_000),
    );
    let server = fx.spawn(&slug, &config, &[]);
    server.wait_ready(crate::server::STARTUP).await.unwrap();
    let seed = seed(&fx, &server).await;
    let report = tokio::task::spawn_blocking(move || {
        run_vitest(file, &[("LITELLM_CONSOLE_SEED", seed.as_str())]).unwrap()
    })
    .await
    .unwrap();
    assert_eq!(report.failed, 0, "{:#?}", report.failures);
    assert_eq!(report.skipped, 0);
    let ran: BTreeSet<&str> = report.names.iter().map(String::as_str).collect();
    let registry = pages();
    for id in page_ids {
        let page = registry
            .iter()
            .find(|page| page["id"] == *id)
            .unwrap_or_else(|| panic!("pages.json has no page {id}"));
        for case in declared_cases(page) {
            assert!(ran.contains(case.as_str()), "{case} did not run: {ran:?}");
        }
    }
    for case in extra {
        assert!(ran.contains(case), "{case} did not run: {ran:?}");
    }
}
