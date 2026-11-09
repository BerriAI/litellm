//! P4 exit cases through the gateway process (plan Task 28). The cases that need a real provider
//! are gated by E-LIVE-1: without their variables they are skipped and recorded in
//! `skipped.tsv`, and with them they fail until written, so a skip is never read as a pass.

use litellm_test_suite::live;

use crate::server::p3_wiring::{Live, Setup, send};

#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn legacy_response_id_is_404() {
    let live = Live::open("e2e_p4_legacy_id", Setup::default()).await;
    let get = |id: &str| {
        format!(
            "GET /v1/responses/{id} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nAuthorization: Bearer {}\r\n\r\n",
            live.gateway.key()
        )
    };
    let legacy = send(live.server.port(), &get("resp_abc123")).await;
    let unknown = send(live.server.port(), &get("resp_01ARZ3NDEKTSV4RRFFQ69G5FAV")).await;
    assert_eq!(legacy.status, 404, "{}", legacy.body);
    assert_eq!(unknown.status, 404, "{}", unknown.body);
    assert_eq!(
        legacy.json(),
        unknown.json(),
        "a legacy id and an unknown id answer alike"
    );
}

const REALTIME_BILLING: &str = "e2e::p4_exit::realtime_turn_billing_matrix";
const JOBS: &str = "e2e::p4_exit::async_jobs_create_poll_cancel_deadline_and_stale_poller";
const MANAGED_FILES: &str =
    "e2e::p4_exit::managed_files_three_deployments_partial_failure_and_delete";

fn gated(test: &str, vars: &[&str]) {
    let Some(env) = live::require(test, vars).unwrap() else {
        return;
    };
    assert!(env.contains_key(vars[0]));
    panic!("{test}: the live provider run is not written yet");
}

#[tokio::test]
async fn realtime_turn_billing_matrix() {
    gated(
        REALTIME_BILLING,
        &[
            "LITELLM_TEST_OPENAI_API_KEY",
            "LITELLM_TEST_OPENAI_REALTIME_MODEL",
        ],
    );
}

#[tokio::test]
async fn async_jobs_create_poll_cancel_deadline_and_stale_poller() {
    gated(
        JOBS,
        &[
            "LITELLM_TEST_OPENAI_API_KEY",
            "LITELLM_TEST_OPENAI_BATCH_MODEL",
        ],
    );
}

#[tokio::test]
async fn managed_files_three_deployments_partial_failure_and_delete() {
    gated(
        MANAGED_FILES,
        &[
            "LITELLM_TEST_OPENAI_API_KEY",
            "LITELLM_TEST_OPENAI_FILES_DEPLOYMENTS",
        ],
    );
}
