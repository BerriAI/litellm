//! The P4 endpoints as the official OpenAI Node SDK drives them (design §11, plan Task 28).
//!
//! Each case has the SDK half and runs only with `LITELLM_TEST_NETWORK=1`, `node` and `npm` (the
//! locked packages install with `npm ci --ignore-scripts`; without them the case is skipped and
//! recorded in `skipped.tsv`). The gateway's upstream is the local chat endpoint of
//! `server::p3_wiring`, so what is asserted is what the gateway itself says: the errors it raises
//! before any provider is called (a chat-only upstream has no response direction to bridge, so the
//! Responses lifecycle needs a real provider). The calls that need one are `e2e::p4_sdk_live`.

use litellm_test_suite::sdk;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use serial_test::serial;
use url::Url;

use crate::server::p3_wiring::{Live, Setup};

const MODEL: &str = "chat-main";
const UNKNOWN_RESPONSE: &str = "resp_01ARZ3NDEKTSV4RRFFQ69G5FAV";
const LEGACY_RESPONSE: &str = "resp_abc123";
const UNKNOWN_FILE: &str = "file-lgw_01ARZ3NDEKTSV4RRFFQ69G5FAV";
const UNKNOWN_BATCH: &str = "batch-lgw_01ARZ3NDEKTSV4RRFFQ69G5FAV";

fn report(test: &str, script: &str, live: &Live, args: Value) -> Option<Value> {
    if !sdk::ensure_installed(test).unwrap() {
        return None;
    }
    let base = Url::parse(&format!("http://127.0.0.1:{}", live.server.port())).unwrap();
    let key = SecretValue::new(live.gateway.key());
    Some(sdk::run_case(script, &base, &key, &args).unwrap())
}

fn assert_not_found(outcome: &Value, what: &str) {
    assert_eq!(outcome["class"], "NotFoundError", "{what}: {outcome}");
    assert_eq!(outcome["status"], 404, "{what}: {outcome}");
    assert_eq!(outcome["is_api_error"], true, "{what}: {outcome}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn responses_sdk_contract() {
    let live = Live::open("sdk_p4_responses", Setup::default()).await;
    for id in [UNKNOWN_RESPONSE, LEGACY_RESPONSE] {
        let Some(missing) = report(
            "sdk_p4::responses_sdk_contract",
            "responses",
            &live,
            json!({"model": MODEL, "id": id}),
        ) else {
            return;
        };

        for call in ["retrieve", "delete", "continue"] {
            assert_not_found(&missing[call], &format!("{call} {id}"));
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn files_batches_sdk_contract() {
    let live = Live::open("sdk_p4_files", Setup::default()).await;
    let Some(report) = report(
        "sdk_p4::files_batches_sdk_contract",
        "files_batches",
        &live,
        json!({"file_id": UNKNOWN_FILE, "batch_id": UNKNOWN_BATCH}),
    ) else {
        return;
    };
    for call in [
        "file_unknown",
        "file_delete_unknown",
        "file_content_unknown",
        "batch_unknown",
        "batch_cancel_unknown",
    ] {
        assert_not_found(&report[call], call);
    }
    for list in ["files_list", "batches_list"] {
        assert_eq!(report[list]["ok"], true, "{list}: {report}");
        assert_eq!(report[list]["data_length"], 0, "{list}: {report}");
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn realtime_sdk_contract() {
    let live = Live::open("sdk_p4_realtime", Setup::default()).await;
    let Some(report) = report(
        "sdk_p4::realtime_sdk_contract",
        "realtime",
        &live,
        json!({"model": MODEL}),
    ) else {
        return;
    };
    let secret = &report["client_secret"];
    assert_eq!(secret["ok"], false, "no group declares webrtc: {report}");
    assert_eq!(secret["is_api_error"], true, "{report}");
    assert!(
        secret["status"].as_u64().is_some_and(|s| s >= 400),
        "{report}"
    );
    let socket = &report["websocket"];
    assert_eq!(
        socket["opened"], false,
        "the SDK's key travels in a subprotocol, which the gateway does not authenticate: {report}"
    );
    assert_ne!(socket["state"], "timeout", "{report}");
}
