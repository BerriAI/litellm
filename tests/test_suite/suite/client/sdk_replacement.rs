use std::collections::BTreeSet;

use litellm_protocol::utils::{TokenCounterRequest, TransformRequest};
use litellm_test_suite::sdk_replacement::{SDK_NOT_APPLICABLE, SDK_REPLACEMENTS};
use serde_json::json;

use super::fixture::{Reply, Script};
use crate::deploy::read_text;

const DESIGN: &str = "docs/superpowers/specs/2026-10-31-rust-rewrite-design.md";

/// The rows of the design table A.4.1 as (first function name, whole row text).
fn design_rows() -> Vec<(String, String)> {
    let text = read_text(DESIGN);
    let section = text
        .split("#### A.4.1 SDK 函数替代")
        .nth(1)
        .expect("design has A.4.1");
    section
        .lines()
        .skip_while(|line| !line.starts_with("| SDK 函数"))
        .skip(2)
        .take_while(|line| line.starts_with('|'))
        .map(|line| {
            let first_cell = line.trim_start_matches('|').split(" | ").next().unwrap();
            let name = first_cell
                .split('`')
                .nth(1)
                .expect("first cell names a function")
                .to_owned();
            (name, line.to_owned())
        })
        .collect()
}

#[test]
fn replacement_table_equals_the_design_table() {
    let design: BTreeSet<String> = design_rows().into_iter().map(|(name, _)| name).collect();
    assert_eq!(design.len(), 24, "the design says A.4.1 has 24 rows");
    let replaced: Vec<&str> = SDK_REPLACEMENTS.iter().map(|(name, _)| *name).collect();
    let skipped: Vec<&str> = SDK_NOT_APPLICABLE.iter().map(|(name, _)| *name).collect();
    let mut ours: Vec<&str> = replaced.iter().chain(&skipped).copied().collect();
    ours.sort_unstable();
    let unique: BTreeSet<&str> = ours.iter().copied().collect();
    assert_eq!(
        unique.len(),
        ours.len(),
        "a row sits in both tables or twice"
    );
    let ours: BTreeSet<String> = unique.into_iter().map(str::to_owned).collect();
    assert_eq!(ours, design);
}

#[test]
fn not_applicable_rows_carry_the_design_reason_text() {
    let rows = design_rows();
    for (name, reason) in SDK_NOT_APPLICABLE {
        let (_, row) = rows
            .iter()
            .find(|(row_name, _)| row_name == name)
            .unwrap_or_else(|| panic!("`{name}` is not a design row"));
        assert!(
            row.contains(&format!("不适用（{reason}）")),
            "`{name}` reason differs from the design"
        );
    }
}

// Every replacement row with a data plane endpoint is called through the typed client, and the
// request that reaches the server is the row's method and path. The same endpoints against a real
// gateway stay a live debt until the data plane utils are served (plan Task 11).
#[tokio::test]
async fn every_a41_replacement_endpoint_is_reachable_through_the_client() {
    let script = Script::start(|seen| {
        if seen.target.starts_with("/v1/models/") {
            Reply::json(200, r#"{"id":"m","object":"model"}"#)
        } else if seen.target.starts_with("/v1/models") {
            Reply::json(200, r#"{"object":"list","data":[]}"#)
        } else if seen.target.starts_with("/v1/utils/token_counter") {
            Reply::json(200, r#"{"tokens":1,"method":"exact","tokenizer":"t"}"#)
        } else if seen.target.starts_with("/v1/utils/supported_params") {
            Reply::json(
                200,
                r#"{"model":"m","intersection":[],"union":[],"unsupported_params":"error"}"#,
            )
        } else if seen.target.starts_with("/v1/messages/count_tokens") {
            Reply::json(200, r#"{"input_tokens":1}"#)
        } else {
            Reply::json(200, "{}")
        }
    })
    .await;
    let client = script.client();
    let data = client.data();
    let utils = data.utils();
    let counter: TokenCounterRequest =
        serde_json::from_value(json!({"model": "m", "messages": []})).unwrap();
    let transform: TransformRequest =
        serde_json::from_value(json!({"model": "m", "messages": []})).unwrap();
    data.models().await.unwrap();
    data.model("m", true).await.unwrap();
    utils.token_counter(&counter).await.unwrap();
    utils
        .tokenize(&json!({"model": "m", "text": "x"}))
        .await
        .unwrap();
    utils
        .detokenize(&json!({"model": "m", "tokens": [1]}))
        .await
        .unwrap();
    utils
        .cost(&json!({"model": "m", "usage": {}}))
        .await
        .unwrap();
    utils.supported_params("m", None).await.unwrap();
    utils.transform_request(&transform).await.unwrap();
    let count: litellm_protocol::messages::CountTokensRequest =
        serde_json::from_value(json!({"model": "m", "messages": []})).unwrap();
    data.count_tokens(&count).await.unwrap();

    let reached: BTreeSet<String> = script
        .seen()
        .iter()
        .map(|s| format!("{} {}", s.method, s.target.split('?').next().unwrap()))
        .collect();
    for (name, endpoints) in SDK_REPLACEMENTS {
        for endpoint in endpoints.iter().filter(|e| e.contains(" /v1/")) {
            let wanted = endpoint.split('?').next().unwrap().replace("{id}", "m");
            assert!(
                reached.contains(&wanted),
                "`{name}`: no client call reached `{endpoint}`"
            );
        }
    }
}

// The management endpoints of the table go through `AdminClient::send`, which accepts exactly the
// /admin/v1/ prefix. The design rows name the served routes (`test-connection`; the earlier `/test`
// and `health-check` names were corrected in the design, 2026-12-02).
#[tokio::test]
async fn management_endpoints_of_the_table_are_callable_through_the_admin_client() {
    let script = Script::start(|_| Reply::json(200, "{}")).await;
    let client = script.client();
    for (_, endpoints) in SDK_REPLACEMENTS {
        for endpoint in endpoints.iter().filter(|e| e.contains(" /admin/v1/")) {
            let (method, path) = endpoint.split_once(' ').unwrap();
            let method = http::Method::from_bytes(method.as_bytes()).unwrap();
            let path = path.replace("{id}", "x1");
            client
                .admin()
                .send(
                    method,
                    &path,
                    None,
                    &litellm_client::WriteOptions::default(),
                )
                .await
                .unwrap();
        }
    }
    assert!(script.seen().len() >= 5);
}
