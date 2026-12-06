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
// gateway are `every_a41_replacement_endpoint_answers_through_the_client_from_a_real_gateway`.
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

/// The A.4.1 replacement rows against a real gateway: the `litellm-server` process over a fake
/// Ollama upstream (the vendor boundary) and a real database, called through the typed client.
/// Each data plane utility answers from the gateway's own model, tokenizer and catalog, and each
/// management endpoint of the table answers under an administrator's credential.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn every_a41_replacement_endpoint_answers_through_the_client_from_a_real_gateway() {
    use crate::e2e::ollama::{Gateway, Group};
    use crate::server::p6_wiring::{ADMIN_EMAIL, MASTER};
    use litellm_client::{Auth, ClientBuilder, WriteOptions};
    use litellm_test_suite::fake_ollama::{Behavior, FakeOllama};
    use litellm_util::secret::SecretValue;

    let upstream = FakeOllama::start(Behavior::Json(json!({
        "model": "llama3", "created_at": "2026-11-05T10:00:00Z",
        "message": { "role": "assistant", "content": "ok" }, "done": true,
        "done_reason": "stop", "prompt_eval_count": 5, "eval_count": 1
    })))
    .await
    .unwrap();
    let gateway = Gateway::open(
        "client_sdk_replacement_real",
        &[Group::new("local", &[&upstream.base_url()])],
        |config| {
            crate::server::set(
                config,
                "auth.master_key",
                toml::Value::String(MASTER.to_owned()),
            );
            crate::server::set(config, "auth.break_glass", toml::Value::Boolean(true));
        },
    )
    .await;
    let base = url::Url::parse(&format!("http://127.0.0.1:{}", gateway.port())).unwrap();
    let client = ClientBuilder::new(base.clone())
        .auth(Auth::Bearer(SecretValue::new(gateway.key.clone())))
        .build()
        .unwrap();
    let data = client.data();
    let utils = data.utils();

    // get_valid_models, get_model_info and supports_*.
    let models = data.models().await.unwrap();
    assert!(models.data.iter().any(|model| model.id == "local"), "{models:?}");
    let model = data.model("local", true).await.unwrap();
    assert_eq!(model.id, "local");
    assert!(
        model.x_litellm.is_some(),
        "expand=model_info answers the gateway's model information"
    );

    // acount_tokens: both replacements count with the deployment's tokenizer.
    let counter: TokenCounterRequest = serde_json::from_value(
        json!({"model": "local", "messages": [{"role": "user", "content": "hello there"}]}),
    )
    .unwrap();
    let counted = utils.token_counter(&counter).await.unwrap();
    assert!(counted.tokens > 0);
    assert!(!counted.tokenizer.is_empty());
    let count: litellm_protocol::messages::CountTokensRequest = serde_json::from_value(
        json!({"model": "local", "messages": [{"role": "user", "content": "hello there"}]}),
    )
    .unwrap();
    assert!(data.count_tokens(&count).await.unwrap().input_tokens > 0);

    // encode / decode: tokenize then detokenize gives the text back.
    let tokens = utils
        .tokenize(&json!({"model": "local", "text": "hello there"}))
        .await
        .unwrap();
    let ids = tokens["tokens"].clone();
    assert!(
        ids.as_array().is_some_and(|ids| !ids.is_empty()),
        "{tokens}"
    );
    let text = utils
        .detokenize(&json!({"model": "local", "tokens": ids}))
        .await
        .unwrap();
    assert_eq!(text["text"], "hello there", "{text}");

    // completion_cost: priced from the gateway's catalog.
    let cost = utils
        .cost(&json!({"model": "local",
                      "usage": {"prompt_tokens": 1000, "completion_tokens": 1000}}))
        .await
        .unwrap();
    assert!(cost.to_string().contains("cost"), "{cost}");

    // get_supported_openai_params and get_optional_params.
    let params = utils.supported_params("local", None).await.unwrap();
    assert_eq!(params.model, "local");
    assert!(params.union.iter().any(|name| name == "max_tokens"), "{params:?}");
    let transform: TransformRequest = serde_json::from_value(json!({
        "model": "local", "max_tokens": 7,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    let preview = utils.transform_request(&transform).await;
    // The preview needs the transform_debug capability (design 8.27.2); a plain key is refused
    // with 403 by the served route, never a 404 of an unserved path.
    assert!(
        matches!(preview, Err(litellm_client::ClientError::Forbidden(_))),
        "{preview:?}"
    );

    assert!(
        upstream.requests().is_empty(),
        "no utility call reaches the provider"
    );
    let billed: i64 = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM billing_operations"#)
        .fetch_one(gateway.pool())
        .await
        .unwrap();
    assert_eq!(billed, 0, "no utility call is billed");

    // register_model, validate_environment, health_check: the management endpoints.
    let admin = ClientBuilder::new(base)
        .auth(Auth::Bearer(SecretValue::new(MASTER)))
        .build()
        .unwrap();
    let write = WriteOptions::default();
    let bootstrap = json!({"email": ADMIN_EMAIL, "password": "initial-admin-password"});
    admin
        .admin()
        .send(
            http::Method::POST,
            "/admin/v1/bootstrap",
            Some(&bootstrap),
            &write,
        )
        .await
        .unwrap();
    for path in ["/admin/v1/price-overrides", "/admin/v1/catalog-versions"] {
        admin
            .admin()
            .send(http::Method::GET, path, None, &write)
            .await
            .unwrap_or_else(|error| panic!("{path}: {error}"));
    }
    let deployment: uuid::Uuid = sqlx::query_scalar!("SELECT id FROM deployments LIMIT 1")
        .fetch_one(gateway.pool())
        .await
        .unwrap();
    let deployment = litellm_domain::ids::DeploymentId::new(
        litellm_infra_postgres::ids::from_uuid(deployment),
    )
    .to_string();
    let (saved, _) = admin
        .admin()
        .send(
            http::Method::GET,
            &format!("/admin/v1/deployments/{deployment}"),
            None,
            &write,
        )
        .await
        .unwrap();
    let (tested, _) = admin
        .admin()
        .send(
            http::Method::POST,
            &format!("/admin/v1/deployments/{deployment}/test-connection"),
            None,
            &write,
        )
        .await
        .unwrap();
    assert!(tested.is_object(), "{tested}");
    let draft = json!({ "provider": "ollama", "endpoint": saved["endpoint"] });
    let (drafted, _) = admin
        .admin()
        .send(
            http::Method::POST,
            "/admin/v1/deployments:test-connection",
            Some(&draft),
            &write,
        )
        .await
        .unwrap();
    assert!(drafted.is_object(), "{drafted}");
    assert!(
        !upstream.requests().is_empty(),
        "the connection tests reached the upstream"
    );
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
