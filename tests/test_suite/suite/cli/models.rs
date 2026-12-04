//! `litellm models` and `litellm model-groups`: the seed file the server imports at startup is
//! read by the same parser, and the commands round trip against a real management API.

use litellm_app::config::seed::parse_seed as server_parse_seed;
use litellm_cli::cmd::models::parse_seed as cli_parse_seed;
use serde_json::{Value, json};
use serial_test::serial;

use super::login_e2e::Gateway;
use super::{Home, run_cli, stderr, stdout};
use crate::client::fixture::{Reply, Script};
use crate::server::p6_wiring::MASTER;

const API_KEY: &str = "sk-seed-plaintext-secret-9";
const MASTER_KEY: &[(&str, &str)] = &[("LITELLM_API_KEY", MASTER)];

/// One credential, one model group and two deployments (one bound to the credential, one
/// disabled), in the format of the server's seed file.
fn seed_text() -> String {
    format!(
        r#"
[[credentials]]
name = "openai-main"
kind = "api_key"
payload = {{ api_key = "{API_KEY}" }}

[[model_groups]]
name = "gpt-4o"

[[deployments]]
model_group = "gpt-4o"
provider = "openai"
endpoint = {{ kind = "url", base_url = "https://api.openai.com/v1" }}
upstream_model = "gpt-4o"
credential = "openai-main"

[[deployments]]
model_group = "gpt-4o"
provider = "azure"
endpoint = {{ kind = "url", base_url = "https://example.openai.azure.com" }}
upstream_model = "gpt4o"
enabled = false
"#
    )
}

#[test]
fn seed_parse_agrees_with_server_parse_seed_on_the_same_fixture() {
    let text = seed_text();
    let server = server_parse_seed(&text).unwrap();
    let cli = cli_parse_seed(&text).unwrap();
    let credentials = |names: &[litellm_util::seed::SeedCredential]| {
        names
            .iter()
            .map(|c| (c.name.clone(), c.kind.clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        credentials(&server.credentials),
        credentials(&cli.credentials)
    );
    assert_eq!(
        server
            .model_groups
            .iter()
            .map(|g| g.name.as_str())
            .collect::<Vec<_>>(),
        cli.model_groups
            .iter()
            .map(|g| g.name.as_str())
            .collect::<Vec<_>>()
    );
    let server_deployments: Vec<_> = server
        .deployments
        .iter()
        .map(|d| {
            (
                &d.model_group,
                &d.provider,
                &d.upstream_model,
                &d.credential,
                d.enabled,
            )
        })
        .collect();
    let cli_deployments: Vec<_> = cli
        .deployments
        .iter()
        .map(|d| {
            (
                &d.model_group,
                &d.provider,
                &d.upstream_model,
                &d.credential,
                d.enabled,
            )
        })
        .collect();
    assert_eq!(server_deployments.len(), 2);
    assert_eq!(server_deployments, cli_deployments);
}

#[test]
fn seed_errors_are_the_servers_errors_and_never_quote_a_value() {
    let unknown_keys = [
        "bogus = 1\n",
        "[[credentials]]\nname = \"c\"\nkind = \"api_key\"\npayload = {}\nbogus = 1\n",
        "[[model_groups]]\nname = \"g\"\nbogus = 1\n",
        "[[deployments]]\nmodel_group = \"g\"\nprovider = \"p\"\nendpoint = { kind = \"url\", base_url = \"https://x.example\" }\nupstream_model = \"m\"\nbogus = 1\n",
    ];
    let type_error = "[[credentials]]\nname = \"c\"\nkind = 1234567\npayload = {}\n";
    for text in unknown_keys
        .iter()
        .copied()
        .chain([type_error, "not toml ["])
    {
        let server = server_parse_seed(text).unwrap_err().to_string();
        let cli = cli_parse_seed(text).unwrap_err().message;
        assert_eq!(server, cli, "the same file is refused with the same words");
        assert!(server.contains("(line "), "{server}");
    }
    let message = cli_parse_seed(type_error).unwrap_err().message;
    assert!(!message.contains("1234567"), "{message}");
}

#[tokio::test]
async fn import_unknown_keys_are_rejected_like_the_server() {
    let script = Script::start(|_| Reply::json(200, "{}")).await;
    let home = Home::new("cli_models_import_unknown_keys");
    let file = home.root.join("seed.toml");
    std::fs::write(&file, format!("{}\nbogus = 1\n", seed_text())).unwrap();
    let output = run_cli(
        &home,
        script.url().as_str(),
        MASTER_KEY,
        None,
        &["models", "import", file.to_str().unwrap()],
    )
    .await;
    assert_eq!(output.status.code(), Some(2), "{}", stderr(&output));
    assert!(stderr(&output).contains("invalid seed file"));
    assert!(
        !stderr(&output).contains(API_KEY) && !stdout(&output).contains(API_KEY),
        "the secret of the seed stayed out of the output"
    );
    assert!(
        script.seen().is_empty(),
        "a refused seed sends nothing to the gateway"
    );
}

fn items(output: &std::process::Output) -> Vec<Value> {
    let reply: Value = serde_json::from_str(&stdout(output)).unwrap();
    reply
        .as_array()
        .cloned()
        .unwrap_or_else(|| panic!("a list is printed as a JSON array: {reply}"))
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn add_then_list_then_delete_roundtrip() {
    let gateway = Gateway::with_master_key("cli_models_roundtrip").await;
    gateway.bootstrap().await;
    let home = Home::new("cli_models_roundtrip_home");
    let base = gateway.base.as_str();
    let (status, group) = gateway
        .master(
            "POST",
            "/admin/v1/model-groups",
            &json!({"name": "cli-group"}),
        )
        .await;
    assert_eq!(status, 201, "{group}");

    let credential = run_cli(
        &home,
        base,
        MASTER_KEY,
        Some(&json!({"name": "c", "kind": "api_key", "payload": {"api_key": API_KEY}}).to_string()),
        &["credentials", "create", "--from-stdin"],
    )
    .await;
    assert!(credential.status.success(), "{}", stderr(&credential));
    let credential: Value = serde_json::from_str(&stdout(&credential)).unwrap();
    assert!(!credential.to_string().contains(API_KEY));

    let deployment = json!({
        "group_id": group["id"],
        "provider": "openai",
        "endpoint": {"kind": "url", "base_url": "https://api.example.com"},
        "upstream_model": "gpt-test",
        "credential_id": credential["id"],
    });
    let added = run_cli(
        &home,
        base,
        MASTER_KEY,
        Some(&deployment.to_string()),
        &["models", "add", "-"],
    )
    .await;
    assert!(added.status.success(), "{}", stderr(&added));
    let created: Value = serde_json::from_str(&stdout(&added)).unwrap();
    let id = created["id"].as_str().unwrap().to_owned();
    assert_eq!(created["credential_id"], credential["id"]);

    let listed = run_cli(&home, base, MASTER_KEY, None, &["models", "list"]).await;
    assert!(listed.status.success(), "{}", stderr(&listed));
    let rows = items(&listed);
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0]["id"], json!(id));
    let got = run_cli(&home, base, MASTER_KEY, None, &["models", "get", &id]).await;
    assert!(got.status.success(), "{}", stderr(&got));
    let groups = run_cli(&home, base, MASTER_KEY, None, &["model-groups", "list"]).await;
    assert!(groups.status.success(), "{}", stderr(&groups));
    assert!(items(&groups).iter().any(|g| g["id"] == group["id"]));
    for output in [&added, &listed, &got, &groups] {
        assert!(
            !stdout(output).contains(API_KEY) && !stderr(output).contains(API_KEY),
            "a deployment names its credential by id, never by value"
        );
    }

    let deleted = run_cli(&home, base, MASTER_KEY, None, &["models", "delete", &id]).await;
    assert!(deleted.status.success(), "{}", stderr(&deleted));
    let after = run_cli(&home, base, MASTER_KEY, None, &["models", "list"]).await;
    assert!(items(&after).is_empty());
    let gone = run_cli(&home, base, MASTER_KEY, None, &["models", "get", &id]).await;
    assert_eq!(gone.status.code(), Some(5), "{}", stderr(&gone));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn import_creates_the_seed_and_never_prints_the_secret() {
    let gateway = Gateway::with_master_key("cli_models_import").await;
    gateway.bootstrap().await;
    let home = Home::new("cli_models_import_home");
    let base = gateway.base.as_str();
    let file = home.root.join("seed.toml");
    std::fs::write(&file, seed_text()).unwrap();
    let imported = run_cli(
        &home,
        base,
        MASTER_KEY,
        None,
        &["models", "import", file.to_str().unwrap()],
    )
    .await;
    assert!(imported.status.success(), "{}", stderr(&imported));
    let counts: Value = serde_json::from_str(&stdout(&imported)).unwrap();
    assert_eq!(
        counts,
        json!({"credentials": 1, "model_groups": 1, "deployments": 2})
    );

    let listed = run_cli(&home, base, MASTER_KEY, None, &["models", "list"]).await;
    let rows = items(&listed);
    assert_eq!(rows.len(), 2, "{rows:?}");
    let mut states: Vec<&str> = rows.iter().filter_map(|r| r["state"].as_str()).collect();
    states.sort_unstable();
    assert_eq!(states, ["disabled", "enabled"]);
    let credentials = run_cli(&home, base, MASTER_KEY, None, &["credentials", "list"]).await;
    assert_eq!(items(&credentials).len(), 1);
    for output in [&imported, &listed, &credentials] {
        assert!(
            !stdout(output).contains(API_KEY) && !stderr(output).contains(API_KEY),
            "the secret of the seed stayed out of the output"
        );
    }
}
