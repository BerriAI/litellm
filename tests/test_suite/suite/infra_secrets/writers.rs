//! Write side of the secret backends (plan Task 71, OD-12). Real HTTP against a loopback
//! server that answers with the response shapes documented by each vendor:
//! - Vault KV v2 create/update secret:
//!   https://developer.hashicorp.com/vault/api-docs/secret/kv/kv-v2#create-update-secret
//! - AWS Secrets Manager CreateSecret and PutSecretValue:
//!   https://docs.aws.amazon.com/secretsmanager/latest/apireference/API_CreateSecret.html
//!   https://docs.aws.amazon.com/secretsmanager/latest/apireference/API_PutSecretValue.html
//! - Azure Key Vault Set Secret:
//!   https://learn.microsoft.com/en-us/rest/api/keyvault/secrets/set-secret/set-secret
//! - GCP Secret Manager secrets.create and secrets.addVersion:
//!   https://cloud.google.com/secret-manager/docs/reference/rest/v1/projects.secrets/create
//!   https://cloud.google.com/secret-manager/docs/reference/rest/v1/projects.secrets/addVersion
//!
//! Live tests need real accounts and are gated by `live::require` (D2, D31).

use std::collections::BTreeMap;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use litellm_domain::key_storage::BackendSettings;
use litellm_infra_http::UrlPolicy;
use litellm_infra_secrets::backends::Transport;
use litellm_infra_secrets::backends::vault::{Vault, VaultCredentials};
use litellm_infra_secrets::writers::{self, ExternalSecretWriter};
use litellm_ports::secrets::{SecretWriteError, SecretWriter, StorageTarget};
use litellm_test_suite::live;
use litellm_util::secret::SecretValue;

use super::live_cloud::{Canned, Recorded, Server, canned, header, http_clients, loopback_policy};
use crate::infra_cloud_auth::suite_auth;

const REGION: &str = "us-east-1";
const PLAINTEXT: &str = "sk-plaintext-of-an-issued-key";
const TOKEN: &str = "writer-token";

fn transport() -> Transport {
    Transport::new(http_clients(), loopback_policy())
}

fn value() -> SecretValue {
    SecretValue::new(PLAINTEXT)
}

fn body_json(hit: &Recorded) -> serde_json::Value {
    serde_json::from_slice(&hit.body).unwrap()
}

fn vault_at(addr: &url::Url) -> Vault {
    Vault::with_credentials(
        addr.clone(),
        Some("team-a"),
        VaultCredentials::Token(SecretValue::new(TOKEN)),
    )
    .unwrap()
}

fn assert_never_names(err: &SecretWriteError, server: &Server) {
    let port = server.url().port().unwrap().to_string();
    for text in [err.to_string(), format!("{err:?}")] {
        for needle in [PLAINTEXT, TOKEN, "127.0.0.1", port.as_str()] {
            assert!(!text.contains(needle), "error names {needle}: {text}");
        }
    }
}

#[tokio::test]
async fn vault_writes_a_kv2_version_with_token_and_namespace() {
    let server = Server::start(|_| canned(200, r#"{"data":{"version":1}}"#)).await;
    let vault = vault_at(&server.url());
    writers::vault::write(
        &transport(),
        &vault,
        "secret",
        "api_key",
        "keys/org/key1",
        &value(),
    )
    .await
    .unwrap();
    let hit = server.only_hit();
    assert_eq!(hit.method, "POST");
    assert_eq!(hit.path_and_query, "/v1/secret/data/keys/org/key1");
    assert_eq!(header(&hit, "x-vault-token"), TOKEN);
    assert_eq!(header(&hit, "x-vault-namespace"), "team-a");
    assert_eq!(
        body_json(&hit),
        serde_json::json!({"data": {"api_key": PLAINTEXT}})
    );
}

#[tokio::test]
async fn vault_refuses_dot_segments_before_any_request() {
    let server = Server::start(|_| canned(200, "{}")).await;
    let vault = vault_at(&server.url());
    for path in ["keys/../admin", "keys//x", ""] {
        let err = writers::vault::write(&transport(), &vault, "secret", "f", path, &value())
            .await
            .unwrap_err();
        assert_eq!(err, SecretWriteError::InvalidTarget, "{path}");
    }
    assert!(server.hits().is_empty());
}

#[tokio::test]
async fn aws_creates_the_secret_signed_for_secretsmanager() {
    let server = Server::start(|_| canned(200, r#"{"ARN":"arn:x","Name":"n"}"#)).await;
    let auth = suite_auth(REGION, None);
    writers::aws_sm::write(
        &transport(),
        &auth,
        &server.url(),
        REGION,
        "keys/key1",
        &value(),
    )
    .await
    .unwrap();
    let hit = server.only_hit();
    assert_eq!(header(&hit, "x-amz-target"), "secretsmanager.CreateSecret");
    assert!(header(&hit, "authorization").contains("/us-east-1/secretsmanager/aws4_request"));
    assert_eq!(
        body_json(&hit),
        serde_json::json!({"Name": "keys/key1", "SecretString": PLAINTEXT})
    );
}

fn aws_exists_then_put(rec: &Recorded) -> Canned {
    match rec.headers["x-amz-target"].to_str().unwrap() {
        "secretsmanager.CreateSecret" => canned(
            400,
            r#"{"__type":"ResourceExistsException","Message":"already exists"}"#,
        ),
        _ => canned(200, r#"{"ARN":"arn:x","VersionId":"v2"}"#),
    }
}

#[tokio::test]
async fn aws_adds_a_version_when_the_secret_exists() {
    let server = Server::start(aws_exists_then_put).await;
    let auth = suite_auth(REGION, None);
    writers::aws_sm::write(
        &transport(),
        &auth,
        &server.url(),
        REGION,
        "keys/key1",
        &value(),
    )
    .await
    .unwrap();
    let hits = server.hits();
    assert_eq!(hits.len(), 2);
    assert_eq!(
        header(&hits[1], "x-amz-target"),
        "secretsmanager.PutSecretValue"
    );
    assert_eq!(
        body_json(&hits[1]),
        serde_json::json!({"SecretId": "keys/key1", "SecretString": PLAINTEXT})
    );
}

#[tokio::test]
async fn aws_error_kinds_map_to_failure_classes() {
    let cases = [
        (
            r#"{"__type":"AccessDeniedException"}"#,
            400,
            SecretWriteError::Denied,
        ),
        (
            r#"{"__type":"InvalidParameterException"}"#,
            400,
            SecretWriteError::Rejected,
        ),
        (
            r#"{"__type":"InternalServiceError"}"#,
            500,
            SecretWriteError::Unavailable,
        ),
    ];
    for (body, status, expected) in cases {
        let server = Server::start(move |_| canned(status, body)).await;
        let auth = suite_auth(REGION, None);
        let err = writers::aws_sm::write(&transport(), &auth, &server.url(), REGION, "n", &value())
            .await
            .unwrap_err();
        assert_eq!(err, expected, "{body}");
        assert_never_names(&err, &server);
    }
}

#[tokio::test]
async fn azure_sets_the_secret_with_a_bearer_token() {
    let server =
        Server::start(|_| canned(200, r#"{"value":"x","id":"https://v/secrets/n/1"}"#)).await;
    writers::azure_kv::write(
        &transport(),
        &server.url(),
        &SecretValue::new(TOKEN),
        "keys-key1",
        &value(),
    )
    .await
    .unwrap();
    let hit = server.only_hit();
    assert_eq!(hit.method, "PUT");
    assert_eq!(hit.path_and_query, "/secrets/keys-key1?api-version=7.4");
    assert_eq!(header(&hit, "authorization"), format!("Bearer {TOKEN}"));
    assert_eq!(body_json(&hit), serde_json::json!({"value": PLAINTEXT}));
}

#[tokio::test]
async fn azure_refuses_names_it_cannot_hold_before_any_request() {
    let server = Server::start(|_| canned(200, "{}")).await;
    for name in ["a/b", "a_b", "a.b", ""] {
        let err = writers::azure_kv::write(
            &transport(),
            &server.url(),
            &SecretValue::new(TOKEN),
            name,
            &value(),
        )
        .await
        .unwrap_err();
        assert_eq!(err, SecretWriteError::InvalidTarget, "{name}");
    }
    assert!(server.hits().is_empty());
}

#[tokio::test]
async fn http_statuses_map_to_failure_classes() {
    let cases = [
        (401, SecretWriteError::Denied),
        (403, SecretWriteError::Denied),
        (400, SecretWriteError::Rejected),
        (404, SecretWriteError::Rejected),
        (429, SecretWriteError::Unavailable),
        (503, SecretWriteError::Unavailable),
    ];
    for (status, expected) in cases {
        let server = Server::start(move |_| canned(status, "BODY-MUST-NOT-LEAK")).await;
        let err = writers::azure_kv::write(
            &transport(),
            &server.url(),
            &SecretValue::new(TOKEN),
            "n",
            &value(),
        )
        .await
        .unwrap_err();
        assert_eq!(err, expected, "status {status}");
        assert_never_names(&err, &server);
        assert!(!format!("{err:?}{err}").contains("BODY-MUST-NOT-LEAK"));
    }
}

fn gcp_create_then_add(status_on_create: u16) -> impl Fn(&Recorded) -> Canned + Send + Sync {
    move |rec| {
        if rec.path_and_query.contains(":addVersion") {
            canned(200, r#"{"name":"projects/p/secrets/s/versions/1"}"#)
        } else {
            canned(status_on_create, "{}")
        }
    }
}

#[tokio::test]
async fn gcp_creates_the_secret_then_adds_a_checked_version() {
    let server = Server::start(gcp_create_then_add(200)).await;
    writers::gcp_sm::write(
        &transport(),
        &server.url(),
        &SecretValue::new(TOKEN),
        "proj",
        "keys-key1",
        &value(),
    )
    .await
    .unwrap();
    let hits = server.hits();
    assert_eq!(hits.len(), 2);
    assert_eq!(
        hits[0].path_and_query,
        "/v1/projects/proj/secrets?secretId=keys-key1"
    );
    assert_eq!(header(&hits[0], "authorization"), format!("Bearer {TOKEN}"));
    assert_eq!(
        body_json(&hits[0]),
        serde_json::json!({"replication": {"automatic": {}}})
    );
    assert_eq!(
        hits[1].path_and_query,
        "/v1/projects/proj/secrets/keys-key1:addVersion"
    );
    let payload = body_json(&hits[1])["payload"].clone();
    assert_eq!(payload["data"], STANDARD.encode(PLAINTEXT));
    assert_eq!(
        payload["dataCrc32c"],
        crc32c::crc32c(PLAINTEXT.as_bytes()).to_string()
    );
}

#[tokio::test]
async fn gcp_adds_a_version_when_the_secret_already_exists() {
    let server = Server::start(gcp_create_then_add(409)).await;
    writers::gcp_sm::write(
        &transport(),
        &server.url(),
        &SecretValue::new(TOKEN),
        "proj",
        "keys-key1",
        &value(),
    )
    .await
    .unwrap();
    assert_eq!(server.hits().len(), 2);
}

#[tokio::test]
async fn gcp_stops_when_the_secret_cannot_be_created() {
    let server = Server::start(gcp_create_then_add(403)).await;
    let err = writers::gcp_sm::write(
        &transport(),
        &server.url(),
        &SecretValue::new(TOKEN),
        "proj",
        "s",
        &value(),
    )
    .await
    .unwrap_err();
    assert_eq!(err, SecretWriteError::Denied);
    assert_eq!(server.hits().len(), 1);
}

fn target(server: &Server, settings: BackendSettings, pairs: &[(&str, &str)]) -> StorageTarget {
    StorageTarget {
        settings,
        endpoint: server.url(),
        credentials: pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), SecretValue::new(*v)))
            .collect::<BTreeMap<_, _>>(),
    }
}

fn vault_settings() -> BackendSettings {
    BackendSettings::Vault {
        mount: "secret".to_owned(),
        field: "api_key".to_owned(),
        namespace: None,
    }
}

#[tokio::test]
async fn the_writer_dispatches_vault_with_the_targets_own_token() {
    let server = Server::start(|_| canned(200, "{}")).await;
    let writer = ExternalSecretWriter::new(transport());
    let target = target(&server, vault_settings(), &[("token", TOKEN)]);
    writer.write(&target, "keys/k1", &value()).await.unwrap();
    let hit = server.only_hit();
    assert_eq!(header(&hit, "x-vault-token"), TOKEN);
    assert_eq!(hit.path_and_query, "/v1/secret/data/keys/k1");
}

#[tokio::test]
async fn the_writer_dispatches_aws_with_the_targets_own_static_keys() {
    let server = Server::start(|_| canned(200, "{}")).await;
    let writer = ExternalSecretWriter::new(transport());
    let target = target(
        &server,
        BackendSettings::AwsSm {
            region: REGION.to_owned(),
        },
        &[
            ("access_key_id", "AKIDEXAMPLE"),
            ("secret_access_key", "wJalrXUtnFEMI"),
        ],
    );
    writer.write(&target, "keys/k1", &value()).await.unwrap();
    let hit = server.only_hit();
    assert!(header(&hit, "authorization").contains("Credential=AKIDEXAMPLE/"));
}

#[tokio::test]
async fn missing_credentials_are_an_invalid_target_and_nothing_is_sent() {
    let server = Server::start(|_| canned(200, "{}")).await;
    let writer = ExternalSecretWriter::new(transport());
    let cases = [
        target(&server, vault_settings(), &[]),
        target(&server, vault_settings(), &[("token", "")]),
        target(
            &server,
            BackendSettings::AwsSm {
                region: REGION.to_owned(),
            },
            &[("access_key_id", "AKIDEXAMPLE")],
        ),
        target(
            &server,
            BackendSettings::AzureKv {
                tenant_id: "t".to_owned(),
                client_id: "c".to_owned(),
            },
            &[],
        ),
        target(
            &server,
            BackendSettings::GcpSm {
                project: "p".to_owned(),
            },
            &[("service_account_json", "not json")],
        ),
    ];
    for target in &cases {
        let err = writer.write(target, "keys-k1", &value()).await.unwrap_err();
        assert_eq!(
            err,
            SecretWriteError::InvalidTarget,
            "{:?}",
            target.settings
        );
    }
    assert!(server.hits().is_empty());
}

#[tokio::test]
async fn a_target_cannot_reach_private_hosts_under_the_public_only_policy() {
    let server = Server::start(|_| canned(200, "{}")).await;
    let public_only = Transport::new(http_clients(), UrlPolicy::public_only());
    let writer = ExternalSecretWriter::new(public_only);
    let target = target(&server, vault_settings(), &[("token", TOKEN)]);
    let err = writer
        .write(&target, "keys/k1", &value())
        .await
        .unwrap_err();
    assert_eq!(err, SecretWriteError::Unavailable);
    assert!(server.hits().is_empty());
    assert_never_names(&err, &server);
}

fn random_name() -> String {
    format!(
        "litellm-test-{}",
        ulid::Ulid::new().to_string().to_ascii_lowercase()
    )
}

fn public_writer() -> ExternalSecretWriter {
    ExternalSecretWriter::new(Transport::new(http_clients(), UrlPolicy::public_only()))
}

#[tokio::test]
async fn live_vault_write() {
    let Some(env) = live::require(
        "infra_secrets::writers::live_vault_write",
        &[
            "LITELLM_TEST_VAULT_ADDR",
            "LITELLM_TEST_VAULT_TOKEN",
            "LITELLM_TEST_VAULT_MOUNT",
        ],
    )
    .unwrap() else {
        return;
    };
    let vault = Vault::with_credentials(
        env["LITELLM_TEST_VAULT_ADDR"].parse().unwrap(),
        None,
        VaultCredentials::Token(SecretValue::new(env["LITELLM_TEST_VAULT_TOKEN"].clone())),
    )
    .unwrap();
    let path = format!("litellm-test/{}", random_name());
    writers::vault::write(
        &transport(),
        &vault,
        &env["LITELLM_TEST_VAULT_MOUNT"],
        "api_key",
        &path,
        &value(),
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn live_aws_write() {
    let Some(env) = live::require(
        "infra_secrets::writers::live_aws_write",
        &[
            "LITELLM_TEST_AWS_REGION",
            "LITELLM_TEST_AWS_ACCESS_KEY_ID",
            "LITELLM_TEST_AWS_SECRET_ACCESS_KEY",
        ],
    )
    .unwrap() else {
        return;
    };
    let region = &env["LITELLM_TEST_AWS_REGION"];
    let target = StorageTarget {
        settings: BackendSettings::AwsSm {
            region: region.clone(),
        },
        endpoint: format!("https://secretsmanager.{region}.amazonaws.com/")
            .parse()
            .unwrap(),
        credentials: BTreeMap::from([
            (
                "access_key_id".to_owned(),
                SecretValue::new(env["LITELLM_TEST_AWS_ACCESS_KEY_ID"].clone()),
            ),
            (
                "secret_access_key".to_owned(),
                SecretValue::new(env["LITELLM_TEST_AWS_SECRET_ACCESS_KEY"].clone()),
            ),
        ]),
    };
    public_writer()
        .write(&target, &random_name(), &value())
        .await
        .unwrap();
}

#[tokio::test]
async fn live_azure_write() {
    let Some(env) = live::require(
        "infra_secrets::writers::live_azure_write",
        &[
            "LITELLM_TEST_AZURE_TENANT_ID",
            "LITELLM_TEST_AZURE_CLIENT_ID",
            "LITELLM_TEST_AZURE_CLIENT_SECRET",
            "LITELLM_TEST_AZURE_VAULT",
        ],
    )
    .unwrap() else {
        return;
    };
    let target = StorageTarget {
        settings: BackendSettings::AzureKv {
            tenant_id: env["LITELLM_TEST_AZURE_TENANT_ID"].clone(),
            client_id: env["LITELLM_TEST_AZURE_CLIENT_ID"].clone(),
        },
        endpoint: format!(
            "https://{}.vault.azure.net/",
            env["LITELLM_TEST_AZURE_VAULT"]
        )
        .parse()
        .unwrap(),
        credentials: BTreeMap::from([(
            "client_secret".to_owned(),
            SecretValue::new(env["LITELLM_TEST_AZURE_CLIENT_SECRET"].clone()),
        )]),
    };
    public_writer()
        .write(&target, &random_name(), &value())
        .await
        .unwrap();
}

#[tokio::test]
async fn live_gcp_write() {
    let Some(env) = live::require(
        "infra_secrets::writers::live_gcp_write",
        &["LITELLM_TEST_GCP_PROJECT", "LITELLM_TEST_GCP_SA_JSON"],
    )
    .unwrap() else {
        return;
    };
    let target = StorageTarget {
        settings: BackendSettings::GcpSm {
            project: env["LITELLM_TEST_GCP_PROJECT"].clone(),
        },
        endpoint: "https://secretmanager.googleapis.com/".parse().unwrap(),
        credentials: BTreeMap::from([(
            "service_account_json".to_owned(),
            SecretValue::new(env["LITELLM_TEST_GCP_SA_JSON"].clone()),
        )]),
    };
    public_writer()
        .write(&target, &random_name(), &value())
        .await
        .unwrap();
}
