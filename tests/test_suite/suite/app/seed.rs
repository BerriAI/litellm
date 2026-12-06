use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use litellm_app::config::seed::{
    SeedDocument, SeedError, SeedImporter, check_video_deployments, parse_seed, seed_sha256,
    validate,
};
use litellm_app::secrets::{CredentialService, PlaintextCache};
use litellm_domain::credential::{CredentialError, CredentialKind, parse_payload};
use litellm_domain::ids::InstanceId;
use litellm_domain::router::policy::{Endpoint, PolicyError};
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::seed::PgSeedRepo;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_secrets::KeyRing;
use litellm_ports::config::{SeedOutcome, SeedRepoError, SnapshotSource};
use litellm_ports::secrets::{KekId, KekStore};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use sqlx::PgPool;
use ulid::Ulid;
use url::Url;

use crate::support::{LogBuf, bounded};

const KEK: &str = "kek-1";

fn kek(id: &str) -> KekId {
    KekId(id.to_owned())
}

fn material() -> String {
    let mut bytes = [0u8; 32];
    OsRng.fill_bytes(&mut bytes);
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn ring(id: &str, material: &str) -> KeyRing {
    KeyRing::from_material(kek(id), SecretValue::new(material.to_owned())).unwrap()
}

/// Two credentials (one with a `secret://` reference, allowed in the global scope), one model
/// group, two deployments (one bound to a credential, one disabled).
fn seed_text(api_key: &str) -> String {
    format!(
        r#"
[[credentials]]
name = "openai-main"
kind = "api_key"
payload = {{ api_key = "{api_key}" }}

[[credentials]]
name = "bedrock"
kind = "aws"
payload = {{ access_key_id = "AKIAEXAMPLE", secret_access_key = "secret://env/SEED_AWS_SECRET" }}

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

struct Harness {
    db: TestDb,
    pool: PgPool,
    pools: PgPools,
    material: String,
    importer: SeedImporter<PgSeedRepo, KeyRing>,
}

async fn harness(case: &str) -> Harness {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let cfg = PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-seed-pools".to_owned(),
        close_timeout: Duration::from_secs(30),
    };
    let pools = PgPools::connect(&cfg).await.unwrap();
    // Imports are accepted only under the active KEK (D42).
    PgKekStore::new(&pools).initialize(&kek(KEK)).await.unwrap();
    let material = material();
    let importer = SeedImporter::new(PgSeedRepo::new(&pools), ring(KEK, &material));
    Harness {
        db,
        pool,
        pools,
        material,
        importer,
    }
}

impl Harness {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    async fn import(&self, text: &str) -> Result<SeedOutcome, SeedError> {
        self.importer
            .import(text, &kek(KEK), InstanceId::new(Ulid::new()))
            .await
    }

    /// Rows of credentials, model groups, deployments and seed imports.
    async fn counts(&self) -> (i64, i64, i64, i64) {
        let credentials = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM credentials"#)
            .fetch_one(&self.pool)
            .await
            .unwrap();
        let groups = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM model_groups"#)
            .fetch_one(&self.pool)
            .await
            .unwrap();
        let deployments = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM deployments"#)
            .fetch_one(&self.pool)
            .await
            .unwrap();
        let imports = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM seed_imports"#)
            .fetch_one(&self.pool)
            .await
            .unwrap();
        (credentials, groups, deployments, imports)
    }

    async fn global_revision(&self) -> i64 {
        sqlx::query_scalar!("SELECT revision FROM config_revision WHERE org_id IS NULL")
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }
}

fn parsed(text: &str) -> SeedDocument {
    parse_seed(text).unwrap()
}

fn rejected(text: &str) -> SeedError {
    validate(&parsed(text)).unwrap_err()
}

#[test]
fn validation_errors() {
    let group = "[[model_groups]]\nname = \"g\"\n";
    let credential =
        "[[credentials]]\nname = \"c\"\nkind = \"api_key\"\npayload = { api_key = \"sk-x\" }\n";

    let unknown_group = format!(
        "{group}[[deployments]]\nmodel_group = \"nope\"\nprovider = \"openai\"\nendpoint = {{ kind = \"url\", base_url = \"https://a.example\" }}\nupstream_model = \"m\"\n"
    );
    assert_eq!(
        rejected(&unknown_group),
        SeedError::UnknownReference {
            kind: "model_group",
            name: "nope".to_owned()
        }
    );

    let unknown_credential = format!(
        "{group}[[deployments]]\nmodel_group = \"g\"\nprovider = \"openai\"\nendpoint = {{ kind = \"url\", base_url = \"https://a.example\" }}\nupstream_model = \"m\"\ncredential = \"ghost\"\n"
    );
    assert_eq!(
        rejected(&unknown_credential),
        SeedError::UnknownReference {
            kind: "credential",
            name: "ghost".to_owned()
        }
    );

    assert_eq!(
        rejected(&format!("{credential}{credential}")),
        SeedError::DuplicateName {
            kind: "credential",
            name: "c".to_owned()
        }
    );
    assert_eq!(
        rejected(&format!("{group}{group}")),
        SeedError::DuplicateName {
            kind: "model_group",
            name: "g".to_owned()
        }
    );

    let capture_in_exact = format!(
        "{group}[[deployments]]\nmodel_group = \"g\"\nprovider = \"openai\"\nendpoint = {{ kind = \"url\", base_url = \"https://a.example\" }}\nupstream_model = \"{{capture}}\"\n"
    );
    assert_eq!(
        rejected(&capture_in_exact),
        SeedError::InvalidDeployment {
            model_group: "g".to_owned(),
            error: PolicyError::UpstreamModel
        }
    );
    let k8s_without_cidrs = format!(
        "{group}[[deployments]]\nmodel_group = \"g\"\nprovider = \"openai\"\nupstream_model = \"m\"\nendpoint = {{ kind = \"k8s_service\", scheme = \"http\", service_host = \"vllm.ns.svc\", port = 8000, allowed_cidrs = [] }}\n"
    );
    assert_eq!(
        rejected(&k8s_without_cidrs),
        SeedError::InvalidDeployment {
            model_group: "g".to_owned(),
            error: PolicyError::K8sNoCidrs
        }
    );

    let unbalanced_aws = "[[credentials]]\nname = \"bedrock\"\nkind = \"aws\"\npayload = { access_key_id = \"AKIAX\" }\n";
    assert_eq!(
        rejected(unbalanced_aws),
        SeedError::Credential {
            name: "bedrock".to_owned(),
            error: CredentialError::AwsKeyPair
        }
    );

    let secret = "leaky-secret-value-1234";
    let bad_payload = format!(
        "[[credentials]]\nname = \"bad\"\nkind = \"api_key\"\npayload = {{ api_key = \"{secret}\", extra = 1 }}\n"
    );
    let error = rejected(&bad_payload);
    assert!(
        matches!(&error, SeedError::Credential { name, error: CredentialError::Json(_) } if name == "bad"),
        "{error:?}"
    );
    assert!(error.to_string().contains("`bad`"), "{error}");
    assert!(!error.to_string().contains(secret), "{error}");
    assert!(!format!("{error:?}").contains(secret), "{error:?}");
    assert!(!format!("{:?}", parsed(&bad_payload)).contains(secret));
}

#[test]
fn secrets_in_kind_or_payload_never_reach_errors() {
    let secret = "sk-live-leaky-1234567890";
    for text in [
        format!("[[credentials]]\nname = \"c\"\nkind = \"api_key\"\npayload = \"{secret}\"\n"),
        format!(
            "[[credentials]]\nname = \"c\"\nkind = \"{secret}\"\npayload = {{ api_key = \"x\" }}\n"
        ),
        format!(
            "[[credentials]]\nname = \"c\"\nkind = 7\npayload = {{ api_key = \"{secret}\" }}\n"
        ),
    ] {
        let error = match parse_seed(&text) {
            Ok(doc) => validate(&doc).unwrap_err(),
            Err(error) => error,
        };
        let shown = format!("{error} {error:?}");
        assert!(!shown.contains(secret), "{shown}");
    }
    let error = rejected(&format!(
        "[[credentials]]\nname = \"c\"\nkind = \"api_key\"\npayload = \"{secret}\"\n"
    ));
    assert!(
        matches!(&error, SeedError::Credential { name, .. } if name == "c"),
        "{error:?}"
    );
    let error = rejected(&format!(
        "[[credentials]]\nname = \"c\"\nkind = \"{secret}\"\npayload = {{}}\n"
    ));
    assert!(
        matches!(&error, SeedError::Credential { name, .. } if name == "c"),
        "{error:?}"
    );
}

#[test]
fn parse_errors_never_quote_the_file() {
    let secret = "leaky-secret-value-5678";
    let text = format!(
        "[[credentials]]\nname = \"c\"\nkind = \"api_key\"\npayload = {{ api_key = \"{secret}\" }}\nbogus = 1\n"
    );
    let Err(error) = parse_seed(&text) else {
        panic!("an unknown key must be rejected");
    };
    let SeedError::Toml(message) = &error else {
        panic!("expected a TOML error, got {error:?}");
    };
    assert!(message.contains("bogus"), "{message}");
    assert!(message.contains("line"), "{message}");
    assert!(!format!("{error} {error:?}").contains(secret));
    assert!(matches!(parse_seed("not toml ["), Err(SeedError::Toml(_))));
}

#[test]
fn seed_sha256_is_the_hex_digest_of_the_bytes() {
    assert_eq!(
        seed_sha256("abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[tokio::test]
async fn same_seed_twice_imports_once() {
    bounded(async {
        let h = harness("seed_twice").await;
        let text = seed_text("sk-seed-one");
        let before = h.global_revision().await;

        assert_eq!(h.import(&text).await.unwrap(), SeedOutcome::Imported);
        assert_eq!(h.counts().await, (2, 1, 2, 1));
        assert_eq!(h.global_revision().await, before + 1);
        let stored = sqlx::query_scalar!("SELECT seed_sha256 FROM seed_imports")
            .fetch_one(&h.pool)
            .await
            .unwrap();
        assert_eq!(stored, seed_sha256(&text));

        assert_eq!(h.import(&text).await.unwrap(), SeedOutcome::AlreadyImported);
        assert_eq!(h.counts().await, (2, 1, 2, 1));
        assert_eq!(h.global_revision().await, before + 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn different_seed_after_init_is_ignored() {
    bounded(async {
        let logs = LogBuf::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .finish();
        let _guard = litellm_test_suite::spans::set_thread_default(subscriber);

        let h = harness("seed_ignored").await;
        let first = seed_text("sk-seed-first");
        let second = seed_text("sk-seed-second");
        h.import(&first).await.unwrap();
        let revision = h.global_revision().await;

        let outcome = h.import(&second).await.unwrap();
        assert_eq!(
            outcome,
            SeedOutcome::IgnoredDbInitialized {
                existing: seed_sha256(&first)
            }
        );
        assert_eq!(h.counts().await, (2, 1, 2, 1));
        assert_eq!(h.global_revision().await, revision);

        let text = logs.text();
        let warn = text
            .lines()
            .find(|l| l.contains("seed_ignored_db_initialized"))
            .unwrap_or_else(|| panic!("no seed_ignored_db_initialized in {text}"));
        assert!(warn.contains("WARN"), "{warn}");
        assert!(warn.contains(&seed_sha256(&first)), "{warn}");
        assert!(warn.contains(&seed_sha256(&second)), "{warn}");
        for secret in ["sk-seed-first", "sk-seed-second", "SEED_AWS_SECRET"] {
            assert!(!text.contains(secret), "{secret} reached the log");
        }
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn seeded_credentials_open_with_active_kek() {
    bounded(async {
        let h = harness("seed_open").await;
        let text = seed_text("sk-seed-open");
        h.import(&text).await.unwrap();

        let source = PgSnapshotSource::new(
            &h.pools,
            SecretValue::new(h.db.url()),
            format!("litellm-test-seed-{}", Ulid::new()),
        );
        let global = source.load_full().await.unwrap().global;
        let service = CredentialService::new(
            PgCredentialRepo::new(&h.pools),
            ring(KEK, &h.material),
            Arc::new(PlaintextCache::new(Duration::from_secs(300), 1_000)),
        );
        let doc = parsed(&text);
        assert_eq!(global.credentials.len(), doc.credentials.len());
        for seed in &doc.credentials {
            let row = global
                .credentials
                .iter()
                .find(|r| r.name == seed.name)
                .unwrap();
            assert_eq!(row.owner_org, None);
            let kind = CredentialKind::from_str(&seed.kind).unwrap();
            assert_eq!(row.kind, kind);
            assert_eq!(row.sealed.kek_id, kek(KEK));
            let expected =
                parse_payload(kind, &serde_json::to_vec(&seed.payload).unwrap()).unwrap();
            assert_eq!(service.open(row).await.unwrap(), expected);
        }

        assert_eq!(global.model_groups.len(), 1);
        let group = &global.model_groups[0];
        assert_eq!((group.name.as_str(), group.owner_org), ("gpt-4o", None));
        assert_eq!(global.deployments.len(), 2);
        let openai_credential = global
            .credentials
            .iter()
            .find(|r| r.name == "openai-main")
            .unwrap()
            .id;
        for deployment in &global.deployments {
            assert_eq!(deployment.model_group_id, group.id);
            match deployment.provider.as_str() {
                "openai" => {
                    assert_eq!(deployment.credential_id, Some(openai_credential));
                    assert!(deployment.enabled);
                    assert_eq!(
                        deployment.endpoint,
                        Endpoint::Url {
                            base_url: Url::parse("https://api.openai.com/v1").unwrap()
                        }
                    );
                    assert_eq!(deployment.upstream_model, "gpt-4o");
                }
                "azure" => {
                    assert_eq!(deployment.credential_id, None);
                    assert!(!deployment.enabled);
                    assert_eq!(deployment.upstream_model, "gpt4o");
                }
                other => panic!("unexpected provider {other}"),
            }
        }
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn import_under_a_stale_kek_writes_nothing() {
    bounded(async {
        let h = harness("seed_stale_kek").await;
        let other = material();
        let importer = SeedImporter::new(PgSeedRepo::new(&h.pools), ring("kek-2", &other));
        let before = h.global_revision().await;

        let error = importer
            .import(
                &seed_text("sk-seed-stale"),
                &kek("kek-2"),
                InstanceId::new(Ulid::new()),
            )
            .await
            .unwrap_err();

        assert_eq!(error, SeedError::Repo(SeedRepoError::StaleKek));
        assert_eq!(h.counts().await, (0, 0, 0, 0));
        assert_eq!(h.global_revision().await, before);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn pre_existing_names_are_a_conflict_and_roll_back() {
    bounded(async {
        let h = harness("seed_conflict").await;
        let text = seed_text("sk-seed-conflict");
        let group = Ulid::new();
        sqlx::query!(
            "INSERT INTO model_groups (id, name) VALUES ($1, 'gpt-4o')",
            litellm_infra_postgres::ids::to_uuid(group)
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let error = h.import(&text).await.unwrap_err();
        assert_eq!(
            error,
            SeedError::Repo(SeedRepoError::NameConflict {
                kind: "model_group",
                name: "gpt-4o".to_owned()
            })
        );
        // The credentials written before the conflict were rolled back.
        assert_eq!(h.counts().await, (0, 1, 0, 0));

        sqlx::query!(
            "DELETE FROM model_groups WHERE id = $1",
            litellm_infra_postgres::ids::to_uuid(group)
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let service = CredentialService::new(
            PgCredentialRepo::new(&h.pools),
            ring(KEK, &h.material),
            Arc::new(PlaintextCache::new(Duration::from_secs(300), 1_000)),
        );
        service
            .create(
                litellm_ports::config::ConfigScope::Global,
                None,
                "openai-main",
                CredentialKind::ApiKey,
                br#"{"api_key":"sk-existing"}"#,
                Vec::new(),
                &kek(KEK),
            )
            .await
            .unwrap();
        let error = h.import(&text).await.unwrap_err();
        assert_eq!(
            error,
            SeedError::Repo(SeedRepoError::NameConflict {
                kind: "credential",
                name: "openai-main".to_owned()
            })
        );
        assert_eq!(h.counts().await, (1, 0, 0, 0));
        h.close().await;
    })
    .await;
}

/// A seed deployment of a model the embedded catalog prices for video seconds must declare
/// `failed_job_billing` (user ruling 76); a chat model needs none, and an unknown value is refused
/// by the structural checks.
#[test]
fn seed_video_deployment_without_failed_job_billing_is_refused() {
    let catalog = litellm_infra_catalog::embedded::document().unwrap();
    let deployment = |model: &str, billing: &str| {
        parsed(&format!(
            "[[model_groups]]\nname = \"g\"\n[[deployments]]\nmodel_group = \"g\"\nprovider = \"openai\"\nendpoint = {{ kind = \"url\", base_url = \"https://a.example\" }}\nupstream_model = \"{model}\"\n{billing}"
        ))
    };
    assert_eq!(
        check_video_deployments(&deployment("sora-2", ""), &catalog),
        Err(SeedError::InvalidDeployment {
            model_group: "g".to_owned(),
            error: PolicyError::FailedJobBillingUndeclared,
        })
    );
    for declared in ["charged", "free"] {
        let doc = deployment("sora-2", &format!("failed_job_billing = \"{declared}\"\n"));
        validate(&doc).unwrap();
        check_video_deployments(&doc, &catalog).unwrap();
    }
    check_video_deployments(&deployment("gpt-4o", ""), &catalog).unwrap();
    assert_eq!(
        validate(&deployment(
            "sora-2",
            "failed_job_billing = \"sometimes\"\n"
        )),
        Err(SeedError::InvalidDeployment {
            model_group: "g".to_owned(),
            error: PolicyError::FailedJobBillingValue,
        })
    );
}
