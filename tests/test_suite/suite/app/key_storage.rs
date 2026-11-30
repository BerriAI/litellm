//! Write of issued virtual keys to an external secret manager (plan Task 71, OD-12; design
//! §16.1 #7). Real PostgreSQL; the secret manager is a recording fake behind `SecretWriter`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_app::UlidGen;
use litellm_app::admin::key_storage::{
    KeyStorage, KeyStorageAdmin, KeyStorageError, TargetRequest,
};
use litellm_app::admin::keys::OwnerRef;
use litellm_app::integrations::{IntegrationSecrets, SecretOpenError};
use litellm_domain::alerting::AlertType;
use litellm_domain::authz::Role;
use litellm_domain::ids::{CredentialId, KeyStorageTargetId};
use litellm_domain::integrations::IntegrationScope;
use litellm_domain::integrations::binding::endpoint_of;
use litellm_domain::keys::parse_key;
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_infra_postgres::auth::PgPrincipalRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::key_storage::PgKeyStorageRepo;
use litellm_ports::alerting::{AlertWriteError, OpsAlert, OpsAlertWriter};
use litellm_ports::auth::PrincipalRepo;
use litellm_ports::integration::IntegrationRecord;
use litellm_ports::keys::KeyIssuedHook;
use litellm_ports::secrets::{SecretWriteError, SecretWriter, StorageTarget};
use litellm_util::secret::SecretValue;
use serde_json::json;
use sqlx::PgPool;
use tracing_subscriber::fmt::format::FmtSpan;
use ulid::Ulid;

use super::keys::{Fx, TestKeys, body, fixture, keys_over, plaintext_rows, request, secret32};
use crate::support::{LogBuf, bounded};

const VAULT_TOKEN: &str = "vault-token-of-the-target";

struct Written {
    path: String,
    value: String,
    committed: bool,
    target: StorageTarget,
}

struct RecordingWriter {
    pool: PgPool,
    writes: Mutex<Vec<Written>>,
    failure: Mutex<Option<SecretWriteError>>,
}

impl SecretWriter for RecordingWriter {
    fn write<'a>(
        &'a self,
        target: &'a StorageTarget,
        path: &'a str,
        value: &'a SecretValue,
    ) -> BoxFuture<'a, Result<(), SecretWriteError>> {
        Box::pin(async move {
            let key = Ulid::from_string(path.rsplit('/').next().unwrap()).unwrap();
            let committed = sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM api_keys WHERE id = $1"#,
                to_uuid(key)
            )
            .fetch_one(&self.pool)
            .await
            .unwrap()
                == 1;
            self.writes
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(Written {
                    path: path.to_owned(),
                    value: value.expose().to_owned(),
                    committed,
                    target: target.clone(),
                });
            match *self.failure.lock().unwrap_or_else(PoisonError::into_inner) {
                Some(error) => Err(error),
                None => Ok(()),
            }
        })
    }
}

impl RecordingWriter {
    fn count(&self) -> usize {
        self.writes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }
}

#[derive(Default)]
struct FakeSecrets {
    open_failure: Mutex<Option<SecretOpenError>>,
    reject_authorize: AtomicBool,
    records: Mutex<Vec<IntegrationRecord>>,
}

impl IntegrationSecrets for FakeSecrets {
    fn authorize<'a>(
        &'a self,
        _: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<(), SecretOpenError>> {
        Box::pin(async move {
            if self.reject_authorize.load(Ordering::SeqCst) {
                Err(SecretOpenError::NotFound)
            } else {
                Ok(())
            }
        })
    }

    fn open<'a>(
        &'a self,
        rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<BTreeMap<String, SecretValue>, SecretOpenError>> {
        Box::pin(async move {
            self.records
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(rec.clone());
            match *self
                .open_failure
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
            {
                Some(error) => Err(error),
                None => Ok(BTreeMap::from([(
                    "token".to_owned(),
                    SecretValue::new(VAULT_TOKEN),
                )])),
            }
        })
    }
}

#[derive(Default)]
struct RecordingOps(Mutex<Vec<OpsAlert>>);

impl OpsAlertWriter for RecordingOps {
    fn emit<'a>(&'a self, alert: &'a OpsAlert) -> BoxFuture<'a, Result<(), AlertWriteError>> {
        Box::pin(async move {
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(alert.clone());
            Ok(())
        })
    }
}

struct World {
    fx: Fx,
    keys: TestKeys,
    admin: KeyStorageAdmin<PgKeyStorageRepo>,
    writer: Arc<RecordingWriter>,
    secrets: Arc<FakeSecrets>,
    ops: Arc<RecordingOps>,
    credential: CredentialId,
    target: KeyStorageTargetId,
}

fn vault_request(credential: CredentialId, id: Option<KeyStorageTargetId>) -> TargetRequest {
    TargetRequest {
        id,
        name: "vault-main".to_owned(),
        settings: json!({"backend": "vault", "mount": "secret", "field": "api_key"}),
        endpoint: "https://vault.example.test/".to_owned(),
        credential,
        path_template: "keys/{org}/{key_id}".to_owned(),
        enabled: true,
    }
}

async fn insert_credential(pool: &PgPool) -> CredentialId {
    let id = CredentialId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO credentials (id, owner_org, name, credential_kind, ciphertext, wrapped_dek, kek_id)
         VALUES ($1, NULL, $2, 'integration_secret', '\\x00'::bytea, '\\x00'::bytea, 'kek')",
        to_uuid(id.ulid()),
        format!("key-storage-{id}")
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn world(case: &str) -> World {
    let fx = fixture(case).await;
    let pool = fx.h.pool.clone();
    let writer = Arc::new(RecordingWriter {
        pool: pool.clone(),
        writes: Mutex::new(Vec::new()),
        failure: Mutex::new(None),
    });
    let secrets = Arc::new(FakeSecrets::default());
    let ops = Arc::new(RecordingOps::default());
    let audit = Arc::new(PgAuditSink::new(&fx.h.pools));
    let repo = PgKeyStorageRepo::new(&fx.h.pools);
    let hook: Arc<dyn KeyIssuedHook> = Arc::new(KeyStorage::new(
        repo.clone(),
        secrets.clone(),
        writer.clone(),
        audit.clone(),
        ops.clone(),
        Arc::new(UlidGen),
    ));
    let keys = keys_over(&fx.h.pools, &fx.clock).with_issued_hook(hook);
    let admin = KeyStorageAdmin::new(repo, secrets.clone(), audit, Arc::new(UlidGen));
    let credential = insert_credential(&pool).await;
    let target = admin
        .put_target(&fx.h.root, vault_request(credential, None))
        .await
        .unwrap();
    World {
        fx,
        keys,
        admin,
        writer,
        secrets,
        ops,
        credential,
        target,
    }
}

impl World {
    async fn opt_in(&self) {
        self.admin
            .enable_org(&self.fx.h.root, self.fx.org, self.target)
            .await
            .unwrap();
    }

    async fn issue(&self, idem: &str) -> litellm_ports::keys::Issued {
        let req = request(self.fx.team, OwnerRef::User(self.fx.owner));
        self.keys
            .create(&self.fx.member, req, idem, &body(idem))
            .await
            .unwrap()
    }

    fn alerts(&self) -> Vec<OpsAlert> {
        self.ops
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    async fn failure_audits(&self) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'key_storage.write_failed'"#
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }
}

fn capture_logs() -> (LogBuf, impl Drop) {
    let logs = LogBuf::default();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(logs.clone())
        .with_ansi(false)
        .with_max_level(tracing::Level::TRACE)
        .with_span_events(FmtSpan::FULL)
        .finish();
    (
        logs,
        litellm_test_suite::spans::set_thread_default(subscriber),
    )
}

#[tokio::test]
async fn plaintext_is_written_after_commit_and_never_logged_or_audited() {
    bounded(async {
        let (logs, _guard) = capture_logs();
        let w = world("ks_written").await;
        w.opt_in().await;
        let issued = w.issue("k1").await;
        let rotated = w
            .keys
            .rotate(&w.fx.member, issued.key, "r1", &body("r1"))
            .await
            .unwrap();

        {
            let writes = w
                .writer
                .writes
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            assert_eq!(writes.len(), 2);
            for (written, key) in writes.iter().zip([&issued, &rotated]) {
                assert!(written.committed, "the key was written before its commit");
                assert_eq!(written.value, key.secret.expose());
                assert_eq!(
                    written.path,
                    format!("keys/{}/{}", w.fx.org.ulid(), key.key.ulid())
                );
                assert_eq!(
                    written.target.endpoint.as_str(),
                    "https://vault.example.test/"
                );
                assert_eq!(written.target.credentials["token"].expose(), VAULT_TOKEN);
            }
        }

        {
            let records = w
                .secrets
                .records
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            assert!(records.iter().all(|r| {
                r.scope == IntegrationScope::Global
                    && r.credential_id == Some(w.credential)
                    && endpoint_of(&r.config)
                        .is_some_and(|u| u.as_str() == "https://vault.example.test/")
            }));
        }

        for key in [&issued, &rotated] {
            let secret = secret32(key);
            assert_eq!(plaintext_rows(&w.fx.h.pool, &secret).await, 0);
            assert!(!logs.text().contains(&secret), "plaintext was logged");
            assert!(!logs.text().contains(key.secret.expose()));
        }
        assert!(!logs.text().contains(VAULT_TOKEN));
        assert!(w.alerts().is_empty());
        assert_eq!(w.failure_audits().await, 0);
    })
    .await;
}

#[tokio::test]
async fn write_failure_keeps_the_issued_key_and_raises_an_alert_and_audit() {
    bounded(async {
        let (logs, _guard) = capture_logs();
        let w = world("ks_failure").await;
        w.opt_in().await;
        *w.writer.failure.lock().unwrap_or_else(PoisonError::into_inner) =
            Some(SecretWriteError::Denied);

        let issued = w.issue("k1").await;

        let state = sqlx::query_scalar!(
            "SELECT state FROM api_keys WHERE id = $1",
            to_uuid(issued.key.ulid())
        )
        .fetch_one(&w.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(state, "active");
        assert_eq!(w.failure_audits().await, 1);
        let audit = sqlx::query!(
            "SELECT target_id, org_id, details FROM audit_log WHERE action = 'key_storage.write_failed'"
        )
        .fetch_one(&w.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(audit.target_id, w.target.to_string());
        assert_eq!(audit.org_id, Some(to_uuid(w.fx.org.ulid())));
        assert_eq!(
            audit.details,
            json!({"key_id": issued.key.to_string(), "class": "denied"})
        );
        let alerts = w.alerts();
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0].alert_type, AlertType::IntegrationMisconfigured);
        assert_eq!(alerts[0].org, Some(w.fx.org));
        assert_eq!(alerts[0].detail["class"], "denied");
        assert_eq!(alerts[0].detail["target"], w.target.to_string());

        let secret = secret32(&issued);
        assert_eq!(plaintext_rows(&w.fx.h.pool, &secret).await, 0);
        assert!(!logs.text().contains(&secret));
        assert!(!format!("{alerts:?}").contains(&secret));
    })
    .await;
}

#[tokio::test]
async fn credential_failures_are_classified_and_the_target_is_not_called() {
    bounded(async {
        let w = world("ks_credential").await;
        w.opt_in().await;
        let cases = [
            (SecretOpenError::Unavailable, "credentials_unavailable"),
            (SecretOpenError::OriginNotAllowed, "credentials_invalid"),
            (SecretOpenError::NotFound, "credentials_invalid"),
        ];
        for (n, (failure, class)) in cases.into_iter().enumerate() {
            *w.secrets
                .open_failure
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(failure);
            let issued = w.issue(&format!("{class}-{n}")).await;
            let last = w.alerts().pop().unwrap();
            assert_eq!(last.detail["class"], class);
            assert_eq!(plaintext_rows(&w.fx.h.pool, &secret32(&issued)).await, 0);
        }
        assert_eq!(w.writer.count(), 0);
        assert_eq!(w.failure_audits().await, 3);
    })
    .await;
}

#[tokio::test]
async fn org_must_opt_in_and_unconfigured_target_is_a_no_op() {
    bounded(async {
        let w = world("ks_optin").await;
        w.issue("before").await;
        assert_eq!(w.writer.count(), 0);

        w.opt_in().await;
        w.issue("during").await;
        assert_eq!(w.writer.count(), 1);

        w.admin.disable_org(&w.fx.h.root, w.fx.org).await.unwrap();
        w.issue("after").await;
        assert_eq!(w.writer.count(), 1);
        assert_eq!(
            w.admin.disable_org(&w.fx.h.root, w.fx.org).await,
            Err(KeyStorageError::NotFound)
        );

        w.opt_in().await;
        let mut off = vault_request(w.credential, Some(w.target));
        off.enabled = false;
        w.admin.put_target(&w.fx.h.root, off).await.unwrap();
        w.issue("disabled-target").await;
        assert_eq!(w.writer.count(), 1);
        assert_eq!(
            w.admin.enable_org(&w.fx.h.root, w.fx.org, w.target).await,
            Err(KeyStorageError::NotFound)
        );
        assert!(w.alerts().is_empty());
        assert_eq!(w.failure_audits().await, 0);
    })
    .await;
}

#[tokio::test]
async fn path_template_allows_only_known_variables_and_never_plaintext() {
    bounded(async {
        let w = world("ks_template").await;
        let refused = [
            "keys/{key}",
            "keys/{secret}/{key_id}",
            "keys/{api_key}/{key_id}",
            "keys/{org}",
            "../{key_id}",
            "keys/{key_id",
            "",
        ];
        for template in refused {
            let mut req = vault_request(w.credential, None);
            req.name = format!("t-{}", Ulid::new());
            req.path_template = template.to_owned();
            let err = w.admin.put_target(&w.fx.h.root, req).await.unwrap_err();
            assert!(
                matches!(err, KeyStorageError::Invalid(_)),
                "{template}: {err:?}"
            );
        }
        let mut azure = vault_request(w.credential, None);
        azure.name = "azure".to_owned();
        azure.settings = json!({"backend": "azure_kv", "tenant_id": "t", "client_id": "c"});
        azure.endpoint = "https://kv.vault.azure.net/".to_owned();
        let err = w
            .admin
            .put_target(&w.fx.h.root, azure.clone())
            .await
            .unwrap_err();
        assert!(matches!(err, KeyStorageError::Invalid(_)), "{err:?}");
        azure.path_template = "keys-{key_id}".to_owned();
        w.admin.put_target(&w.fx.h.root, azure).await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn unsupported_backends_are_rejected_at_config() {
    bounded(async {
        let w = world("ks_unsupported").await;
        for backend in ["env", "aws_kms", "gcp_kms", "cyberark"] {
            let mut req = vault_request(w.credential, None);
            req.name = format!("bad-{backend}");
            req.settings = json!({"backend": backend, "region": "r"});
            let err = w.admin.put_target(&w.fx.h.root, req).await.unwrap_err();
            let KeyStorageError::Invalid(message) = err else {
                panic!("{backend}: {err:?}");
            };
            assert!(message.contains(backend), "{message}");
        }
        let mut http = vault_request(w.credential, None);
        http.name = "plain-http".to_owned();
        http.endpoint = "http://vault.example.test/".to_owned();
        assert!(matches!(
            w.admin.put_target(&w.fx.h.root, http).await,
            Err(KeyStorageError::Invalid(_))
        ));
        w.secrets.reject_authorize.store(true, Ordering::SeqCst);
        let mut unbound = vault_request(w.credential, None);
        unbound.name = "unbound".to_owned();
        assert!(matches!(
            w.admin.put_target(&w.fx.h.root, unbound).await,
            Err(KeyStorageError::Invalid(_))
        ));
        let stored = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM key_storage_targets"#)
            .fetch_one(&w.fx.h.pool)
            .await
            .unwrap();
        assert_eq!(stored, 1);
    })
    .await;
}

#[tokio::test]
async fn duplicate_target_names_conflict() {
    bounded(async {
        let w = world("ks_conflict").await;
        let err = w
            .admin
            .put_target(&w.fx.h.root, vault_request(w.credential, None))
            .await
            .unwrap_err();
        assert_eq!(err, KeyStorageError::Conflict);
    })
    .await;
}

#[tokio::test]
async fn only_platform_admins_configure_targets_and_org_admins_opt_their_own_org_in() {
    bounded(async {
        let w = world("ks_authz").await;
        let other = w.fx.h.org("other").await;
        let boss = w.fx.h.user("boss@example.test", None).await;
        let org_admin = w.fx.h.member(boss, w.fx.org, None, Role::OrgAdmin).await;

        for actor in [&w.fx.admin, &w.fx.member, &org_admin] {
            let mut req = vault_request(w.credential, None);
            req.name = "intruder".to_owned();
            assert_eq!(
                w.admin.put_target(actor, req).await,
                Err(KeyStorageError::Forbidden)
            );
        }
        for actor in [&w.fx.admin, &w.fx.member] {
            assert_eq!(
                w.admin.enable_org(actor, w.fx.org, w.target).await,
                Err(KeyStorageError::Forbidden)
            );
        }
        assert_eq!(
            w.admin.enable_org(&org_admin, other, w.target).await,
            Err(KeyStorageError::Forbidden)
        );
        w.admin
            .enable_org(&org_admin, w.fx.org, w.target)
            .await
            .unwrap();
        w.issue("k1").await;
        assert_eq!(w.writer.count(), 1);
        assert_eq!(
            w.admin.disable_org(&w.fx.admin, w.fx.org).await,
            Err(KeyStorageError::Forbidden)
        );
    })
    .await;
}

#[tokio::test]
async fn authentication_never_consults_the_external_store() {
    bounded(async {
        let w = world("ks_auth").await;
        w.opt_in().await;
        let issued = w.issue("k1").await;
        let stored = w
            .writer
            .writes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
            .unwrap()
            .value;
        assert_eq!(stored, issued.secret.expose());

        let mut tampered = stored.clone();
        let last = tampered.pop().unwrap();
        tampered.push(if last == 'A' { 'B' } else { 'A' });
        let principals = PgPrincipalRepo::new(&w.fx.h.pools);
        let genuine = principals
            .by_hash(&parse_key(&stored).unwrap().hash)
            .await
            .unwrap()
            .expect("the issued key authenticates by its stored hash");
        assert_eq!(genuine.key.id, issued.key);
        let swapped = principals
            .by_hash(&parse_key(&tampered).unwrap().hash)
            .await
            .unwrap();
        assert!(
            swapped.is_none(),
            "a value placed in the external store authenticates"
        );
    })
    .await;
}
