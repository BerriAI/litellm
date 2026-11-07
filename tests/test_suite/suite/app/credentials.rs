use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use litellm_app::secrets::{CredentialService, CredentialServiceError, PlaintextCache};
use litellm_domain::credential::{
    CredentialError, CredentialKind, CredentialPayload, parse_payload,
};
use litellm_domain::ids::{CredentialId, OrgId, UserId};
use litellm_domain::secret_ref::SecretField;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_secrets::KeyRing;
use litellm_ports::config::{
    ConfigNotification, ConfigScope, CredentialRow, NOTIFY_CHANNEL, SnapshotSource,
};
use litellm_ports::credentials::CredentialRepoError;
use litellm_ports::secrets::{KekId, KekStore};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use sqlx::PgPool;
use sqlx::postgres::PgListener;
use ulid::Ulid;
use zeroize::Zeroizing;

use crate::support::bounded;

fn plaintext(s: &str) -> Arc<Zeroizing<Vec<u8>>> {
    Arc::new(Zeroizing::new(s.as_bytes().to_vec()))
}

#[tokio::test]
async fn plaintext_cache_is_keyed_by_version_and_evicts() {
    let cache = PlaintextCache::new(Duration::from_secs(300), 10_000);
    let id = CredentialId::new(Ulid::new());
    let id2 = CredentialId::new(Ulid::new());

    cache.insert(id, 1, plaintext("v1-secret")).await;
    assert_eq!(
        cache.get(id, 1).await.unwrap().as_slice(),
        b"v1-secret".as_slice()
    );
    assert!(cache.get(id, 2).await.is_none());

    cache.insert(id, 2, plaintext("v2-secret")).await;
    cache.insert(id2, 1, plaintext("other-secret")).await;
    cache.evict_credential(id).await;

    assert!(cache.get(id, 1).await.is_none());
    assert!(cache.get(id, 2).await.is_none());
    assert_eq!(
        cache.get(id2, 1).await.unwrap().as_slice(),
        b"other-secret".as_slice()
    );
}

#[tokio::test]
async fn plaintext_cache_expires_after_ttl() {
    let cache = PlaintextCache::new(Duration::from_millis(200), 10_000);
    let id = CredentialId::new(Ulid::new());
    cache.insert(id, 1, plaintext("short-lived")).await;
    assert!(cache.get(id, 1).await.is_some());
    let started = std::time::Instant::now();
    while cache.get(id, 1).await.is_some() {
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "entry outlived its 200ms TTL"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

const KEK: &str = "kek-1";

type Service = CredentialService<PgCredentialRepo, KeyRing>;

struct Harness {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    source: PgSnapshotSource,
    cache: Arc<PlaintextCache>,
    service: Service,
}

fn kek() -> KekId {
    KekId(KEK.to_owned())
}

fn key_ring() -> KeyRing {
    let mut material = Zeroizing::new([0u8; 32]);
    OsRng.fill_bytes(&mut *material);
    let encoded = base64::engine::general_purpose::STANDARD.encode(*material);
    KeyRing::from_material(kek(), SecretValue::new(encoded)).unwrap()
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
        application_name: "litellm-test-credentials-pools".to_owned(),
        close_timeout: Duration::from_secs(30),
    };
    let pools = PgPools::connect(&cfg).await.unwrap();
    let source = PgSnapshotSource::new(
        &pools,
        SecretValue::new(db.url()),
        format!("litellm-test-credentials-{}", Ulid::new()),
    );
    // Writes are accepted only under the active KEK (D42).
    PgKekStore::new(&pools).initialize(&kek()).await.unwrap();
    let cache = Arc::new(PlaintextCache::new(Duration::from_secs(300), 1_000));
    let service = CredentialService::new(PgCredentialRepo::new(&pools), key_ring(), cache.clone());
    Harness {
        _db: db,
        pool,
        pools,
        source,
        cache,
        service,
    }
}

impl Harness {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    async fn org(&self, name: &str) -> OrgId {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO organizations (id, name) VALUES ($1, $2)",
            to_uuid(id),
            name
        )
        .execute(&self.pool)
        .await
        .unwrap();
        OrgId::new(id)
    }

    async fn create_api_key(
        &self,
        scope: ConfigScope,
        name: &str,
        api_key: &str,
    ) -> Result<CredentialId, CredentialServiceError> {
        self.service
            .create(
                scope,
                None,
                name,
                CredentialKind::ApiKey,
                api_key_json(api_key).as_bytes(),
                Vec::new(),
                &kek(),
            )
            .await
    }

    async fn row(&self, id: CredentialId) -> CredentialRow {
        let snapshot = self.source.load_full().await.unwrap();
        snapshot
            .global
            .credentials
            .into_iter()
            .chain(snapshot.orgs.into_values().flat_map(|o| o.credentials))
            .find(|r| r.id == id)
            .unwrap()
    }

    async fn rows(&self) -> i64 {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM credentials"#)
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }
}

fn api_key_json(api_key: &str) -> String {
    format!(r#"{{"api_key":"{api_key}"}}"#)
}

fn exposed_api_key(payload: &CredentialPayload) -> &str {
    match payload {
        CredentialPayload::ApiKey(p) => match &p.api_key {
            SecretField::Inline(v) => v.expose(),
            SecretField::Reference(_) => panic!("expected an inline api key"),
        },
        other => panic!("expected an api_key payload, got {other:?}"),
    }
}

fn random_key() -> String {
    let mut bytes = [0u8; 16];
    OsRng.fill_bytes(&mut bytes);
    format!("sk-test-{}", hex::encode(bytes))
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn org_credential_with_external_reference_is_rejected_before_db() {
    bounded(async {
        let h = harness("cred_svc_org_ref").await;
        let org = h.org("acme").await;
        let err = h
            .create_api_key(ConfigScope::Org(org), "ref", "secret://env/OPENAI_API_KEY")
            .await
            .unwrap_err();
        assert_eq!(
            err,
            CredentialServiceError::Validation(CredentialError::ExternalReferenceNotAllowed)
        );
        assert_eq!(h.rows().await, 0);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stored_ciphertext_does_not_contain_plaintext() {
    bounded(async {
        let h = harness("cred_svc_ciphertext").await;
        let key = random_key();
        h.create_api_key(ConfigScope::Global, "k", &key)
            .await
            .unwrap();
        let row = sqlx::query!("SELECT ciphertext, wrapped_dek FROM credentials")
            .fetch_one(&h.pool)
            .await
            .unwrap();
        assert!(!row.ciphertext.is_empty());
        assert!(!contains(&row.ciphertext, key.as_bytes()));
        assert!(!contains(&row.wrapped_dek, key.as_bytes()));
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn create_then_snapshot_then_open_round_trips() {
    bounded(async {
        let h = harness("cred_svc_round_trip").await;
        let org = h.org("acme").await;
        let key = random_key();
        let id = h
            .create_api_key(ConfigScope::Org(org), "k", &key)
            .await
            .unwrap();
        let row = h.row(id).await;
        assert_eq!(row.version, 1);
        assert_eq!(row.owner_org, Some(org));
        assert_eq!(row.kind, CredentialKind::ApiKey);
        let payload = h.service.open(&row).await.unwrap();
        assert_eq!(exposed_api_key(&payload), key);
        let cached = h.cache.get(id, 1).await.unwrap();
        assert_eq!(cached.as_slice(), api_key_json(&key).as_bytes());
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn open_rejects_a_row_sealed_for_another_credential() {
    bounded(async {
        let h = harness("cred_svc_aad").await;
        let a = h
            .create_api_key(ConfigScope::Global, "a", &random_key())
            .await
            .unwrap();
        let b = h
            .create_api_key(ConfigScope::Global, "b", &random_key())
            .await
            .unwrap();
        let mut swapped = h.row(a).await;
        swapped.sealed = h.row(b).await.sealed;
        let err = h.service.open(&swapped).await.unwrap_err();
        assert!(matches!(err, CredentialServiceError::Envelope(_)));
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn update_bumps_version_notifies_and_evicts_old_plaintext() {
    bounded(async {
        let h = harness("cred_svc_update").await;
        let org = h.org("acme").await;
        let scope = ConfigScope::Org(org);
        let id = h.create_api_key(scope, "k", &random_key()).await.unwrap();
        let before = h.row(id).await;
        h.service.open(&before).await.unwrap();
        assert!(h.cache.get(id, 1).await.is_some());
        let revisions_before = h.source.read_revisions().await.unwrap();

        let mut listener = PgListener::connect_with(&h.pool).await.unwrap();
        listener.listen(NOTIFY_CHANNEL).await.unwrap();

        let new_key = random_key();
        let version = h
            .service
            .update_payload(
                id,
                1,
                CredentialKind::ApiKey,
                scope,
                None,
                api_key_json(&new_key).as_bytes(),
                &kek(),
            )
            .await
            .unwrap();
        assert_eq!(version, 2);

        let msg = tokio::time::timeout(Duration::from_secs(5), listener.recv())
            .await
            .unwrap()
            .unwrap();
        let notification = ConfigNotification::from_payload(msg.payload()).unwrap();
        assert_eq!(notification.scope, scope);
        assert_eq!(
            Some(notification.revision),
            revisions_before.get(&scope).map(|r| r + 1)
        );

        let after = h.row(id).await;
        assert_eq!(after.version, 2);
        assert_ne!(after.sealed.ciphertext, before.sealed.ciphertext);
        assert_eq!(
            exposed_api_key(&h.service.open(&after).await.unwrap()),
            new_key
        );
        assert!(h.cache.get(id, 1).await.is_none());
        drop(listener);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn update_with_stale_version_or_invalid_scope_changes_nothing() {
    bounded(async {
        let h = harness("cred_svc_update_reject").await;
        let org = h.org("acme").await;
        let scope = ConfigScope::Org(org);
        let key = random_key();
        let id = h.create_api_key(scope, "k", &key).await.unwrap();
        let stale = h
            .service
            .update_payload(
                id,
                7,
                CredentialKind::ApiKey,
                scope,
                None,
                api_key_json("x").as_bytes(),
                &kek(),
            )
            .await
            .unwrap_err();
        assert_eq!(
            stale,
            CredentialServiceError::Repo(CredentialRepoError::VersionConflict)
        );
        let reference = h
            .service
            .update_payload(
                id,
                1,
                CredentialKind::ApiKey,
                scope,
                None,
                br#"{"api_key":"secret://env/OPENAI_API_KEY"}"#,
                &kek(),
            )
            .await
            .unwrap_err();
        assert_eq!(
            reference,
            CredentialServiceError::Validation(CredentialError::ExternalReferenceNotAllowed)
        );
        let row = h.row(id).await;
        assert_eq!(row.version, 1);
        assert_eq!(exposed_api_key(&h.service.open(&row).await.unwrap()), key);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn update_cannot_claim_another_scope_or_kind_for_a_stored_credential() {
    bounded(async {
        let h = harness("cred_svc_update_owner").await;
        let org = h.org("acme").await;
        let key = random_key();
        let id = h
            .create_api_key(ConfigScope::Org(org), "k", &key)
            .await
            .unwrap();
        let before = h.row(id).await;
        let revisions = h.source.read_revisions().await.unwrap();
        let reference: &[u8] = br#"{"api_key":"secret://env/OPENAI_API_KEY"}"#;

        // Global scope accepts external references, but the stored credential belongs to an org.
        let as_global = h
            .service
            .update_payload(
                id,
                1,
                CredentialKind::ApiKey,
                ConfigScope::Global,
                None,
                reference,
                &kek(),
            )
            .await
            .unwrap_err();
        assert_eq!(
            as_global,
            CredentialServiceError::Repo(CredentialRepoError::VersionConflict)
        );
        // The payload is valid for azure_api_key, but the stored kind is api_key.
        let as_other_kind = h
            .service
            .update_payload(
                id,
                1,
                CredentialKind::AzureApiKey,
                ConfigScope::Org(org),
                None,
                api_key_json("other").as_bytes(),
                &kek(),
            )
            .await
            .unwrap_err();
        assert_eq!(
            as_other_kind,
            CredentialServiceError::Repo(CredentialRepoError::VersionConflict)
        );

        let after = h.row(id).await;
        assert_eq!(after, before);
        assert_eq!(h.source.read_revisions().await.unwrap(), revisions);
        assert_eq!(exposed_api_key(&h.service.open(&after).await.unwrap()), key);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn duplicate_name_in_same_owner_is_rejected() {
    bounded(async {
        let h = harness("cred_svc_duplicate").await;
        let org = h.org("acme").await;
        for scope in [ConfigScope::Org(org), ConfigScope::Global] {
            h.create_api_key(scope, "k", &random_key()).await.unwrap();
            let err = h
                .create_api_key(scope, "k", &random_key())
                .await
                .unwrap_err();
            assert_eq!(
                err,
                CredentialServiceError::Repo(CredentialRepoError::DuplicateName)
            );
        }
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn same_name_in_different_orgs_is_allowed() {
    bounded(async {
        let h = harness("cred_svc_same_name").await;
        let a = h.org("a").await;
        let b = h.org("b").await;
        for scope in [
            ConfigScope::Org(a),
            ConfigScope::Org(b),
            ConfigScope::Global,
        ] {
            h.create_api_key(scope, "k", &random_key()).await.unwrap();
        }
        assert_eq!(h.rows().await, 3);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn owner_user_requires_org_is_enforced_by_domain_before_db() {
    bounded(async {
        let h = harness("cred_svc_owner_user").await;
        let err = h
            .service
            .create(
                ConfigScope::Global,
                Some(UserId::new(Ulid::new())),
                "k",
                CredentialKind::ApiKey,
                api_key_json(&random_key()).as_bytes(),
                Vec::new(),
                &kek(),
            )
            .await
            .unwrap_err();
        assert_eq!(
            err,
            CredentialServiceError::Validation(CredentialError::OwnerUserRequiresOrg)
        );
        assert_eq!(h.rows().await, 0);
        h.close().await;
    })
    .await;
}

#[test]
fn service_errors_render_without_payload_bytes() {
    let secret = "sk-test-do-not-leak";
    let json = format!(r#"{{"api_key":"{secret}","extra":1}}"#);
    let err = CredentialServiceError::Validation(
        parse_payload(CredentialKind::ApiKey, json.as_bytes()).unwrap_err(),
    );
    assert!(!format!("{err} {err:?}").contains(secret));
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn integration_secret_is_refused_without_a_valid_origin_and_keeps_the_ones_it_has() {
    bounded(async {
        let h = harness("cred_svc_integration_origins").await;
        let org = h.org("a").await;
        let payload = br#"{"values":{"token":"tok"}}"#;
        let active = kek();
        let create = |origins: Vec<String>| {
            h.service.create(
                ConfigScope::Org(org),
                None,
                "hook",
                CredentialKind::IntegrationSecret,
                payload,
                origins,
                &active,
            )
        };
        for refused in [
            (Vec::new(), CredentialError::OriginsRequired),
            (
                vec!["http://hooks.example.com".to_owned()],
                CredentialError::InvalidOrigin,
            ),
            (
                vec!["hooks.example.com".to_owned()],
                CredentialError::InvalidOrigin,
            ),
        ] {
            assert_eq!(
                create(refused.0).await,
                Err(CredentialServiceError::Validation(refused.1))
            );
        }
        assert_eq!(h.rows().await, 0, "nothing was written");

        let origins = vec![
            "https://hooks.example.com".to_owned(),
            ".example.org".to_owned(),
        ];
        let id = create(origins.clone()).await.unwrap();
        assert_eq!(h.row(id).await.allowed_origins, origins);
        h.close().await;
    })
    .await;
}
