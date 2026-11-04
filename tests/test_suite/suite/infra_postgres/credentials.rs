use std::time::Duration;

use litellm_domain::credential::CredentialKind;
use litellm_domain::ids::{CredentialId, OrgId, UserId};
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::revision::read_all;
use litellm_ports::config::ConfigScope;
use litellm_ports::credentials::{
    CredentialOwner, CredentialRepo, CredentialRepoError, NewCredential,
};
use litellm_ports::secrets::{KekId, KekStore, SealedRecord};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use ulid::Ulid;

use super::bounded;

struct Harness {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    repo: PgCredentialRepo,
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
        application_name: "litellm-test-credential-repo-pools".to_owned(),
        close_timeout: Duration::from_secs(30),
    };
    let pools = PgPools::connect(&cfg).await.unwrap();
    let repo = PgCredentialRepo::new(&pools);
    // Writes are accepted only under the active KEK (D42).
    PgKekStore::new(&pools)
        .initialize(&KekId("kek-1".to_owned()))
        .await
        .unwrap();
    Harness {
        _db: db,
        pool,
        pools,
        repo,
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

    async fn revisions(&self) -> litellm_ports::config::RevisionVector {
        let mut conn = self.pool.acquire().await.unwrap();
        read_all(&mut conn).await.unwrap()
    }
}

fn sealed(tag: &str) -> SealedRecord {
    SealedRecord {
        kek_id: KekId("kek-1".to_owned()),
        wrapped_dek: format!("wrapped-{tag}").into_bytes(),
        ciphertext: format!("cipher-{tag}").into_bytes(),
    }
}

fn new_credential(scope: ConfigScope, name: &str) -> NewCredential {
    NewCredential {
        id: CredentialId::new(Ulid::new()),
        scope,
        owner_user: None,
        name: name.to_owned(),
        kind: CredentialKind::ApiKey,
        allowed_provider: Some("openai".to_owned()),
        allowed_origins: vec!["https://api.openai.com".to_owned()],
        sealed: sealed("v1"),
    }
}

fn owner_of(c: &NewCredential) -> CredentialOwner {
    CredentialOwner {
        scope: c.scope,
        owner_user: c.owner_user,
        kind: c.kind,
    }
}

async fn stored(pool: &PgPool, id: CredentialId) -> (Vec<u8>, i64) {
    let row = sqlx::query!(
        "SELECT ciphertext, version FROM credentials WHERE id = $1",
        to_uuid(id.ulid())
    )
    .fetch_one(pool)
    .await
    .unwrap();
    (row.ciphertext, row.version)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn insert_stores_the_row_and_bumps_only_its_scope() {
    bounded(async {
        let h = harness("cred_repo_insert").await;
        let a = h.org("a").await;
        let b = h.org("b").await;
        let c = new_credential(ConfigScope::Org(a), "k");
        assert_eq!(h.repo.insert(&c).await.unwrap(), 1);
        let row = sqlx::query!(
            "SELECT owner_org, name, credential_kind, allowed_provider, allowed_origins, \
             ciphertext, wrapped_dek, kek_id, version FROM credentials WHERE id = $1",
            to_uuid(c.id.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(row.owner_org, Some(to_uuid(a.ulid())));
        assert_eq!(row.name, "k");
        assert_eq!(row.credential_kind, "api_key");
        assert_eq!(row.allowed_provider.as_deref(), Some("openai"));
        assert_eq!(row.allowed_origins, c.allowed_origins);
        assert_eq!(row.ciphertext, c.sealed.ciphertext);
        assert_eq!(row.wrapped_dek, c.sealed.wrapped_dek);
        assert_eq!(row.kek_id, "kek-1");
        assert_eq!(row.version, 1);
        let v = h.revisions().await;
        assert_eq!(v.get(&ConfigScope::Org(a)), Some(1));
        assert_eq!(v.get(&ConfigScope::Org(b)), Some(0));
        assert_eq!(v.global, 0);
        h.repo
            .insert(&new_credential(ConfigScope::Global, "g"))
            .await
            .unwrap();
        assert_eq!(h.revisions().await.global, 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn duplicate_name_is_rejected_without_bumping() {
    bounded(async {
        let h = harness("cred_repo_duplicate").await;
        let a = h.org("a").await;
        let b = h.org("b").await;
        h.repo
            .insert(&new_credential(ConfigScope::Org(a), "k"))
            .await
            .unwrap();
        let err = h
            .repo
            .insert(&new_credential(ConfigScope::Org(a), "k"))
            .await
            .unwrap_err();
        assert_eq!(err, CredentialRepoError::DuplicateName);
        assert_eq!(h.revisions().await.get(&ConfigScope::Org(a)), Some(1));
        h.repo
            .insert(&new_credential(ConfigScope::Org(b), "k"))
            .await
            .unwrap();
        h.repo
            .insert(&new_credential(ConfigScope::Global, "k"))
            .await
            .unwrap();
        let err = h
            .repo
            .insert(&new_credential(ConfigScope::Global, "k"))
            .await
            .unwrap_err();
        assert_eq!(err, CredentialRepoError::DuplicateName);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn owner_user_requires_org_is_enforced_by_the_database() {
    bounded(async {
        let h = harness("cred_repo_owner_user").await;
        let mut c = new_credential(ConfigScope::Global, "k");
        c.owner_user = Some(UserId::new(Ulid::new()));
        assert!(matches!(
            h.repo.insert(&c).await.unwrap_err(),
            CredentialRepoError::Db(_)
        ));
        let count = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM credentials"#)
            .fetch_one(&h.pool)
            .await
            .unwrap();
        assert_eq!(count, 0);
        assert_eq!(h.revisions().await.global, 0);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn replace_sealed_checks_version_and_bumps_the_owner_scope() {
    bounded(async {
        let h = harness("cred_repo_replace").await;
        let a = h.org("a").await;
        let c = new_credential(ConfigScope::Org(a), "k");
        h.repo.insert(&c).await.unwrap();
        assert_eq!(
            h.repo
                .replace_sealed(c.id, 1, &owner_of(&c), &sealed("v2"))
                .await
                .unwrap(),
            2
        );
        let row = sqlx::query!(
            "SELECT ciphertext, version FROM credentials WHERE id = $1",
            to_uuid(c.id.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(row.ciphertext, sealed("v2").ciphertext);
        assert_eq!(row.version, 2);
        assert_eq!(h.revisions().await.get(&ConfigScope::Org(a)), Some(2));

        let stale = h
            .repo
            .replace_sealed(c.id, 1, &owner_of(&c), &sealed("v3"))
            .await;
        assert_eq!(stale.unwrap_err(), CredentialRepoError::VersionConflict);
        let missing = h
            .repo
            .replace_sealed(
                CredentialId::new(Ulid::new()),
                1,
                &owner_of(&c),
                &sealed("v3"),
            )
            .await;
        assert_eq!(missing.unwrap_err(), CredentialRepoError::VersionConflict);
        assert_eq!(h.revisions().await.get(&ConfigScope::Org(a)), Some(2));

        let g = new_credential(ConfigScope::Global, "g");
        h.repo.insert(&g).await.unwrap();
        let global_before = h.revisions().await.global;
        h.repo
            .replace_sealed(g.id, 1, &owner_of(&g), &sealed("g2"))
            .await
            .unwrap();
        assert_eq!(h.revisions().await.global, global_before + 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn replace_sealed_requires_the_stored_owner_and_kind() {
    bounded(async {
        let h = harness("cred_repo_owner_bound").await;
        let a = h.org("a").await;
        let b = h.org("b").await;
        let c = new_credential(ConfigScope::Org(a), "k");
        h.repo.insert(&c).await.unwrap();
        let untouched = (c.sealed.ciphertext.clone(), 1);
        let revisions = h.revisions().await;
        let genuine = owner_of(&c);
        let wrong = [
            CredentialOwner {
                scope: ConfigScope::Global,
                ..genuine
            },
            CredentialOwner {
                scope: ConfigScope::Org(b),
                ..genuine
            },
            CredentialOwner {
                owner_user: Some(UserId::new(Ulid::new())),
                ..genuine
            },
            CredentialOwner {
                kind: CredentialKind::AzureApiKey,
                ..genuine
            },
        ];
        for owner in wrong {
            let r = h
                .repo
                .replace_sealed(c.id, 1, &owner, &sealed("evil"))
                .await;
            assert_eq!(r.unwrap_err(), CredentialRepoError::VersionConflict);
            assert_eq!(stored(&h.pool, c.id).await, untouched);
            assert_eq!(h.revisions().await, revisions);
        }
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn concurrent_replace_sealed_has_exactly_one_winner() {
    bounded(async {
        let h = harness("cred_repo_concurrent").await;
        let a = h.org("a").await;
        let c = new_credential(ConfigScope::Org(a), "k");
        h.repo.insert(&c).await.unwrap();
        let owner = owner_of(&c);
        let (first, second) = (sealed("one"), sealed("two"));
        let (r1, r2) = tokio::join!(
            h.repo.replace_sealed(c.id, 1, &owner, &first),
            h.repo.replace_sealed(c.id, 1, &owner, &second)
        );
        let mut results = [r1, r2];
        results.sort_by_key(|r| r.is_err());
        assert_eq!(results[0], Ok(2));
        assert_eq!(results[1], Err(CredentialRepoError::VersionConflict));
        assert_eq!(h.revisions().await.get(&ConfigScope::Org(a)), Some(2));
        assert_eq!(stored(&h.pool, c.id).await.1, 2);
        h.close().await;
    })
    .await;
}
