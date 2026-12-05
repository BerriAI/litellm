use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::pg::{TestDb, sqlstate};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use sqlx::PgPool;
use ulid::Ulid;
use uuid::Uuid;

const CHECK_VIOLATION: &str = "23514";
const UNIQUE_VIOLATION: &str = "23505";

async fn tenant(pool: &PgPool) -> FixtureIds {
    TenantFixture::insert_org_team_key(pool).await.unwrap()
}

async fn credential(pool: &PgPool) -> Uuid {
    let id = to_uuid(Ulid::new());
    sqlx::query!(
        "INSERT INTO credentials (id, name, credential_kind, ciphertext, wrapped_dek, kek_id)
         VALUES ($1, $2, 'api_key', '\\x00'::bytea, '\\x00'::bytea, 'kek-test')",
        id,
        format!("cred-{id}")
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn counter(
    pool: &PgPool,
    credential_id: Uuid,
    group: &str,
    used: i64,
) -> Result<(), sqlx::Error> {
    sqlx::query!(
        "INSERT INTO free_quota_counters (credential_id, shared_group, period_start, used)
         VALUES ($1, $2, timestamptz '2026-11-01 00:00:00+00', $3)",
        credential_id,
        group,
        used
    )
    .execute(pool)
    .await
    .map(|_| ())
}

async fn attestation(
    pool: &PgPool,
    user: Uuid,
    spec_id: &str,
    hash: &[u8],
) -> Result<(), sqlx::Error> {
    sqlx::query!(
        "INSERT INTO provider_spec_attestations (spec_id, spec_hash, attested_by, contract_evidence)
         VALUES ($1, $2, $3, '{}'::jsonb)",
        spec_id,
        hash,
        user
    )
    .execute(pool)
    .await
    .map(|_| ())
}

#[tokio::test]
async fn free_quota_counters_primary_key_rejects_duplicate_period() {
    let db = TestDb::fresh("p5_schema_quota_pk").unwrap();
    let pool = db.pool().await.unwrap();
    let credential = credential(&pool).await;
    counter(&pool, credential, "gemini_grounding", 1)
        .await
        .unwrap();
    counter(&pool, credential, "other_group", 1).await.unwrap();
    let err = counter(&pool, credential, "gemini_grounding", 2)
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));
}

#[tokio::test]
async fn free_quota_used_cannot_be_negative() {
    let db = TestDb::fresh("p5_schema_quota_used").unwrap();
    let pool = db.pool().await.unwrap();
    let credential = credential(&pool).await;
    counter(&pool, credential, "group", 0).await.unwrap();
    let err = counter(&pool, credential, "negative", -1)
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
}

#[tokio::test]
async fn attestation_is_unique_per_spec_hash() {
    let db = TestDb::fresh("p5_schema_attestation_unique").unwrap();
    let pool = db.pool().await.unwrap();
    let user = to_uuid(tenant(&pool).await.user);
    attestation(&pool, user, "spec", &[1u8; 32]).await.unwrap();
    attestation(&pool, user, "spec", &[2u8; 32]).await.unwrap();
    let err = attestation(&pool, user, "spec", &[1u8; 32])
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));
}

#[tokio::test]
async fn attestation_hash_must_be_32_bytes() {
    let db = TestDb::fresh("p5_schema_attestation_hash").unwrap();
    let pool = db.pool().await.unwrap();
    let user = to_uuid(tenant(&pool).await.user);
    for hash in [vec![1u8; 31], vec![1u8; 33], Vec::new()] {
        let err = attestation(&pool, user, "spec", &hash).await.unwrap_err();
        assert_eq!(
            sqlstate(err).as_deref(),
            Some(CHECK_VIOLATION),
            "{}",
            hash.len()
        );
    }
}

#[tokio::test]
async fn spend_events_free_units_defaults_to_zero_and_rejects_negative() {
    let db = TestDb::fresh("p5_schema_free_units").unwrap();
    let pool = db.pool().await.unwrap();
    let t = tenant(&pool).await;
    let insert = |free_units: Option<i64>| {
        let pool = pool.clone();
        async move {
            sqlx::query!(
                "INSERT INTO spend_events
                   (event_at, event_id, operation_id, request_id, attempt_index, part_index, slot,
                    role, origin, org_id, team_id, resource_kind, resource_id, charge_policy,
                    status, catalog_version_id, overrides_revision, cost, price_missing, detail,
                    cost_breakdown, free_units)
                 VALUES (now(), gen_random_uuid(), gen_random_uuid(), gen_random_uuid(), 0, 0, 0,
                         'primary', 'user', $1, $2, 'model_group', gen_random_uuid(), 'billable',
                         'settled', gen_random_uuid(), 0, 0, false, '{}'::jsonb, '{}'::jsonb,
                         COALESCE($3::bigint, 0))",
                to_uuid(t.org),
                to_uuid(t.team),
                free_units
            )
            .execute(&pool)
            .await
            .map(|_| ())
        }
    };
    insert(None).await.unwrap();
    insert(Some(3)).await.unwrap();
    let err = insert(Some(-1)).await.unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
    let stored = sqlx::query_scalar!(
        r#"SELECT free_units AS "free_units!" FROM spend_events ORDER BY free_units"#
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(stored, vec![0, 3]);
}

/// [用户裁定 2026-12-05：ruling 47] the deployment-level `oauth_device` credential is removed: the
/// kind is only a personal connection's settings, so a row not marked `per_user_oauth` is refused.
#[tokio::test]
async fn an_oauth_device_credential_not_marked_per_user_oauth_is_refused() {
    let db = TestDb::fresh("p5_schema_oauth_device").unwrap();
    let pool = db.pool().await.unwrap();
    let insert = |per_user: bool| {
        let pool = pool.clone();
        async move {
            sqlx::query!(
                "INSERT INTO credentials (id, name, credential_kind, allowed_provider, ciphertext,
                                          wrapped_dek, kek_id, per_user_oauth)
                 VALUES ($1, $2, 'oauth_device', 'github_copilot', '\\x00'::bytea, '\\x00'::bytea,
                         'kek-test', $3)",
                to_uuid(Ulid::new()),
                format!("device-{per_user}"),
                per_user
            )
            .execute(&pool)
            .await
            .map(|_| ())
        }
    };
    let err = insert(false).await.unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
    insert(true).await.unwrap();
}
