use litellm_domain::state::api_key::{ApiKeyState, ApiKeyStatus, BlockReason, BlockReasons};
use litellm_infra_postgres::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use litellm_infra_postgres::schema::{SCHEMA_SHA256, SchemaError, verify_schema};
use litellm_test_suite::pg::{TestDb, sqlstate};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture, fixture_key_hash, fixture_key_prefix};
use sqlx::PgPool;
use ulid::Ulid;

async fn insert_org(pool: &PgPool, name: &str) -> Ulid {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO organizations (id, name) VALUES ($1, $2)",
        to_uuid(id),
        name
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn revisions(pool: &PgPool, org: Ulid) -> Vec<i64> {
    sqlx::query_scalar!(
        r#"SELECT revision AS "revision!" FROM config_revision WHERE org_id = $1"#,
        to_uuid(org)
    )
    .fetch_all(pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn organization_insert_creates_revision_row() {
    let db = TestDb::fresh("schema_org_revision").unwrap();
    let pool = db.pool().await.unwrap();
    let global = sqlx::query_scalar!(
        r#"SELECT revision AS "revision!" FROM config_revision WHERE org_id IS NULL"#
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(global, vec![0]);

    let single = insert_org(&pool, "single").await;
    assert_eq!(revisions(&pool, single).await, vec![0]);

    let (a, b) = (Ulid::new(), Ulid::new());
    let mut tx = pool.begin().await.unwrap();
    for (id, name) in [(a, "tx-a"), (b, "tx-b")] {
        sqlx::query!(
            "INSERT INTO organizations (id, name) VALUES ($1, $2)",
            to_uuid(id),
            name
        )
        .execute(&mut *tx)
        .await
        .unwrap();
    }
    tx.commit().await.unwrap();
    assert_eq!(revisions(&pool, a).await, vec![0]);
    assert_eq!(revisions(&pool, b).await, vec![0]);
}

#[tokio::test]
async fn fresh_db_passes_schema_verification() {
    let db = TestDb::fresh("schema_verify_ok").unwrap();
    let pool = db.pool().await.unwrap();
    verify_schema(&pool).await.unwrap();
}

#[tokio::test]
async fn tampered_schema_meta_is_rejected() {
    let db = TestDb::fresh("schema_verify_tampered").unwrap();
    let pool = db.pool().await.unwrap();
    sqlx::query!("UPDATE schema_meta SET schema_sha256 = repeat('0', 64)")
        .execute(&pool)
        .await
        .unwrap();
    match verify_schema(&pool).await {
        Err(SchemaError::Mismatch { expected, found }) => {
            assert_eq!(expected, SCHEMA_SHA256);
            assert_eq!(found, "0".repeat(64));
        }
        other => panic!("expected Mismatch, got {other:?}"),
    }
}

#[tokio::test]
async fn missing_schema_meta_row_is_rejected() {
    let db = TestDb::fresh("schema_verify_missing").unwrap();
    let pool = db.pool().await.unwrap();
    sqlx::query!("DELETE FROM schema_meta")
        .execute(&pool)
        .await
        .unwrap();
    assert!(matches!(
        verify_schema(&pool).await,
        Err(SchemaError::Missing)
    ));
}

/// Inserts a key of the fixture's team in `state` with the issuance columns that state requires
/// (D35): issued states carry hash, prefix and `issued_at`; `pending_claim` a predecessor and a
/// claim deadline; `rotating` a grace deadline.
async fn insert_key_in_state(
    pool: &PgPool,
    t: FixtureIds,
    state: &str,
    reasons: &[String],
) -> Result<Ulid, sqlx::Error> {
    let id = Ulid::new();
    let issued = matches!(state, "active" | "rotating" | "blocked");
    let (hash, prefix) = if issued {
        (Some(fixture_key_hash(id)), Some(fixture_key_prefix(id)))
    } else {
        (None, None)
    };
    let predecessor = (state == "pending_claim").then(|| to_uuid(t.key));
    sqlx::query!(
        "INSERT INTO api_keys (id, org_id, team_id, state, block_reasons, owner_user_id, key_hash, \
         key_prefix, issued_at, predecessor_key_id, claim_expires_at, grace_until, lineage_root_id) \
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, CASE WHEN $9 THEN now() END, $10, \
         CASE WHEN $10::uuid IS NOT NULL THEN now() + interval '7 days' END, \
         CASE WHEN $4 = 'rotating' THEN now() + interval '1 day' END, COALESCE($10::uuid, $1::uuid))",
        to_uuid(id),
        to_uuid(t.org),
        to_uuid(t.team),
        state,
        reasons,
        to_uuid(t.user),
        hash,
        prefix,
        issued,
        predecessor
    )
    .execute(pool)
    .await?;
    Ok(id)
}

#[tokio::test]
async fn api_key_state_columns_enforce_parts() {
    let db = TestDb::fresh("schema_api_key_state").unwrap();
    let pool = db.pool().await.unwrap();
    let t = TenantFixture::insert_org_team_key(&pool).await.unwrap();

    for (state, reasons) in [
        ("blocked", Vec::<String>::new()),
        ("active", vec!["admin".to_owned()]),
    ] {
        let err = insert_key_in_state(&pool, t, state, &reasons)
            .await
            .unwrap_err();
        assert_eq!(
            sqlstate(err).as_deref(),
            Some("23514"),
            "{state} {reasons:?}"
        );
    }

    let blocked = BlockReasons::single(BlockReason::OwnerDisabled).with(BlockReason::Admin);
    for state in [
        ApiKeyState::PendingClaim,
        ApiKeyState::Active,
        ApiKeyState::Rotating,
        ApiKeyState::Blocked(BlockReasons::single(BlockReason::Admin)),
        ApiKeyState::Blocked(blocked),
        ApiKeyState::Expired,
        ApiKeyState::Revoked,
    ] {
        let (status, reasons) = state.to_parts();
        let names: Vec<String> = reasons.iter().map(|r| r.name().to_owned()).collect();
        let id = insert_key_in_state(&pool, t, status.name(), &names)
            .await
            .unwrap();
        let row = sqlx::query!(
            r#"SELECT state AS "state!", block_reasons AS "block_reasons!" FROM api_keys WHERE id = $1"#,
            to_uuid(id)
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        let read_status: ApiKeyStatus = row.state.parse().unwrap();
        let read_reasons: Vec<BlockReason> = row
            .block_reasons
            .iter()
            .map(|r| r.parse().unwrap())
            .collect();
        assert_eq!(
            ApiKeyState::from_parts(read_status, read_reasons).unwrap(),
            state
        );
    }
}

#[test]
fn ulid_uuid_conversion_is_lossless() {
    for u in std::iter::repeat_with(Ulid::new).take(1000).chain([
        Ulid::nil(),
        Ulid::from_parts(u64::MAX >> 16, u128::MAX >> 48),
    ]) {
        assert_eq!(from_uuid(to_uuid(u)), u);
        assert_eq!(to_uuid(u).as_u128(), u.0);
    }
}

#[tokio::test]
async fn timestamptz_round_trips_via_epoch_micros() {
    let db = TestDb::fresh("schema_timestamptz").unwrap();
    let pool = db.pool().await.unwrap();
    for text in ["2026-11-01T12:34:56.123456Z", "1970-01-01T00:00:00Z"] {
        let t: jiff::Timestamp = text.parse().unwrap();
        let micros = sqlx::query_scalar!(
            r#"SELECT (extract(epoch from (timestamptz 'epoch' + $1::bigint * interval '1 microsecond')) * 1000000)::bigint AS "v!""#,
            ts_to_micros(t)
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(micros, ts_to_micros(t), "{text}");
        assert_eq!(ts_from_micros(micros).unwrap(), t, "{text}");
    }
    let err = ts_from_micros(i64::MAX).unwrap_err();
    assert!(err.to_string().contains(&i64::MAX.to_string()));
}

#[tokio::test]
async fn p6_license_singletons_exist() {
    let db = TestDb::fresh("schema_p6_license").unwrap();
    let pool = db.pool().await.unwrap();
    let singletons = sqlx::query!(
        r#"SELECT (SELECT count(*) FROM deployment_identity) AS "identity!",
                  (SELECT count(*) FROM license_clock) AS "clock!",
                  (SELECT state FROM license_state) AS "state!",
                  (SELECT count(*) FROM license_state) AS "states!""#
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        (singletons.identity, singletons.clock, singletons.states),
        (1, 1, 1)
    );
    assert_eq!(singletons.state, "community");

    let usage = sqlx::query!(
        r#"SELECT name AS "name!", value AS "value!" FROM license_usage ORDER BY name"#
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    let usage: Vec<(String, i64)> = usage.into_iter().map(|r| (r.name, r.value)).collect();
    let core: Vec<(String, i64)> = ["idp_users", "orgs", "teams", "users"]
        .into_iter()
        .map(|n| (n.to_owned(), 0))
        .collect();
    assert_eq!(usage, core);

    let upserted = sqlx::query_scalar!(
        r#"INSERT INTO license_usage (name, value) VALUES ($1, 1)
           ON CONFLICT (name) DO UPDATE SET value = license_usage.value + 1 RETURNING value AS "value!""#,
        "auto_router:semantic_v2"
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(upserted, 1);
    for bad in ["auto_router:", "auto_router:Upper", "seats"] {
        let err = sqlx::query!("INSERT INTO license_usage (name) VALUES ($1)", bad)
            .execute(&pool)
            .await
            .unwrap_err();
        assert_eq!(sqlstate(err).as_deref(), Some("23514"), "{bad}");
    }

    for kind in ["license", "identity"] {
        sqlx::query!(
            "INSERT INTO event_outbox (event_id, kind, metadata) VALUES (gen_random_uuid(), $1, '{}')",
            kind
        )
        .execute(&pool)
        .await
        .unwrap();
    }
}
