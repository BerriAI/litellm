use litellm_domain::credential::CredentialKind;
use litellm_domain::identity::login::OrgAuthPolicy;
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

async fn insert_provider(
    pool: &PgPool,
    owner_org: Option<Ulid>,
    kind: &str,
    max_role: &str,
    jwt: Option<(&str, &str)>,
) -> Result<Ulid, sqlx::Error> {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO identity_providers (id, owner_org, name, kind, config, max_role, jwt_issuer, jwt_audience) \
         VALUES ($1, $2, $3, $4, '{}', $5, $6, $7)",
        to_uuid(id),
        owner_org.map(to_uuid),
        format!("idp-{id}"),
        kind,
        max_role,
        jwt.map(|(iss, _)| iss),
        jwt.map(|(_, aud)| aud)
    )
    .execute(pool)
    .await?;
    Ok(id)
}

async fn claim_domain(pool: &PgPool, org: Ulid, domain: &str) -> Result<Ulid, sqlx::Error> {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO org_email_domains (id, domain, org_id, status, challenge_token) \
         VALUES ($1, $2, $3, 'pending', 'challenge')",
        to_uuid(id),
        domain,
        to_uuid(org)
    )
    .execute(pool)
    .await?;
    Ok(id)
}

async fn insert_mapping(
    pool: &PgPool,
    provider: Ulid,
    platform_role: Option<&str>,
    org: Option<Ulid>,
    team: Option<Ulid>,
    role: Option<&str>,
) -> Result<(), sqlx::Error> {
    sqlx::query!(
        "INSERT INTO idp_role_mappings (id, provider_id, match_kind, match_value, target_platform_role, \
         target_org_id, target_team_id, target_role, confirm_platform_role) \
         VALUES ($1, $2, 'group', 'admins', $3, $4, $5, $6, $3::text IS NOT NULL)",
        to_uuid(Ulid::new()),
        to_uuid(provider),
        platform_role,
        org.map(to_uuid),
        team.map(to_uuid),
        role
    )
    .execute(pool)
    .await
    .map(drop)
}

async fn insert_invitation(
    pool: &PgPool,
    t: FixtureIds,
    team: Option<Ulid>,
    role: &str,
) -> Result<(), sqlx::Error> {
    sqlx::query!(
        "INSERT INTO invitations (id, org_id, team_id, email, role, token_sha256, expires_at, created_by) \
         VALUES ($1, $2, $3, (SELECT lower(email) FROM users WHERE id = $4), $5, sha256(gen_random_uuid()::text::bytea), now() + interval '7 days', 'test')",
        to_uuid(Ulid::new()),
        to_uuid(t.org),
        team.map(to_uuid),
        to_uuid(t.user),
        role
    )
    .execute(pool)
    .await
    .map(drop)
}

fn assert_sqlstate(result: Result<impl std::fmt::Debug, sqlx::Error>, code: &str, case: &str) {
    let err = result.expect_err(case);
    assert_eq!(sqlstate(err).as_deref(), Some(code), "{case}");
}

#[tokio::test]
async fn p6_identity_constraints() {
    let db = TestDb::fresh("schema_p6_identity").unwrap();
    let pool = db.pool().await.unwrap();
    let t = TenantFixture::insert_org_team_key(&pool).await.unwrap();

    for kind in ["identity_secret", "saml_sp_keypair"] {
        sqlx::query!(
            "INSERT INTO credentials (id, owner_org, name, credential_kind, ciphertext, wrapped_dek, kek_id) \
             VALUES ($1, $2, $3, $3, '\\x00', '\\x00', 'kek-1')",
            to_uuid(Ulid::new()),
            to_uuid(t.org),
            kind
        )
        .execute(&pool)
        .await
        .unwrap();
    }

    let platform_hook = insert_provider(&pool, None, "custom_auth_webhook", "platform_admin", None);
    platform_hook.await.unwrap();
    let org_hook = insert_provider(&pool, Some(t.org), "custom_auth_webhook", "member", None);
    assert_sqlstate(org_hook.await, "23514", "org-scoped custom_auth_webhook");
    let org_admin_cap = insert_provider(&pool, Some(t.org), "oidc", "platform_admin", None);
    assert_sqlstate(
        org_admin_cap.await,
        "23514",
        "org-scoped platform_admin cap",
    );
    let jwt_without_audience = insert_provider(&pool, None, "jwt", "member", None);
    assert_sqlstate(
        jwt_without_audience.await,
        "23514",
        "jwt without issuer and audience",
    );

    let jwt = Some(("https://iss.example", "aud-1"));
    let first_jwt = insert_provider(&pool, None, "jwt", "member", jwt)
        .await
        .unwrap();
    let second_jwt = insert_provider(&pool, Some(t.org), "jwt", "member", jwt);
    assert_sqlstate(
        second_jwt.await,
        "23505",
        "enabled jwt providers share (iss, aud)",
    );
    sqlx::query!(
        "UPDATE identity_providers SET enabled = false WHERE id = $1",
        to_uuid(first_jwt)
    )
    .execute(&pool)
    .await
    .unwrap();
    insert_provider(&pool, Some(t.org), "jwt", "member", jwt)
        .await
        .unwrap();

    let other_org = insert_org(&pool, "schema-p6-other-org").await;
    let claim = claim_domain(&pool, t.org, "corp.example").await.unwrap();
    let rival = claim_domain(&pool, other_org, "corp.example");
    assert_sqlstate(rival.await, "23505", "second live claim of a domain");
    assert_sqlstate(
        claim_domain(&pool, other_org, "Corp.example").await,
        "23514",
        "upper-case domain",
    );
    sqlx::query!(
        "UPDATE org_email_domains SET status = 'revoked' WHERE id = $1",
        to_uuid(claim)
    )
    .execute(&pool)
    .await
    .unwrap();
    claim_domain(&pool, other_org, "corp.example")
        .await
        .unwrap();

    let oidc = insert_provider(&pool, None, "oidc", "platform_admin", None)
        .await
        .unwrap();
    let both_targets = insert_mapping(&pool, oidc, None, Some(t.org), Some(t.team), Some("member"));
    assert_sqlstate(
        both_targets.await,
        "23514",
        "mapping with org and team targets",
    );
    let platform_with_role = insert_mapping(
        &pool,
        oidc,
        Some("platform_admin"),
        None,
        None,
        Some("member"),
    );
    assert_sqlstate(
        platform_with_role.await,
        "23514",
        "platform mapping with a tenant role",
    );
    insert_mapping(&pool, oidc, Some("platform_admin"), None, None, None)
        .await
        .unwrap();
    insert_mapping(&pool, oidc, None, None, Some(t.team), Some("team_admin"))
        .await
        .unwrap();

    let dangling = sqlx::query!(
        "UPDATE users SET managed_by_provider_id = $1 WHERE id = $2",
        to_uuid(Ulid::new()),
        to_uuid(t.user)
    )
    .execute(&pool)
    .await;
    assert_sqlstate(dangling, "23503", "user managed by a missing provider");

    let foreign_team = TenantFixture::insert_org_team_key(&pool)
        .await
        .unwrap()
        .team;
    assert_sqlstate(
        insert_invitation(&pool, t, Some(foreign_team), "member").await,
        "23503",
        "invitation team outside its org",
    );
    assert_sqlstate(
        insert_invitation(&pool, t, Some(t.team), "org_admin").await,
        "23514",
        "org_admin invitation bound to a team",
    );
    insert_invitation(&pool, t, Some(t.team), "member")
        .await
        .unwrap();
    insert_invitation(&pool, t, None, "org_admin")
        .await
        .unwrap();

    let shape = sqlx::query!(
        r#"SELECT (SELECT count(*) FROM information_schema.columns
                   WHERE table_name = 'users' AND column_name = 'idp_subject') AS "idp_subject!",
                  (SELECT count(*) FROM platform_settings) AS "settings!",
                  (SELECT auth_policy FROM organizations WHERE id = $1) AS "auth_policy!""#,
        to_uuid(t.org)
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!((shape.idp_subject, shape.settings), (0, 1));
    let policy: OrgAuthPolicy = serde_json::from_value(shape.auth_policy).unwrap();
    assert_eq!(policy, OrgAuthPolicy::default());
}

async fn insert_mcp_server(
    pool: &PgPool,
    owner_org: Option<Ulid>,
    name: &str,
    short_prefix: Option<&str>,
    transport: &str,
    url: Option<&str>,
    stdio_spec: Option<Ulid>,
) -> Result<Ulid, sqlx::Error> {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO mcp_servers (id, owner_org, name, short_prefix, transport, url, stdio_spec_id, auth)
         VALUES ($1, $2, $3, $4, $5, $6, $7, '{}')",
        to_uuid(id),
        owner_org.map(to_uuid),
        name,
        short_prefix,
        transport,
        url,
        stdio_spec.map(to_uuid)
    )
    .execute(pool)
    .await?;
    Ok(id)
}

async fn insert_stdio_spec(pool: &PgPool, user: Ulid, name: &str) -> Ulid {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO mcp_stdio_specs (id, name, version, spec, created_by_user_id)
         VALUES ($1, $2, 1, '{}', $3)",
        to_uuid(id),
        name,
        to_uuid(user)
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn insert_global_model_group(pool: &PgPool, name: &str) -> Ulid {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO model_groups (id, name) VALUES ($1, $2)",
        to_uuid(id),
        name
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

#[tokio::test]
async fn p7_tables_exist_with_constraints() {
    let db = TestDb::fresh("schema_p7_constraints").unwrap();
    let pool = db.pool().await.unwrap();
    let t = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let https = Some("https://mcp.example.test/mcp");

    let spec = insert_stdio_spec(&pool, t.user, "fs_tools").await;
    assert_sqlstate(
        insert_mcp_server(&pool, Some(t.org), "local", None, "stdio", None, Some(spec)).await,
        "23514",
        "stdio server owned by an organization",
    );
    assert_sqlstate(
        insert_mcp_server(&pool, None, "nospec", None, "stdio", None, None).await,
        "23514",
        "stdio server without a spec",
    );
    assert_sqlstate(
        insert_mcp_server(&pool, None, "withspec", None, "http", https, Some(spec)).await,
        "23514",
        "http server pointing at a stdio spec",
    );
    assert_sqlstate(
        insert_mcp_server(&pool, None, "nourl", None, "http", None, None).await,
        "23514",
        "http server without url",
    );
    assert_sqlstate(
        insert_mcp_server(&pool, None, "Bad-Name", None, "http", https, None).await,
        "23514",
        "name outside the prefix character set",
    );
    insert_mcp_server(&pool, None, "local", Some("fs"), "stdio", None, Some(spec))
        .await
        .unwrap();

    let global = insert_mcp_server(&pool, None, "files", Some("files"), "http", https, None)
        .await
        .unwrap();
    assert_sqlstate(
        insert_mcp_server(&pool, None, "files", None, "http", https, None).await,
        "23505",
        "two global servers with one name",
    );
    assert_sqlstate(
        insert_mcp_server(
            &pool,
            Some(t.org),
            "other",
            Some("files"),
            "http",
            https,
            None,
        )
        .await,
        "23505",
        "short prefix is global",
    );
    insert_mcp_server(&pool, Some(t.org), "files", None, "http", https, None)
        .await
        .unwrap();
    insert_mcp_server(&pool, Some(t.org), "second", None, "http", https, None)
        .await
        .unwrap();
    sqlx::query!(
        "UPDATE mcp_servers SET deleted_at = now() WHERE id = $1",
        to_uuid(global)
    )
    .execute(&pool)
    .await
    .unwrap();
    insert_mcp_server(&pool, None, "files", Some("files"), "http", https, None)
        .await
        .expect("a soft-deleted server frees its name and prefix");

    let group = insert_global_model_group(&pool, "g").await;
    let toolset = Ulid::new();
    sqlx::query!(
        "INSERT INTO mcp_toolsets (id, name) VALUES ($1, 'ts')",
        to_uuid(toolset)
    )
    .execute(&pool)
    .await
    .unwrap();
    let grant = |model_group: Option<Ulid>, server: Option<Ulid>, set: Option<Ulid>| {
        let pool = pool.clone();
        async move {
            sqlx::query!(
                "INSERT INTO grants (id, model_group_id, mcp_server_id, mcp_toolset_id, org_id, created_by_user_id)
                 VALUES ($1, $2, $3, $4, $5, $6)",
                to_uuid(Ulid::new()),
                model_group.map(to_uuid),
                server.map(to_uuid),
                set.map(to_uuid),
                to_uuid(t.org),
                to_uuid(t.user)
            )
            .execute(&pool)
            .await
        }
    };
    assert_sqlstate(
        grant(None, None, None).await,
        "23514",
        "grant without a resource",
    );
    assert_sqlstate(
        grant(Some(group), Some(global), None).await,
        "23514",
        "grant with two resources",
    );
    grant(Some(group), None, None).await.unwrap();
    grant(None, Some(global), None).await.unwrap();
    assert_sqlstate(
        grant(None, Some(global), None).await,
        "23505",
        "duplicate mcp server grant",
    );
    grant(None, None, Some(toolset)).await.unwrap();

    let access_group = Ulid::new();
    sqlx::query!(
        "INSERT INTO access_groups (id, name) VALUES ($1, 'ag')",
        to_uuid(access_group)
    )
    .execute(&pool)
    .await
    .unwrap();
    let member = |model_group: Option<Ulid>, server: Option<Ulid>| {
        let pool = pool.clone();
        async move {
            sqlx::query!(
                "INSERT INTO access_group_members (id, access_group_id, model_group_id, mcp_server_id)
                 VALUES ($1, $2, $3, $4)",
                to_uuid(Ulid::new()),
                to_uuid(access_group),
                model_group.map(to_uuid),
                server.map(to_uuid)
            )
            .execute(&pool)
            .await
        }
    };
    assert_sqlstate(
        member(Some(group), Some(global)).await,
        "23514",
        "member with two kinds",
    );
    assert_sqlstate(member(None, None).await, "23514", "member without a kind");
    member(None, Some(global)).await.unwrap();
    assert_sqlstate(
        member(None, Some(global)).await,
        "23505",
        "duplicate member",
    );

    let added = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM information_schema.columns
           WHERE table_name = 'mcp_servers'
             AND column_name IN ('variables', 'allow_caller_credential_override', 'retry_read_only',
                                 'core_tools', 'token_validation', 'identity_binding',
                                 'discovery_mode', 'dcr_mode')"#
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(added, 8);
}

#[tokio::test]
async fn p7_server_children_follow_the_server_hard_delete_not_the_soft_delete() {
    let db = TestDb::fresh("schema_p7_cascade").unwrap();
    let pool = db.pool().await.unwrap();
    let t = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let server = insert_mcp_server(
        &pool,
        None,
        "files",
        None,
        "http",
        Some("https://mcp.example.test/mcp"),
        None,
    )
    .await
    .unwrap();
    sqlx::query!(
        "INSERT INTO mcp_user_credentials (id, user_id, org_id, server_id, kind, ciphertext, dek_wrapped)
         VALUES ($1, $2, $3, $4, 'api_key', decode('01', 'hex'), decode('02', 'hex'))",
        to_uuid(Ulid::new()),
        to_uuid(t.user),
        to_uuid(t.org),
        to_uuid(server)
    )
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query!(
        "INSERT INTO mcp_tools (id, server_id, tool_name) VALUES ($1, $2, 'echo')",
        to_uuid(Ulid::new()),
        to_uuid(server)
    )
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query!(
        "INSERT INTO mcp_tool_prices (server_id, tool_name, unit_price) VALUES ($1, '*', 0.01)",
        to_uuid(server)
    )
    .execute(&pool)
    .await
    .unwrap();
    let children = || async {
        sqlx::query_scalar!(
            r#"SELECT (SELECT count(*) FROM mcp_user_credentials) + (SELECT count(*) FROM mcp_tools)
                      + (SELECT count(*) FROM mcp_tool_prices) AS "n!""#
        )
        .fetch_one(&pool)
        .await
        .unwrap()
    };

    sqlx::query!(
        "UPDATE mcp_servers SET deleted_at = now() WHERE id = $1",
        to_uuid(server)
    )
    .execute(&pool)
    .await
    .unwrap();
    assert_eq!(children().await, 3);
    sqlx::query!("DELETE FROM mcp_servers WHERE id = $1", to_uuid(server))
        .execute(&pool)
        .await
        .unwrap();
    assert_eq!(children().await, 0);
}

#[tokio::test]
async fn org_deks_mirror_team_deks() {
    let db = TestDb::fresh("schema_org_deks").unwrap();
    let pool = db.pool().await.unwrap();
    let columns = |table: &'static str, key: &'static str| {
        let pool = pool.clone();
        async move {
            sqlx::query!(
                r#"SELECT CASE WHEN column_name = $2 THEN 'owner' ELSE column_name::text END AS "name!",
                          data_type::text AS "data_type!", is_nullable::text AS "nullable!"
                   FROM information_schema.columns WHERE table_name = $1 ORDER BY 1"#,
                table,
                key
            )
            .fetch_all(&pool)
            .await
            .unwrap()
            .into_iter()
            .map(|r| (r.name, r.data_type, r.nullable))
            .collect::<Vec<_>>()
        }
    };
    let team = columns("team_deks", "team_id").await;
    assert_eq!(team.len(), 5);
    assert_eq!(columns("org_deks", "org_id").await, team);
}

#[tokio::test]
async fn credential_kind_check_matches_domain_all_seventeen() {
    let db = TestDb::fresh("schema_credential_kinds").unwrap();
    let pool = db.pool().await.unwrap();
    assert_eq!(CredentialKind::ALL.len(), 17);
    for kind in CredentialKind::ALL {
        // [用户裁定 2026-12-05：ruling 47] `oauth_device` is only a personal connection template:
        // its row must be marked `per_user_oauth` for a personal-connection provider.
        let personal = kind == CredentialKind::OauthDevice;
        sqlx::query!(
            "INSERT INTO credentials (id, name, credential_kind, allowed_provider, per_user_oauth,
                                      ciphertext, wrapped_dek, kek_id)
             VALUES ($1, $2, $3, $4, $5, decode('01', 'hex'), decode('02', 'hex'), 'k1')",
            to_uuid(Ulid::new()),
            kind.name(),
            kind.name(),
            personal.then_some("github_copilot"),
            personal
        )
        .execute(&pool)
        .await
        .unwrap_or_else(|e| panic!("{} rejected by the CHECK: {e}", kind.name()));
    }
    let err = sqlx::query!(
        "INSERT INTO credentials (id, name, credential_kind, ciphertext, wrapped_dek, kek_id)
         VALUES ($1, 'bogus', 'not_a_kind', decode('01', 'hex'), decode('02', 'hex'), 'k1')",
        to_uuid(Ulid::new())
    )
    .execute(&pool)
    .await
    .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some("23514"));
}

#[tokio::test]
async fn event_outbox_kind_check_includes_mcp() {
    let db = TestDb::fresh("schema_outbox_mcp").unwrap();
    let pool = db.pool().await.unwrap();
    sqlx::query!(
        "INSERT INTO event_outbox (event_id, kind, metadata) VALUES (gen_random_uuid(), 'mcp', '{}')"
    )
    .execute(&pool)
    .await
    .unwrap();
    let err = sqlx::query!(
        "INSERT INTO event_outbox (event_id, kind, metadata) VALUES (gen_random_uuid(), 'mcp_x', '{}')"
    )
    .execute(&pool)
    .await
    .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some("23514"));
}

#[tokio::test]
#[allow(
    clippy::disallowed_methods,
    reason = "role names and the grant block are only known at run time"
)]
async fn sandbox_privileges_split_between_runner_and_gateway_roles() {
    const SCHEMA_SQL: &str = include_str!("../../../../scripts/schema.sql");
    let db = TestDb::fresh("schema_sandbox_roles").unwrap();
    let pool = db.pool().await.unwrap();
    let can_create = sqlx::query_scalar!(
        r#"SELECT rolcreaterole OR rolsuper AS "can!" FROM pg_roles WHERE rolname = current_user"#
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    if !can_create {
        let mode = litellm_test_suite::live::mode().unwrap();
        let log = litellm_test_suite::live::skip_log().unwrap();
        let name =
            "infra_postgres::schema::sandbox_privileges_split_between_runner_and_gateway_roles";
        litellm_test_suite::live::evaluate(mode, name, &["test account with CREATEROLE"], log)
            .unwrap();
        return;
    }
    let tag = Ulid::new().to_string().to_lowercase();
    let runner = format!("lgw_t_{tag}_runner");
    let gateway = format!("lgw_t_{tag}_gateway");
    let start = SCHEMA_SQL.find("DO $$").unwrap();
    let end = start + SCHEMA_SQL[start..].find("$$;").unwrap() + 3;
    let grants = SCHEMA_SQL[start..end]
        .replace("sandbox_runner", &runner)
        .replace("gateway", &gateway);
    sqlx::raw_sql(&format!("CREATE ROLE {runner}; CREATE ROLE {gateway};"))
        .execute(&pool)
        .await
        .unwrap();
    sqlx::raw_sql(&grants).execute(&pool).await.unwrap();

    let denied = |role: String, statement: &'static str| {
        let pool = pool.clone();
        async move {
            let mut conn = pool.acquire().await.unwrap();
            sqlx::raw_sql(&format!("SET ROLE {role}"))
                .execute(&mut *conn)
                .await
                .unwrap();
            let outcome = sqlx::raw_sql(statement).execute(&mut *conn).await;
            sqlx::raw_sql("RESET ROLE")
                .execute(&mut *conn)
                .await
                .unwrap();
            outcome.err().and_then(sqlstate)
        }
    };
    let insert = "INSERT INTO sandbox.instances (id, server_id, spec_version, isolation_key, env_fingerprint, state, backend, expires_at)
                  VALUES (gen_random_uuid(), gen_random_uuid(), 1, 'k', decode(repeat('00', 32), 'hex'), 'starting', 'local', now())";
    assert_eq!(
        denied(runner.clone(), "SELECT count(*) FROM credentials")
            .await
            .as_deref(),
        Some("42501")
    );
    assert_eq!(denied(runner.clone(), insert).await, None);
    assert_eq!(
        denied(gateway.clone(), insert).await.as_deref(),
        Some("42501")
    );
    assert_eq!(
        denied(gateway.clone(), "SELECT count(*) FROM sandbox.instances")
            .await
            .as_deref(),
        Some("42501")
    );
    assert_eq!(
        denied(
            gateway.clone(),
            "SELECT count(*) FROM sandbox.instances_view"
        )
        .await,
        None
    );

    sqlx::raw_sql(&format!(
        "DROP OWNED BY {runner}, {gateway}; DROP ROLE {runner}; DROP ROLE {gateway};"
    ))
    .execute(&pool)
    .await
    .unwrap();
}
