use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::pg::{TestDb, sqlstate};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use sqlx::PgPool;
use ulid::Ulid;
use uuid::Uuid;

const CHECK_VIOLATION: &str = "23514";
const UNIQUE_VIOLATION: &str = "23505";
const FOREIGN_KEY_VIOLATION: &str = "23503";

fn new_id() -> Uuid {
    to_uuid(Ulid::new())
}

async fn tenant(pool: &PgPool) -> FixtureIds {
    TenantFixture::insert_org_team_key(pool).await.unwrap()
}

async fn policy(
    pool: &PgPool,
    owner: Option<Uuid>,
    name: &str,
    version_no: i32,
    status: &str,
) -> Result<(), sqlx::Error> {
    sqlx::query!(
        "INSERT INTO policies (id, owner_org, name, version_no, status) VALUES ($1, $2, $3, $4, $5)",
        new_id(),
        owner,
        name,
        version_no,
        status
    )
    .execute(pool)
    .await
    .map(|_| ())
}

async fn prompt(pool: &PgPool, owner: Option<Uuid>, name: &str) -> Uuid {
    let id = new_id();
    sqlx::query!(
        "INSERT INTO prompts (id, owner_org, name, source_kind) VALUES ($1, $2, $3, 'inline')",
        id,
        owner,
        name
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn prompt_version(
    pool: &PgPool,
    prompt_id: Uuid,
    environment: &str,
    version_no: i32,
) -> Result<(), sqlx::Error> {
    sqlx::query!(
        "INSERT INTO prompt_versions (id, prompt_id, environment, version_no, template, content_hash, origin)
         VALUES ($1, $2, $3, $4, '{}'::jsonb, repeat('a', 64), 'api')",
        new_id(),
        prompt_id,
        environment,
        version_no
    )
    .execute(pool)
    .await
    .map(|_| ())
}

async fn memory(
    pool: &PgPool,
    org: Uuid,
    team: Option<Uuid>,
    user: Option<Uuid>,
    key: &str,
    dek_team: Uuid,
) -> Result<(), sqlx::Error> {
    sqlx::query!(
        "INSERT INTO memories (id, org_id, team_id, user_id, key, value_ciphertext, dek_team_id)
         VALUES ($1, $2, $3, $4, $5, '\\x00'::bytea, $6)",
        new_id(),
        org,
        team,
        user,
        key,
        dek_team
    )
    .execute(pool)
    .await
    .map(|_| ())
}

async fn workflow_run(pool: &PgPool, ids: &FixtureIds) -> Uuid {
    let id = new_id();
    sqlx::query!(
        "INSERT INTO workflow_runs (id, org_id, team_id, owner_principal, session_id, workflow_type)
         VALUES ($1, $2, $3, 'principal', $4, 'build')",
        id,
        to_uuid(ids.org),
        to_uuid(ids.team),
        id.to_string()
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn workflow_event(pool: &PgPool, run: Uuid, sequence: i64) -> Result<(), sqlx::Error> {
    sqlx::query!(
        "INSERT INTO workflow_events (id, run_id, event_type, step_name, sequence_number)
         VALUES ($1, $2, 'step.started', 'plan', $3)",
        new_id(),
        run,
        sequence
    )
    .execute(pool)
    .await
    .map(|_| ())
}

async fn model_group(pool: &PgPool) -> Uuid {
    let id = new_id();
    sqlx::query!(
        "INSERT INTO model_groups (id, name) VALUES ($1, $2)",
        id,
        format!("group-{id}")
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn skill(pool: &PgPool) -> Uuid {
    let id = new_id();
    sqlx::query!(
        "INSERT INTO skills (id, name) VALUES ($1, $2)",
        id,
        format!("skill-{id}")
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn search_tool(pool: &PgPool) -> Uuid {
    let id = new_id();
    sqlx::query!(
        "INSERT INTO search_tools (id, name, provider) VALUES ($1, $2, 'provider')",
        id,
        format!("search-{id}")
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn plugin(pool: &PgPool) -> Uuid {
    let id = new_id();
    sqlx::query!(
        "INSERT INTO claude_code_plugins (id, name, manifest) VALUES ($1, $2, '{}'::jsonb)",
        id,
        format!("plugin-{}", id.simple())
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

#[derive(Clone, Copy)]
enum Resource {
    ModelGroup(Uuid),
    Prompt(Uuid),
    Skill(Uuid),
    SearchTool(Uuid),
    Plugin(Uuid),
}

async fn grant_to_org(
    pool: &PgPool,
    resource: Resource,
    org: Uuid,
    user: Uuid,
) -> Result<(), sqlx::Error> {
    let id = new_id();
    match resource {
        Resource::ModelGroup(r) => {
            sqlx::query!(
                "INSERT INTO grants (id, model_group_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
                id,
                r,
                org,
                user
            )
            .execute(pool)
            .await
        }
        Resource::Prompt(r) => {
            sqlx::query!(
                "INSERT INTO grants (id, prompt_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
                id,
                r,
                org,
                user
            )
            .execute(pool)
            .await
        }
        Resource::Skill(r) => {
            sqlx::query!(
                "INSERT INTO grants (id, skill_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
                id,
                r,
                org,
                user
            )
            .execute(pool)
            .await
        }
        Resource::SearchTool(r) => {
            sqlx::query!(
                "INSERT INTO grants (id, search_tool_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
                id,
                r,
                org,
                user
            )
            .execute(pool)
            .await
        }
        Resource::Plugin(r) => {
            sqlx::query!(
                "INSERT INTO grants (id, claude_code_plugin_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
                id,
                r,
                org,
                user
            )
            .execute(pool)
            .await
        }
    }
    .map(|_| ())
}

#[tokio::test]
async fn one_production_version_per_policy_name() {
    let db = TestDb::fresh("p9_schema_policy_production").unwrap();
    let pool = db.pool().await.unwrap();
    let (a, b) = (tenant(&pool).await, tenant(&pool).await);
    let (org_a, org_b) = (Some(to_uuid(a.org)), Some(to_uuid(b.org)));
    policy(&pool, org_a, "pii", 1, "production").await.unwrap();
    let err = policy(&pool, org_a, "pii", 2, "production")
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));
    policy(&pool, org_a, "pii", 2, "published").await.unwrap();
    policy(&pool, org_a, "pii", 3, "draft").await.unwrap();
    policy(&pool, org_b, "pii", 1, "production").await.unwrap();
    policy(&pool, None, "pii", 1, "production").await.unwrap();
    let err = policy(&pool, None, "pii", 2, "production")
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));
}

#[tokio::test]
async fn policy_version_numbers_are_unique_per_name_and_owner() {
    let db = TestDb::fresh("p9_schema_policy_version").unwrap();
    let pool = db.pool().await.unwrap();
    policy(&pool, None, "pii", 1, "draft").await.unwrap();
    let err = policy(&pool, None, "pii", 1, "published")
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));
    let err = policy(&pool, None, "pii", 2, "retired").await.unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
}

#[tokio::test]
async fn prompt_version_unique_per_environment() {
    let db = TestDb::fresh("p9_schema_prompt_version").unwrap();
    let pool = db.pool().await.unwrap();
    let id = prompt(&pool, None, "greeting").await;
    prompt_version(&pool, id, "production", 1).await.unwrap();
    let err = prompt_version(&pool, id, "production", 1)
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));
    prompt_version(&pool, id, "staging", 1).await.unwrap();
    prompt_version(&pool, id, "production", 2).await.unwrap();
    let err = prompt_version(&pool, id, "production", 0)
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
}

#[tokio::test]
async fn memory_key_is_unique_per_org_not_globally() {
    let db = TestDb::fresh("p9_schema_memory_key").unwrap();
    let pool = db.pool().await.unwrap();
    let (a, b) = (tenant(&pool).await, tenant(&pool).await);
    let (org_a, team_a) = (to_uuid(a.org), to_uuid(a.team));
    let (org_b, team_b) = (to_uuid(b.org), to_uuid(b.team));
    memory(&pool, org_a, Some(team_a), None, "k", team_a)
        .await
        .unwrap();
    memory(&pool, org_b, Some(team_b), None, "k", team_b)
        .await
        .unwrap();
    let err = memory(&pool, org_a, Some(team_a), None, "k", team_a)
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));
    let err = memory(&pool, org_a, None, Some(to_uuid(a.user)), "k", team_a)
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));
}

#[tokio::test]
async fn memory_row_requires_team_or_user() {
    let db = TestDb::fresh("p9_schema_memory_owner").unwrap();
    let pool = db.pool().await.unwrap();
    let (a, b) = (tenant(&pool).await, tenant(&pool).await);
    let (org_a, team_a) = (to_uuid(a.org), to_uuid(a.team));
    let err = memory(&pool, org_a, None, None, "orphan", team_a)
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
    memory(
        &pool,
        org_a,
        None,
        Some(to_uuid(a.user)),
        "user-row",
        team_a,
    )
    .await
    .unwrap();
    let err = memory(&pool, org_a, Some(to_uuid(b.team)), None, "cross", team_a)
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(FOREIGN_KEY_VIOLATION));
}

#[tokio::test]
async fn workflow_event_sequence_is_unique_per_run() {
    let db = TestDb::fresh("p9_schema_workflow_sequence").unwrap();
    let pool = db.pool().await.unwrap();
    let ids = tenant(&pool).await;
    let (first, second) = (
        workflow_run(&pool, &ids).await,
        workflow_run(&pool, &ids).await,
    );
    workflow_event(&pool, first, 1).await.unwrap();
    workflow_event(&pool, second, 1).await.unwrap();
    let err = workflow_event(&pool, first, 1).await.unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));
    let err = workflow_event(&pool, first, 0).await.unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
}

#[tokio::test]
async fn grants_resource_check_accepts_exactly_one_resource_column() {
    let db = TestDb::fresh("p9_schema_grants_check").unwrap();
    let pool = db.pool().await.unwrap();
    let ids = tenant(&pool).await;
    let (org, user) = (to_uuid(ids.org), to_uuid(ids.user));
    let resources = [
        Resource::ModelGroup(model_group(&pool).await),
        Resource::Prompt(prompt(&pool, None, "p").await),
        Resource::Skill(skill(&pool).await),
        Resource::SearchTool(search_tool(&pool).await),
        Resource::Plugin(plugin(&pool).await),
    ];
    for resource in resources {
        grant_to_org(&pool, resource, org, user).await.unwrap();
    }
    let (group, prompt_id) = (model_group(&pool).await, prompt(&pool, None, "other").await);
    let two = sqlx::query!(
        "INSERT INTO grants (id, model_group_id, prompt_id, org_id, created_by_user_id)
         VALUES ($1, $2, $3, $4, $5)",
        new_id(),
        group,
        prompt_id,
        org,
        user
    )
    .execute(&pool)
    .await
    .unwrap_err();
    assert_eq!(sqlstate(two).as_deref(), Some(CHECK_VIOLATION));
    let none = sqlx::query!(
        "INSERT INTO grants (id, org_id, created_by_user_id) VALUES ($1, $2, $3)",
        new_id(),
        org,
        user
    )
    .execute(&pool)
    .await
    .unwrap_err();
    assert_eq!(sqlstate(none).as_deref(), Some(CHECK_VIOLATION));
    let two_grantees = sqlx::query!(
        "INSERT INTO grants (id, model_group_id, org_id, team_id, created_by_user_id)
         VALUES ($1, $2, $3, $4, $5)",
        new_id(),
        group,
        org,
        to_uuid(ids.team),
        user
    )
    .execute(&pool)
    .await
    .unwrap_err();
    assert_eq!(sqlstate(two_grantees).as_deref(), Some(CHECK_VIOLATION));
}

#[tokio::test]
async fn grants_unique_covers_every_resource_column() {
    let db = TestDb::fresh("p9_schema_grants_unique").unwrap();
    let pool = db.pool().await.unwrap();
    let ids = tenant(&pool).await;
    let (org, user) = (to_uuid(ids.org), to_uuid(ids.user));
    let resources = [
        Resource::ModelGroup(model_group(&pool).await),
        Resource::Prompt(prompt(&pool, None, "p").await),
        Resource::Skill(skill(&pool).await),
        Resource::SearchTool(search_tool(&pool).await),
        Resource::Plugin(plugin(&pool).await),
    ];
    for resource in resources {
        grant_to_org(&pool, resource, org, user).await.unwrap();
        let err = grant_to_org(&pool, resource, org, user).await.unwrap_err();
        assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));
    }
    let others = [
        Resource::ModelGroup(model_group(&pool).await),
        Resource::Prompt(prompt(&pool, None, "second").await),
        Resource::Skill(skill(&pool).await),
        Resource::SearchTool(search_tool(&pool).await),
        Resource::Plugin(plugin(&pool).await),
    ];
    for resource in others {
        grant_to_org(&pool, resource, org, user).await.unwrap();
    }
}

#[tokio::test]
async fn blob_chunk_over_8mib_is_rejected() {
    let db = TestDb::fresh("p9_schema_blob_chunk").unwrap();
    let pool = db.pool().await.unwrap();
    let ids = tenant(&pool).await;
    let (blob, team) = (new_id(), to_uuid(ids.team));
    let eight_mib = vec![0_u8; 8 * 1024 * 1024];
    sqlx::query!(
        "INSERT INTO blobs (blob_id, chunk_no, data, sealed_by_team) VALUES ($1, 0, $2, $3)",
        blob,
        eight_mib.as_slice(),
        team
    )
    .execute(&pool)
    .await
    .unwrap();
    let over = vec![0_u8; 8 * 1024 * 1024 + 1];
    let err = sqlx::query!(
        "INSERT INTO blobs (blob_id, chunk_no, data, sealed_by_team) VALUES ($1, 1, $2, $3)",
        blob,
        over.as_slice(),
        team
    )
    .execute(&pool)
    .await
    .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
}

macro_rules! named_table_is_unique_among_live_rows {
    ($pool:expr, $insert:literal, $delete:literal) => {{
        let pool: &PgPool = $pool;
        let (a, b) = (tenant(pool).await, tenant(pool).await);
        let (org_a, org_b) = (Some(to_uuid(a.org)), Some(to_uuid(b.org)));
        let insert = |owner: Option<Uuid>, name: &'static str| async move {
            sqlx::query!($insert, new_id(), owner, name)
                .execute(pool)
                .await
        };
        insert(None, "shared").await.unwrap();
        let err = insert(None, "shared").await.unwrap_err();
        assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));
        insert(org_a, "shared").await.unwrap();
        insert(org_b, "shared").await.unwrap();
        let err = insert(org_a, "shared").await.unwrap_err();
        assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));
        sqlx::query!($delete, "shared").execute(pool).await.unwrap();
        insert(None, "shared").await.unwrap();
    }};
}

#[tokio::test]
async fn owner_org_name_is_unique_with_nulls_not_distinct_for_every_named_resource_table() {
    let db = TestDb::fresh("p9_schema_named_unique").unwrap();
    let pool = db.pool().await.unwrap();
    named_table_is_unique_among_live_rows!(
        &pool,
        "INSERT INTO prompts (id, owner_org, name, source_kind) VALUES ($1, $2, $3, 'inline')",
        "UPDATE prompts SET deleted_at = now() WHERE name = $1 AND owner_org IS NULL"
    );
    named_table_is_unique_among_live_rows!(
        &pool,
        "INSERT INTO skills (id, owner_org, name) VALUES ($1, $2, $3)",
        "UPDATE skills SET deleted_at = now() WHERE name = $1 AND owner_org IS NULL"
    );
    named_table_is_unique_among_live_rows!(
        &pool,
        "INSERT INTO claude_code_plugins (id, owner_org, name, manifest) VALUES ($1, $2, $3, '{}'::jsonb)",
        "UPDATE claude_code_plugins SET deleted_at = now() WHERE name = $1 AND owner_org IS NULL"
    );
    named_table_is_unique_among_live_rows!(
        &pool,
        "INSERT INTO ui_plugins (id, owner_org, name, url) VALUES ($1, $2, $3, 'https://plugin.example.test')",
        "UPDATE ui_plugins SET deleted_at = now() WHERE name = $1 AND owner_org IS NULL"
    );
    named_table_is_unique_among_live_rows!(
        &pool,
        "INSERT INTO subscription_accounts (id, owner_org, name, provider, account_id, monthly_fee, billing_period_start)
         VALUES ($1, $2, $3, 'provider', $3, 10, date '2026-11-01')",
        "UPDATE subscription_accounts SET deleted_at = now() WHERE name = $1 AND owner_org IS NULL"
    );
}

#[tokio::test]
async fn search_tool_name_is_unique_per_owner_among_live_rows() {
    let db = TestDb::fresh("p9_schema_search_name").unwrap();
    let pool = db.pool().await.unwrap();
    named_table_is_unique_among_live_rows!(
        &pool,
        "INSERT INTO search_tools (id, owner_org, name, provider) VALUES ($1, $2, $3, 'provider')",
        "UPDATE search_tools SET deleted_at = now() WHERE name = $1 AND owner_org IS NULL"
    );
}

#[tokio::test]
async fn retention_columns_reject_negative_values_and_default_to_null() {
    let db = TestDb::fresh("p9_schema_retention").unwrap();
    let pool = db.pool().await.unwrap();
    let ids = tenant(&pool).await;
    let (org, team) = (to_uuid(ids.org), to_uuid(ids.team));
    let defaults = sqlx::query!(
        "SELECT o.request_log_retention_days AS org_days, t.body_retention_days AS team_days
           FROM organizations o JOIN teams t ON t.org_id = o.id WHERE o.id = $1 AND t.id = $2",
        org,
        team
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!((defaults.org_days, defaults.team_days), (None, None));
    let err = sqlx::query!(
        "UPDATE organizations SET request_log_retention_days = -1 WHERE id = $1",
        org
    )
    .execute(&pool)
    .await
    .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
    let err = sqlx::query!(
        "UPDATE teams SET body_retention_days = -1 WHERE id = $1",
        team
    )
    .execute(&pool)
    .await
    .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
    sqlx::query!(
        "UPDATE organizations SET request_log_retention_days = 0 WHERE id = $1",
        org
    )
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query!(
        "UPDATE teams SET body_retention_days = 0 WHERE id = $1",
        team
    )
    .execute(&pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn allowed_arrays_default_to_empty_on_every_principal_table() {
    let db = TestDb::fresh("p9_schema_allowed_defaults").unwrap();
    let pool = db.pool().await.unwrap();
    let ids = tenant(&pool).await;
    let team = sqlx::query!(
        "SELECT policies, allowed_prompts, allowed_plugins, allowed_search_tools, allowed_harnesses
           FROM teams WHERE id = $1",
        to_uuid(ids.team)
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    let user = sqlx::query!(
        "SELECT policies, allowed_prompts, allowed_plugins, allowed_search_tools, allowed_harnesses
           FROM users WHERE id = $1",
        to_uuid(ids.user)
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    let key = sqlx::query!(
        "SELECT policies, allowed_prompts, allowed_plugins, allowed_search_tools, allowed_harnesses
           FROM api_keys WHERE id = $1",
        to_uuid(ids.key)
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    for row in [
        (
            team.policies,
            team.allowed_prompts,
            team.allowed_plugins,
            team.allowed_search_tools,
            team.allowed_harnesses,
        ),
        (
            user.policies,
            user.allowed_prompts,
            user.allowed_plugins,
            user.allowed_search_tools,
            user.allowed_harnesses,
        ),
        (
            key.policies,
            key.allowed_prompts,
            key.allowed_plugins,
            key.allowed_search_tools,
            key.allowed_harnesses,
        ),
    ] {
        assert!(row.0.is_empty() && row.1.is_empty() && row.2.is_empty());
        assert!(row.3.is_empty() && row.4.is_empty());
    }
}

async fn agent(pool: &PgPool, owner: Option<Uuid>, name: &str) -> Result<Uuid, sqlx::Error> {
    let id = new_id();
    sqlx::query!(
        "INSERT INTO agents (id, owner_org, name, card, card_version, backend_kind)
         VALUES ($1, $2, $3, '{}'::jsonb, '1.0', 'a2a')",
        id,
        owner,
        name
    )
    .execute(pool)
    .await?;
    Ok(id)
}

async fn sandbox_profile(pool: &PgPool, image: Option<&str>) -> Result<Uuid, sqlx::Error> {
    let id = new_id();
    sqlx::query!(
        "INSERT INTO sandbox_profiles (id, name, backend, image, max_session_seconds, max_turn_seconds, price_per_second, price_per_session)
         VALUES ($1, $2, 'docker', $3, 600, 60, 0, 0)",
        id,
        format!("profile-{id}"),
        image
    )
    .execute(pool)
    .await?;
    Ok(id)
}

#[tokio::test]
async fn agent_name_unique_per_owner_org() {
    let db = TestDb::fresh("p9_schema_agent_name").unwrap();
    let pool = db.pool().await.unwrap();
    named_table_is_unique_among_live_rows!(
        &pool,
        "INSERT INTO agents (id, owner_org, name, card, card_version, backend_kind)
         VALUES ($1, $2, $3, '{}'::jsonb, '1.0', 'a2a')",
        "UPDATE agents SET deleted_at = now() WHERE name = $1 AND owner_org IS NULL"
    );
    named_table_is_unique_among_live_rows!(
        &pool,
        "INSERT INTO sandbox_profiles (id, owner_org, name, backend, max_session_seconds, max_turn_seconds, price_per_second, price_per_session)
         VALUES ($1, $2, $3, 'docker', 600, 60, 0, 0)",
        "UPDATE sandbox_profiles SET deleted_at = now() WHERE name = $1 AND owner_org IS NULL"
    );
}

#[tokio::test]
async fn public_agent_must_be_global() {
    let db = TestDb::fresh("p9_schema_agent_public").unwrap();
    let pool = db.pool().await.unwrap();
    let ids = tenant(&pool).await;
    let org = to_uuid(ids.org);
    let private = agent(&pool, Some(org), "private").await.unwrap();
    let err = sqlx::query!(
        "UPDATE agents SET visibility = 'public', public = true WHERE id = $1",
        private
    )
    .execute(&pool)
    .await
    .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
    let global = agent(&pool, None, "global").await.unwrap();
    sqlx::query!(
        "UPDATE agents SET visibility = 'public', public = true WHERE id = $1",
        global
    )
    .execute(&pool)
    .await
    .unwrap();
    let err = sqlx::query!("UPDATE agents SET public = false WHERE id = $1", global)
        .execute(&pool)
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
}

#[tokio::test]
async fn sandbox_profile_image_requires_digest_form() {
    let db = TestDb::fresh("p9_schema_sandbox_image").unwrap();
    let pool = db.pool().await.unwrap();
    let digest = format!("sha256:{}", "ab".repeat(32));
    sandbox_profile(&pool, Some(&digest)).await.unwrap();
    for bad in [
        "ubuntu:latest",
        "registry.example.test/runner@sha256:abc",
        &format!("sha256:{}", "AB".repeat(32)),
        &format!("sha256:{}", "ab".repeat(31)),
    ] {
        let err = sandbox_profile(&pool, Some(bad)).await.unwrap_err();
        assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION), "{bad}");
    }
}

#[tokio::test]
async fn harness_session_status_accepts_lost_and_rejects_unknown() {
    let db = TestDb::fresh("p9_schema_harness_status").unwrap();
    let pool = db.pool().await.unwrap();
    let ids = tenant(&pool).await;
    let profile = sandbox_profile(&pool, None).await.unwrap();
    for status in litellm_domain::sandbox::session::HarnessSessionState::ALL
        .iter()
        .map(|state| state.name())
    {
        sqlx::query!(
            "INSERT INTO harness_sessions (id, org_id, team_id, owner_principal, harness, profile_id, status, expires_at, max_session_seconds)
             VALUES ($1, $2, $3, 'principal', 'claude_code', $4, $5, now() + interval '1 hour', 3600)",
            new_id(),
            to_uuid(ids.org),
            to_uuid(ids.team),
            profile,
            status
        )
        .execute(&pool)
        .await
        .unwrap();
    }
    let err = sqlx::query!(
        "INSERT INTO harness_sessions (id, org_id, team_id, owner_principal, harness, profile_id, status, expires_at, max_session_seconds)
         VALUES ($1, $2, $3, 'principal', 'claude_code', $4, 'zombie', now() + interval '1 hour', 3600)",
        new_id(),
        to_uuid(ids.org),
        to_uuid(ids.team),
        profile
    )
    .execute(&pool)
    .await
    .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
}

#[tokio::test]
async fn agent_key_must_belong_to_an_existing_agent() {
    let db = TestDb::fresh("p9_schema_agent_key").unwrap();
    let pool = db.pool().await.unwrap();
    let ids = tenant(&pool).await;
    let key = to_uuid(ids.key);
    let err = sqlx::query!(
        "UPDATE api_keys SET agent_id = $1 WHERE id = $2",
        new_id(),
        key
    )
    .execute(&pool)
    .await
    .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(FOREIGN_KEY_VIOLATION));
    let owned = agent(&pool, None, "actor").await.unwrap();
    sqlx::query!(
        "UPDATE api_keys SET agent_id = $1 WHERE id = $2",
        owned,
        key
    )
    .execute(&pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn agent_resource_is_grantable_once_and_a_member_of_exactly_one_kind() {
    let db = TestDb::fresh("p9_schema_agent_grant").unwrap();
    let pool = db.pool().await.unwrap();
    let ids = tenant(&pool).await;
    let (org, user) = (to_uuid(ids.org), to_uuid(ids.user));
    let owned = agent(&pool, None, "shared").await.unwrap();
    let grant = |agent_id: Uuid| {
        let pool = pool.clone();
        async move {
            sqlx::query!(
                "INSERT INTO grants (id, agent_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
                new_id(),
                agent_id,
                org,
                user
            )
            .execute(&pool)
            .await
        }
    };
    grant(owned).await.unwrap();
    let err = grant(owned).await.unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));
    let group = sqlx::query!(
        "INSERT INTO access_groups (id, name) VALUES ($1, 'ag') RETURNING id",
        new_id()
    )
    .fetch_one(&pool)
    .await
    .unwrap()
    .id;
    sqlx::query!(
        "INSERT INTO access_group_members (id, access_group_id, agent_id) VALUES ($1, $2, $3)",
        new_id(),
        group,
        owned
    )
    .execute(&pool)
    .await
    .unwrap();
    let both = sqlx::query!(
        "INSERT INTO access_group_members (id, access_group_id, agent_id, model_group_id) VALUES ($1, $2, $3, $4)",
        new_id(),
        group,
        owned,
        model_group(&pool).await
    )
    .execute(&pool)
    .await
    .unwrap_err();
    assert_eq!(sqlstate(both).as_deref(), Some(CHECK_VIOLATION));
}

#[tokio::test]
async fn spend_events_agent_columns_are_nullable_and_default_null() {
    let db = TestDb::fresh("p9_schema_spend_agent").unwrap();
    let pool = db.pool().await.unwrap();
    let rows = sqlx::query!(
        "SELECT column_name::text AS \"column_name!\", is_nullable::text AS \"is_nullable!\", column_default
           FROM information_schema.columns
          WHERE table_schema = current_schema() AND table_name = 'spend_events'
            AND column_name = ANY($1::text[])",
        &[
            "agent_actor_id".to_owned(),
            "agent_target_id".to_owned(),
            "agent_billing_id".to_owned(),
            "baseline_cost".to_owned(),
            "saved_spend".to_owned(),
        ]
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(rows.len(), 5);
    for row in rows {
        assert_eq!(row.is_nullable, "YES", "{}", row.column_name);
        assert_eq!(row.column_default, None, "{}", row.column_name);
    }
}

async fn router_profile(pool: &PgPool) -> Uuid {
    let id = new_id();
    sqlx::query!(
        "INSERT INTO router_profiles (id, name, kind, config) VALUES ($1, $2, 'semantic', '{}'::jsonb)",
        id,
        format!("profile-{id}")
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn model_group_with_kind(
    pool: &PgPool,
    kind: &str,
    router_profile_id: Option<Uuid>,
) -> Result<(), sqlx::Error> {
    sqlx::query!(
        "INSERT INTO model_groups (id, name, kind, router_profile_id) VALUES ($1, $2, $3, $4)",
        new_id(),
        format!("group-{}", Ulid::new()),
        kind,
        router_profile_id
    )
    .execute(pool)
    .await
    .map(|_| ())
}

async fn shadow_leg(
    pool: &PgPool,
    target_type: &str,
    target_id: Uuid,
    direction: &str,
    baseline_model: Option<&str>,
    router: Uuid,
) -> Result<Uuid, sqlx::Error> {
    let id = new_id();
    sqlx::query!(
        "INSERT INTO shadow_eval_jobs (id, group_id, target_type, target_id, router_group_ids, direction,
                                       baseline_model, judge_model, shadow_percentage, ends_at)
         VALUES ($1, $1, $2, $3, ARRAY[$4::uuid], $5, $6, 'judge', 10, now() + interval '7 days')",
        id,
        target_type,
        target_id,
        router,
        direction,
        baseline_model
    )
    .execute(pool)
    .await?;
    Ok(id)
}

#[tokio::test]
async fn smart_router_kind_requires_profile_id() {
    let db = TestDb::fresh("p9_schema_smart_router_kind").unwrap();
    let pool = db.pool().await.unwrap();
    let profile = router_profile(&pool).await;
    model_group_with_kind(&pool, "smart_router", Some(profile))
        .await
        .unwrap();
    model_group_with_kind(&pool, "exact", None).await.unwrap();
    for (kind, profile_id) in [
        ("smart_router", None),
        ("exact", Some(profile)),
        ("wildcard", Some(profile)),
    ] {
        let err = model_group_with_kind(&pool, kind, profile_id)
            .await
            .unwrap_err();
        assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION), "{kind}");
    }
    let err = model_group_with_kind(&pool, "router", Some(profile))
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
}

#[tokio::test]
async fn router_profile_name_is_unique_per_owner() {
    let db = TestDb::fresh("p9_schema_router_profile_name").unwrap();
    let pool = db.pool().await.unwrap();
    named_table_is_unique_among_live_rows!(
        &pool,
        "INSERT INTO router_profiles (id, owner_org, name, kind, config) VALUES ($1, $2, $3, 'quality', '{}'::jsonb)",
        "UPDATE router_profiles SET deleted_at = now() WHERE name = $1 AND owner_org IS NULL"
    );
}

#[tokio::test]
async fn only_one_active_shadow_leg_per_target_and_direction() {
    let db = TestDb::fresh("p9_schema_shadow_leg").unwrap();
    let pool = db.pool().await.unwrap();
    let router = model_group(&pool).await;
    let target = new_id();
    let first = shadow_leg(&pool, "key", target, "forward", None, router)
        .await
        .unwrap();
    let err = shadow_leg(&pool, "key", target, "forward", None, router)
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));
    shadow_leg(&pool, "key", target, "reverse", Some("baseline"), router)
        .await
        .unwrap();
    shadow_leg(&pool, "team", target, "forward", None, router)
        .await
        .unwrap();
    sqlx::query!(
        "UPDATE shadow_eval_jobs SET stopped_at = now() WHERE id = $1",
        first
    )
    .execute(&pool)
    .await
    .unwrap();
    shadow_leg(&pool, "key", target, "forward", None, router)
        .await
        .unwrap();
}

#[tokio::test]
async fn shadow_eval_job_rejects_inconsistent_direction_and_out_of_range_sampling() {
    let db = TestDb::fresh("p9_schema_shadow_job_checks").unwrap();
    let pool = db.pool().await.unwrap();
    let router = model_group(&pool).await;
    let err = shadow_leg(&pool, "key", new_id(), "reverse", None, router)
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
    let err = shadow_leg(&pool, "key", new_id(), "forward", Some("baseline"), router)
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
    let err = shadow_leg(&pool, "org", new_id(), "forward", None, router)
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
    let job = shadow_leg(&pool, "key", new_id(), "forward", None, router)
        .await
        .unwrap();
    let err = sqlx::query!(
        "UPDATE shadow_eval_jobs SET shadow_percentage = 100.5 WHERE id = $1",
        job
    )
    .execute(&pool)
    .await
    .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
}

#[tokio::test]
async fn adaptive_cells_upsert_adds_deltas() {
    let db = TestDb::fresh("p9_schema_adaptive_cells").unwrap();
    let pool = db.pool().await.unwrap();
    let (profile, group) = (router_profile(&pool).await, model_group(&pool).await);
    for (alpha, beta, samples) in [(1.0_f64, 0.5_f64, 2_i64), (2.0, 0.25, 3)] {
        sqlx::query!(
            "INSERT INTO adaptive_router_cells (router_profile_id, request_type, model_group_id, alpha_delta, beta_delta, total_samples)
             VALUES ($1, 'writing', $2, $3, $4, $5)
             ON CONFLICT (router_profile_id, request_type, model_group_id) DO UPDATE SET
               alpha_delta = adaptive_router_cells.alpha_delta + EXCLUDED.alpha_delta,
               beta_delta = adaptive_router_cells.beta_delta + EXCLUDED.beta_delta,
               total_samples = adaptive_router_cells.total_samples + EXCLUDED.total_samples",
            profile,
            group,
            alpha,
            beta,
            samples
        )
        .execute(&pool)
        .await
        .unwrap();
    }
    let cell = sqlx::query!(
        "SELECT alpha_delta, beta_delta, total_samples FROM adaptive_router_cells
          WHERE router_profile_id = $1 AND model_group_id = $2",
        profile,
        group
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        (cell.alpha_delta, cell.beta_delta, cell.total_samples),
        (3.0, 0.75, 5)
    );
    let err = sqlx::query!(
        "INSERT INTO adaptive_router_cells (router_profile_id, request_type, model_group_id) VALUES ($1, 'poetry', $2)",
        profile,
        group
    )
    .execute(&pool)
    .await
    .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
}

#[tokio::test]
async fn rollup_session_hash_over_256_chars_is_stored_as_digest_form() {
    let db = TestDb::fresh("p9_schema_rollup_hash").unwrap();
    let pool = db.pool().await.unwrap();
    let ids = tenant(&pool).await;
    let router = model_group(&pool).await;
    let insert = |session_hash: String| {
        let pool = pool.clone();
        async move {
            sqlx::query!(
                "INSERT INTO smart_router_session_rollups
                   (router_group_id, principal_kind, principal_id, session_hash, org_id, router_type,
                    first_turn_at, last_turn_at, last_group)
                 VALUES ($1, 'api_key', $2, $3, $4, 'complexity', now(), now(), 'target')",
                router,
                to_uuid(ids.key),
                session_hash,
                to_uuid(ids.org)
            )
            .execute(&pool)
            .await
        }
    };
    insert("s".repeat(256)).await.unwrap();
    insert(format!("sha256:{}", "ab".repeat(32))).await.unwrap();
    let err = insert("s".repeat(257)).await.unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
}

#[tokio::test]
async fn provider_budget_is_unique_per_owner_and_provider_with_a_valid_period() {
    let db = TestDb::fresh("p9_schema_provider_budget").unwrap();
    let pool = db.pool().await.unwrap();
    let ids = tenant(&pool).await;
    let insert = |owner: Option<Uuid>, period: &'static str| {
        let pool = pool.clone();
        async move {
            sqlx::query!(
                "INSERT INTO provider_budgets (id, owner_org, provider, budget_limit, time_period)
                 VALUES ($1, $2, 'provider', 100, $3)",
                new_id(),
                owner,
                period
            )
            .execute(&pool)
            .await
        }
    };
    insert(None, "1d").await.unwrap();
    let err = insert(None, "30d").await.unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));
    insert(Some(to_uuid(ids.org)), "1mo").await.unwrap();
    let err = insert(None, "daily").await.unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
}
