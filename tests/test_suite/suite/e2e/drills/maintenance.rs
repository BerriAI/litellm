//! The maintenance mode trail and the post-restore gate (design §13.1): lifting the mode is
//! audited, and a restore never brings back a key revoked or a response deleted after the restore
//! point. The switch itself (503 refusal, readiness, paused recovery, the idempotent import and its
//! `platform_admin` rule) is covered by `server::p10_maintenance`.

use std::path::Path;
use std::process::{Command, Output};
use std::time::{Duration, Instant};

use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::OrgId;
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::dist_dir;
use litellm_test_suite::pg::TestDb;
use litellm_test_suite::server::run;
use litellm_test_suite::tenant::{GroupPolicy, ModelFixture};
use serde_json::Value;
use serial_test::serial;
use sqlx::PgPool;
use ulid::Ulid;
use url::Url;

use super::support::{assert_pg_clients_match_the_server, chat, pg_tool, require_binary};
use crate::server::p3_wiring::{DEFAULT_UPSTREAM_MODEL, Gateway, Upstream};
use crate::server::{Fixture, STARTUP, is_step, set};

const ADMIN_EMAIL: &str = "root@example.test";

fn with_maintenance(fx: &Fixture, on: bool) -> toml::Table {
    let mut config = fx.config();
    set(&mut config, "billing.maintenance", toml::Value::Boolean(on));
    set(
        &mut config,
        "http.egress.allow_private_cidrs",
        toml::Value::Array(vec![toml::Value::String("127.0.0.0/8".to_owned())]),
    );
    config
}

async fn started(
    fx: &Fixture,
    case: &str,
    maintenance: bool,
) -> litellm_test_suite::server::ServerProcess {
    let server = fx.spawn(case, &with_maintenance(fx, maintenance), &[]);
    server
        .wait_for_log(|line| is_step(line, "ready"), STARTUP)
        .await
        .unwrap();
    server
}

/// `(action, actor_kind, actor_id, details)` of every maintenance audit row, oldest first.
async fn maintenance_rows(pool: &PgPool) -> Vec<(String, String, String, Value)> {
    sqlx::query!(
        r#"SELECT action, actor_kind, actor_id, details FROM audit_log
            WHERE action IN ('maintenance.entered', 'maintenance.lifted') ORDER BY at, id"#
    )
    .fetch_all(pool)
    .await
    .unwrap()
    .into_iter()
    .map(|row| (row.action, row.actor_kind, row.actor_id, row.details))
    .collect()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn lifting_maintenance_writes_an_audit_row() {
    let fx = Fixture::new("e2e_drills_maintenance_audit");
    let pool = fx.db.pool().await.unwrap();

    let mut first = started(&fx, "e2e_drills_maintenance_audit_on", true).await;
    let rows = maintenance_rows(&pool).await;
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0].0, "maintenance.entered");
    assert_eq!(rows[0].1, "system");
    assert!(rows[0].2.starts_with("instance:"), "{:?}", rows[0]);
    assert_eq!(rows[0].3["previous_state"], "off");
    assert_eq!(rows[0].3["state"], "on");

    first.sigterm().unwrap();
    first.wait_exit(STARTUP).await.unwrap();
    let _lifted = started(&fx, "e2e_drills_maintenance_audit_off", false).await;
    let rows = maintenance_rows(&pool).await;
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert_eq!(rows[1].0, "maintenance.lifted");
    assert_eq!(rows[1].3["previous_state"], "on");
    assert_eq!(rows[1].3["state"], "off");
    assert_eq!(
        rows[1].3["restore_gate_verified"], false,
        "no gate ran since maintenance began"
    );

    // Another instance starting in the same state changes nothing.
    let _again = started(&fx, "e2e_drills_maintenance_audit_again", false).await;
    assert_eq!(maintenance_rows(&pool).await.len(), 2);
    pool.close().await;
}

fn run_gate(fx: &Fixture, case: &str, maintenance: bool, file: &Path, actor: &str) -> Output {
    let config = dist_dir(case).unwrap().join("litellm.toml");
    std::fs::write(
        &config,
        toml::to_string(&with_maintenance(fx, maintenance)).unwrap(),
    )
    .unwrap();
    let env = fx.env();
    let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (*k, v.as_str())).collect();
    run(
        &[
            "--config",
            config.to_str().unwrap(),
            "restore-gate",
            "--file",
            file.to_str().unwrap(),
            "--actor",
            actor,
        ],
        &env,
    )
    .unwrap()
}

fn text(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

fn write_records(case: &str, lines: &[String]) -> std::path::PathBuf {
    let file = dist_dir(case).unwrap().join("gate.jsonl");
    std::fs::write(&file, lines.join("\n")).unwrap();
    file
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn restore_gate_requires_maintenance_mode_and_a_platform_admin() {
    let fx = Fixture::new("e2e_drills_gate_refusals");
    let pool = fx.db.pool().await.unwrap();
    sqlx::query!(
        "INSERT INTO users (id, email, platform_role) VALUES ($1, 'bill@example.test', 'billing_admin')",
        to_uuid(Ulid::new())
    )
    .execute(&pool)
    .await
    .unwrap();
    let file = write_records(
        "e2e_drills_gate_refusals_file",
        &[format!(
            r#"{{"kind":"key_revoked","key_id":"{}"}}"#,
            Ulid::new()
        )],
    );
    let outside = run_gate(
        &fx,
        "e2e_drills_gate_refusals_live",
        false,
        &file,
        ADMIN_EMAIL,
    );
    assert_eq!(outside.status.code(), Some(2), "{}", text(&outside));
    assert!(
        text(&outside).contains("maintenance_required"),
        "{}",
        text(&outside)
    );
    for actor in ["nobody@example.test", "bill@example.test"] {
        let out = run_gate(&fx, "e2e_drills_gate_refusals_actor", true, &file, actor);
        assert_eq!(out.status.code(), Some(1), "{actor}: {}", text(&out));
        assert!(
            text(&out).contains("restore_gate_refused"),
            "{actor}: {}",
            text(&out)
        );
    }
    let verified = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'restore_gate.verified'"#
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(verified, 0, "a refused gate must not leave a verified row");
    pool.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn restore_never_resurrects_revoked_keys_or_deleted_resources() {
    let test = "e2e::drills::restore_never_resurrects_revoked_keys_or_deleted_resources";
    if !require_binary(test, &pg_tool("pg_dump"), "--version")
        || !require_binary(test, &pg_tool("pg_restore"), "--version")
    {
        return;
    }
    let upstream = Upstream::start(Duration::ZERO).await;
    let gateway = Gateway::open_configured(
        "e2e_drills_gate_source",
        &upstream.base,
        DEFAULT_UPSTREAM_MODEL,
        None,
        |_, _| {},
    )
    .await;
    let key = gateway.key().to_owned();
    let ids = gateway.ids();
    let (status, _, body) = chat(gateway.port(), &key).await;
    assert_eq!(status, 200, "the key works before the backup: {body}");
    assert_pg_clients_match_the_server(gateway.pool(), &["pg_dump", "pg_restore"]).await;
    sqlx::query!(
        "INSERT INTO users (id, email, platform_role) VALUES ($1, $2, 'platform_admin')",
        to_uuid(Ulid::new()),
        ADMIN_EMAIL
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    let response_id = format!("resp_{}", Ulid::new());
    sqlx::query!(
        "INSERT INTO responses (id, team_id, owner_user_id, key_id, model_group_id, protocol, status, expires_at)
         SELECT $1::text, $2::uuid, $3::uuid, $4::uuid, id, 'responses', 'completed', now() + interval '1 day'
           FROM model_groups WHERE name = 'chat-main' AND owner_org IS NULL",
        response_id,
        to_uuid(ids.team),
        to_uuid(ids.user),
        to_uuid(ids.key)
    )
    .execute(gateway.pool())
    .await
    .unwrap();

    // The backup point.
    let dump = dist_dir("e2e_drills_gate_files")
        .unwrap()
        .join("backup.dump");
    let out = Command::new(pg_tool("pg_dump"))
        .args(["--format=custom", "--no-owner", "--file"])
        .arg(&dump)
        .arg(gateway.db().url())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "pg_dump: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let restored = TestDb::empty("e2e_drills_gate_target").unwrap();
    let out = Command::new(pg_tool("pg_restore"))
        .args(["--no-owner", "--exit-on-error", "--dbname"])
        .arg(restored.url())
        .arg(&dump)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "pg_restore: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let pool = restored.pool().await.unwrap();
    let fx =
        Fixture::with_db("e2e_drills_gate_restored", restored).with_kek(gateway.kek_material());

    // What the original timeline recorded after the backup: the key was revoked and the response
    // deleted. The restore alone brings both back, and the key works again.
    let file = write_records(
        "e2e_drills_gate_records",
        &[
            format!(r#"{{"kind":"key_revoked","key_id":"{}"}}"#, ids.key),
            format!(r#"{{"kind":"response_deleted","response_id":"{response_id}"}}"#),
            format!(r#"{{"kind":"key_revoked","key_id":"{}"}}"#, Ulid::new()),
            r#"{"kind":"response_deleted","response_id":"resp_never_existed"}"#.to_owned(),
        ],
    );
    let mut resurrected = started(&fx, "e2e_drills_gate_restored_live", false).await;
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let (status, _, body) = chat(resurrected.port(), &key).await;
        if status == 200 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "control: the restored key should work before the gate: {status} {body}"
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    resurrected.sigterm().unwrap();
    resurrected.wait_exit(STARTUP).await.unwrap();

    // Maintenance, then the gate, then the lift.
    let mut maintenance = started(&fx, "e2e_drills_gate_restored_maintenance", true).await;
    let out = run_gate(&fx, "e2e_drills_gate_run", true, &file, ADMIN_EMAIL);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(
        stdout.matches(r#""status":"Reapplied""#).count(),
        2,
        "{stdout}"
    );
    assert_eq!(
        stdout.matches(r#""status":"Absent""#).count(),
        2,
        "{stdout}"
    );
    let again = run_gate(&fx, "e2e_drills_gate_rerun", true, &file, ADMIN_EMAIL);
    assert_eq!(again.status.code(), Some(0), "{}", text(&again));
    let stdout = String::from_utf8_lossy(&again.stdout);
    assert_eq!(
        stdout.matches(r#""status":"AlreadyApplied""#).count(),
        2,
        "an idempotent rerun: {stdout}"
    );
    maintenance.sigterm().unwrap();
    maintenance.wait_exit(STARTUP).await.unwrap();

    let lifted = started(&fx, "e2e_drills_gate_restored_lifted", false).await;
    let (status, _, body) = chat(lifted.port(), &key).await;
    assert_eq!(
        status, 401,
        "the key revoked after the backup is refused after the restore: {body}"
    );
    let deleted = sqlx::query_scalar!(
        r#"SELECT deleted_at IS NOT NULL AS "deleted!" FROM responses WHERE id = $1"#,
        response_id
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert!(
        deleted,
        "the response deleted after the backup is deleted again"
    );
    let rows = maintenance_rows(&pool).await;
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert_eq!(rows[1].0, "maintenance.lifted");
    assert_eq!(rows[1].3["restore_gate_verified"], true, "{rows:?}");
    let revoke = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'key.revoke' AND target_id = $1"#,
        ids.key.to_string()
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        revoke, 1,
        "one audited revocation, the rerun changed nothing"
    );
    pool.close().await;
}

/// The other record kinds of the gate (design 13.1: deletions and narrowing after the restore
/// point) go through the resource's own repository: a project and a prompt are soft-deleted, a
/// membership and a grant are removed, each audited. A second run finds everything in force, a
/// record for a row the database never had is `Absent`.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn restore_gate_reapplies_the_deletions_and_narrowing_of_the_other_resources() {
    let upstream = Upstream::start(Duration::ZERO).await;
    let gateway = Gateway::open_configured(
        "e2e_drills_gate_resources",
        &upstream.base,
        DEFAULT_UPSTREAM_MODEL,
        None,
        |_, _| {},
    )
    .await;
    let pool = gateway.pool();
    let ids = gateway.ids();
    sqlx::query!(
        "INSERT INTO users (id, email, platform_role) VALUES ($1, $2, 'platform_admin')",
        to_uuid(Ulid::new()),
        ADMIN_EMAIL
    )
    .execute(pool)
    .await
    .unwrap();
    let project = Ulid::new();
    sqlx::query!(
        "INSERT INTO projects (id, org_id, team_id, name) VALUES ($1, $2, $3, 'drill-project')",
        to_uuid(project),
        to_uuid(ids.org),
        to_uuid(ids.team)
    )
    .execute(pool)
    .await
    .unwrap();
    let prompt = Ulid::new();
    sqlx::query!(
        "INSERT INTO prompts (id, owner_org, name, source_kind) VALUES ($1, $2, 'drill-prompt', 'inline')",
        to_uuid(prompt),
        to_uuid(ids.org)
    )
    .execute(pool)
    .await
    .unwrap();
    // The fixture gave the key's owner its covering membership; the gate removes that one.
    let membership = Ulid::from(
        sqlx::query_scalar!(
            r#"SELECT id AS "id!" FROM memberships
                WHERE user_id = $1 AND org_id = $2 AND team_id = $3 AND project_id IS NULL"#,
            to_uuid(ids.user),
            to_uuid(ids.org),
            to_uuid(ids.team)
        )
        .fetch_one(pool)
        .await
        .unwrap(),
    );
    let grant = sqlx::query_scalar!(
        r#"SELECT id AS "id!" FROM grants WHERE org_id = $1 AND model_group_id IS NOT NULL LIMIT 1"#,
        to_uuid(ids.org)
    )
    .fetch_one(pool)
    .await
    .unwrap();
    let file = write_records(
        "e2e_drills_gate_resources_file",
        &[
            format!(r#"{{"kind":"project_deleted","project_id":"{project}"}}"#),
            format!(r#"{{"kind":"prompt_deleted","prompt_id":"{prompt}"}}"#),
            format!(r#"{{"kind":"membership_removed","membership_id":"{membership}"}}"#),
            format!(
                r#"{{"kind":"grant_revoked","grant_id":"{}"}}"#,
                Ulid::from(grant)
            ),
            format!(r#"{{"kind":"team_deleted","team_id":"{}"}}"#, Ulid::new()),
        ],
    );
    let out = run_gate_on(&gateway, "e2e_drills_gate_resources_run", &file);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(
        stdout.matches(r#""status":"Reapplied""#).count(),
        4,
        "{stdout}"
    );
    assert_eq!(
        stdout.matches(r#""status":"Absent""#).count(),
        1,
        "{stdout}"
    );

    let project_deleted = sqlx::query_scalar!(
        r#"SELECT deleted_at IS NOT NULL AS "d!" FROM projects WHERE id = $1"#,
        to_uuid(project)
    )
    .fetch_one(pool)
    .await
    .unwrap();
    let prompt_deleted = sqlx::query_scalar!(
        r#"SELECT deleted_at IS NOT NULL AS "d!" FROM prompts WHERE id = $1"#,
        to_uuid(prompt)
    )
    .fetch_one(pool)
    .await
    .unwrap();
    assert!(project_deleted && prompt_deleted);
    let left = sqlx::query_scalar!(
        r#"SELECT (SELECT count(*) FROM memberships WHERE id = $1)
                + (SELECT count(*) FROM grants WHERE id = $2) AS "n!""#,
        to_uuid(membership),
        grant
    )
    .fetch_one(pool)
    .await
    .unwrap();
    assert_eq!(left, 0, "the membership and the grant are removed");
    let audited = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action IN ('project.delete', 'prompt.delete')"#
    )
    .fetch_one(pool)
    .await
    .unwrap();
    assert!(
        audited >= 2,
        "each removal is audited by its own repository, found {audited}"
    );

    let again = run_gate_on(&gateway, "e2e_drills_gate_resources_rerun", &file);
    assert_eq!(again.status.code(), Some(0), "{}", text(&again));
    let stdout = String::from_utf8_lossy(&again.stdout);
    assert_eq!(
        stdout.matches(r#""status":"AlreadyApplied""#).count(),
        2,
        "{stdout}"
    );
    assert_eq!(
        stdout.matches(r#""status":"Absent""#).count(),
        3,
        "{stdout}"
    );
}

/// `run_gate` for a gateway fixture: its servers' configuration and environment, maintenance on.
fn run_gate_on(gateway: &Gateway, case: &str, file: &Path) -> Output {
    let config = dist_dir(case).unwrap().join("litellm.toml");
    let table = gateway.config_with(|config| {
        set(config, "billing.maintenance", toml::Value::Boolean(true));
    });
    std::fs::write(&config, toml::to_string(&table).unwrap()).unwrap();
    let env = gateway.env();
    let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (*k, v.as_str())).collect();
    run(
        &[
            "--config",
            config.to_str().unwrap(),
            "restore-gate",
            "--file",
            file.to_str().unwrap(),
            "--actor",
            ADMIN_EMAIL,
        ],
        &env,
    )
    .unwrap()
}

/// Design 13.1: a model group, a deployment, a search tool and an agent that the original timeline
/// deleted after the restore point are deleted again, each through its own repository. The group
/// record soft-deletes its deployments, so a later record of such a deployment is already in
/// force; a record for a group the database never had is `Absent`; a second run changes nothing.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn restore_gate_reapplies_the_deletions_of_model_groups_deployments_search_tools_and_agents()
{
    let upstream = Upstream::start(Duration::ZERO).await;
    let gateway = Gateway::open_configured(
        "e2e_drills_gate_catalog",
        &upstream.base,
        DEFAULT_UPSTREAM_MODEL,
        None,
        |_, _| {},
    )
    .await;
    let pool = gateway.pool();
    let ids = gateway.ids();
    sqlx::query!(
        "INSERT INTO users (id, email, platform_role) VALUES ($1, $2, 'platform_admin')",
        to_uuid(Ulid::new()),
        ADMIN_EMAIL
    )
    .execute(pool)
    .await
    .unwrap();
    let org = OrgId::new(ids.org);
    let endpoint = Endpoint::Url {
        base_url: Url::parse("https://example.invalid/v1").unwrap(),
    };
    let (params, policy) = (DeploymentParams::default(), GroupPolicy::default());
    let doomed_group = ModelFixture::group(
        pool,
        Some(org),
        "drill-doomed-group",
        ModelGroupKind::Exact,
        &policy,
    )
    .await
    .unwrap();
    let cascaded = ModelFixture::deployment(pool, doomed_group, "openai", &endpoint, "m1", &params)
        .await
        .unwrap();
    let kept_group = ModelFixture::group(
        pool,
        Some(org),
        "drill-kept-group",
        ModelGroupKind::Exact,
        &policy,
    )
    .await
    .unwrap();
    let lone = ModelFixture::deployment(pool, kept_group, "openai", &endpoint, "m2", &params)
        .await
        .unwrap();
    let tool = Ulid::new();
    sqlx::query!(
        "INSERT INTO search_tools (id, owner_org, name, provider) VALUES ($1, $2, 'web', 'brave')",
        to_uuid(tool),
        to_uuid(ids.org)
    )
    .execute(pool)
    .await
    .unwrap();
    let agent = Ulid::new();
    sqlx::query!(
        "INSERT INTO agents (id, owner_org, name, card, card_version, backend_kind, backend_url)
             VALUES ($1, $2, 'private', '{}', '1.0', 'a2a', 'https://agent.example.com/')",
        to_uuid(agent),
        to_uuid(ids.org)
    )
    .execute(pool)
    .await
    .unwrap();
    let file = write_records(
        "e2e_drills_gate_catalog_file",
        &[
            format!(
                r#"{{"kind":"deployment_deleted","deployment_id":"{}"}}"#,
                lone.ulid()
            ),
            format!(
                r#"{{"kind":"model_group_deleted","group_id":"{}"}}"#,
                doomed_group.ulid()
            ),
            format!(
                r#"{{"kind":"deployment_deleted","deployment_id":"{}"}}"#,
                cascaded.ulid()
            ),
            format!(r#"{{"kind":"search_tool_deleted","search_tool_id":"{tool}"}}"#),
            format!(r#"{{"kind":"agent_deleted","agent_id":"{agent}"}}"#),
            format!(
                r#"{{"kind":"model_group_deleted","group_id":"{}"}}"#,
                Ulid::new()
            ),
        ],
    );
    let out = run_gate_on(&gateway, "e2e_drills_gate_catalog_run", &file);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out));
    let stdout = String::from_utf8_lossy(&out.stdout);
    for (status, expected) in [("Reapplied", 4), ("AlreadyApplied", 1), ("Absent", 1)] {
        assert_eq!(
            stdout.matches(&format!(r#""status":"{status}""#)).count(),
            expected,
            "{status}: {stdout}"
        );
    }

    let deleted = sqlx::query_scalar!(
        r#"SELECT (SELECT deleted_at IS NOT NULL FROM model_groups WHERE id = $1)
              AND (SELECT deleted_at IS NOT NULL FROM deployments WHERE id = $2)
              AND (SELECT deleted_at IS NOT NULL FROM deployments WHERE id = $3)
              AND (SELECT deleted_at IS NOT NULL FROM search_tools WHERE id = $4)
              AND (SELECT deleted_at IS NOT NULL FROM agents WHERE id = $5) AS "all_deleted!""#,
        to_uuid(doomed_group.ulid()),
        to_uuid(lone.ulid()),
        to_uuid(cascaded.ulid()),
        to_uuid(tool),
        to_uuid(agent)
    )
    .fetch_one(pool)
    .await
    .unwrap();
    assert!(deleted, "a record was not applied");
    let kept = sqlx::query_scalar!(
        r#"SELECT deleted_at IS NULL AS "live!" FROM model_groups WHERE id = $1"#,
        to_uuid(kept_group.ulid())
    )
    .fetch_one(pool)
    .await
    .unwrap();
    assert!(kept, "the deployment record deleted its group");
    let audited = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action IN ('deployment.delete', 'agent.delete')"#
    )
    .fetch_one(pool)
    .await
    .unwrap();
    assert!(
        audited >= 2,
        "the repositories audit their own removals, found {audited}"
    );

    let again = run_gate_on(&gateway, "e2e_drills_gate_catalog_rerun", &file);
    assert_eq!(again.status.code(), Some(0), "{}", text(&again));
    let stdout = String::from_utf8_lossy(&again.stdout);
    for (status, expected) in [("AlreadyApplied", 5), ("Absent", 1), ("Reapplied", 0)] {
        assert_eq!(
            stdout.matches(&format!(r#""status":"{status}""#)).count(),
            expected,
            "{status}: {stdout}"
        );
    }
}
