//! Prompt persistence (plan P9 Task 7, design §8.23.1) on real PostgreSQL: version numbering,
//! resolution, visibility, soft delete, idempotent create, and what an audit entry holds.

use std::time::Duration;

use litellm_domain::ids::{EventId, OrgId, PromptId, PromptVersionId, TeamId};
use litellm_domain::platform::prompt::template::{PromptTemplate, SourceKind};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::prompts::PgPromptRepo;
use litellm_infra_postgres::revision::read_all;
use litellm_ports::config::ConfigScope;
use litellm_ports::idempotency::IdempotencyKey;
use litellm_ports::platform::{
    AgentScope, CreatedPrompt, NewPrompt, NewVersion, Prompt, PromptRepo, PromptRepoError,
    PromptVersion,
};
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sqlx::PgPool;
use ulid::Ulid;

use super::bounded;

const CANARY: &str = "canary-template-text-5e21";

struct Harness {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    repo: PgPromptRepo,
    a: FixtureIds,
    b: FixtureIds,
}

async fn harness(case: &str) -> Harness {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-prompt-repo".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let repo = PgPromptRepo::new(&pools);
    let a = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let b = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    Harness {
        _db: db,
        pool,
        pools,
        repo,
        a,
        b,
    }
}

impl Harness {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    async fn audit_details(&self, action: &str) -> Vec<Value> {
        sqlx::query_scalar!(
            "SELECT details FROM audit_log WHERE action = $1 ORDER BY id",
            action
        )
        .fetch_all(&self.pool)
        .await
        .unwrap()
    }

    async fn revision(&self, scope: ConfigScope) -> u64 {
        let mut conn = self.pool.acquire().await.unwrap();
        let all = read_all(&mut conn).await.unwrap();
        match scope {
            ConfigScope::Global => all.global,
            ConfigScope::Org(org) => all.orgs.get(&org).copied().unwrap(),
        }
    }
}

fn entry() -> AuditEntry {
    AuditEntry {
        id: EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::System,
        actor_id: "test".to_owned(),
    }
}

fn org(ids: &FixtureIds) -> OrgId {
    OrgId::new(ids.org)
}

fn scope(ids: &FixtureIds) -> AgentScope {
    AgentScope {
        org: org(ids),
        team: Some(TeamId::new(ids.team)),
        project: None,
    }
}

fn template(text: &str) -> PromptTemplate {
    PromptTemplate::from_value(&json!({"content": text, "metadata": {"model": "m"}})).unwrap()
}

fn new_prompt(owner: Option<OrgId>, name: &str, environment: &str, text: &str) -> NewPrompt {
    NewPrompt {
        owner_org: owner,
        name: name.to_owned(),
        source_kind: SourceKind::Inline,
        description: None,
        environment: environment.to_owned(),
        template: template(text),
    }
}

async fn create(h: &Harness, new: &NewPrompt) -> PromptId {
    let id = PromptId::new(Ulid::new());
    h.repo
        .create(
            &entry(),
            id,
            PromptVersionId::new(Ulid::new()),
            new,
            None,
            None,
        )
        .await
        .unwrap();
    id
}

async fn current(h: &Harness, id: PromptId) -> u64 {
    h.repo.get(id).await.unwrap().unwrap().version
}

async fn append(
    h: &Harness,
    id: PromptId,
    expected: u64,
    environment: &str,
    text: &str,
) -> Result<PromptVersion, PromptRepoError> {
    let template = template(text);
    h.repo
        .append_version(
            &entry(),
            id,
            expected,
            &NewVersion {
                id: PromptVersionId::new(Ulid::new()),
                environment,
                template: &template,
                created_by: None,
            },
        )
        .await
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn versions_are_numbered_per_environment_and_resolve_follows_the_selection_rule() {
    bounded(async {
        let h = harness("prompt_repo_resolve").await;
        let owner = Some(org(&h.a));
        let id = create(&h, &new_prompt(owner, "greet", "development", "dev one")).await;
        let v2 = append(&h, id, current(&h, id).await, "development", "dev two")
            .await
            .unwrap();
        let prod = append(&h, id, current(&h, id).await, "production", "prod one")
            .await
            .unwrap();
        assert_eq!((v2.version_no, prod.version_no), (2, 1));

        let (_, served) = h
            .repo
            .resolve_visible(scope(&h.a), "greet", None, None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            (served.environment.as_str(), served.version_no),
            ("production", 1)
        );
        let (_, dev) = h
            .repo
            .resolve_visible(scope(&h.a), "greet", Some("development"), None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(dev.version_no, 2);
        let (_, first) = h
            .repo
            .resolve_visible(scope(&h.a), "greet", Some("development"), Some(1))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(first.template.content(), "dev one");
        let missing = h
            .repo
            .resolve_visible(scope(&h.a), "greet", Some("production"), Some(2))
            .await
            .unwrap();
        assert!(missing.is_none());
        let elsewhere = h
            .repo
            .resolve_visible(scope(&h.b), "greet", None, None)
            .await
            .unwrap();
        assert!(elsewhere.is_none());
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_stale_version_is_a_conflict_and_changes_nothing() {
    bounded(async {
        let h = harness("prompt_repo_stale").await;
        let id = create(&h, &new_prompt(Some(org(&h.a)), "p", "development", "one")).await;
        let stale = current(&h, id).await;
        append(&h, id, stale, "development", "two").await.unwrap();
        assert_eq!(
            append(&h, id, stale, "development", "three")
                .await
                .unwrap_err(),
            PromptRepoError::VersionConflict
        );
        let patched = h
            .repo
            .patch_version(&entry(), id, stale, "development", None, &template("x"))
            .await;
        assert_eq!(patched.unwrap_err(), PromptRepoError::VersionConflict);
        assert_eq!(h.repo.versions(id).await.unwrap().len(), 2);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_patch_rewrites_in_place_and_the_audit_holds_both_hashes_and_no_text() {
    bounded(async {
        let h = harness("prompt_repo_patch").await;
        let id = create(
            &h,
            &new_prompt(
                Some(org(&h.a)),
                "p",
                "development",
                &format!("old {CANARY}"),
            ),
        )
        .await;
        let version = current(&h, id).await;
        let patched = h
            .repo
            .patch_version(
                &entry(),
                id,
                version,
                "development",
                Some(1),
                &template(&format!("new {CANARY}")),
            )
            .await
            .unwrap();
        let rows = h.repo.versions(id).await.unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].template.content(), format!("new {CANARY}"));
        assert_eq!(rows[0].content_hash, rows[0].template.content_hash());
        assert_ne!(patched.hash_before, rows[0].content_hash);
        let audits = h.audit_details("prompt.version_patch").await;
        assert_eq!(audits.len(), 1);
        assert_eq!(audits[0]["hash_before"], patched.hash_before);
        assert_eq!(audits[0]["hash_after"], rows[0].content_hash);
        for action in ["prompt.create", "prompt.version_patch"] {
            for details in h.audit_details(action).await {
                assert!(!details.to_string().contains(CANARY), "{action}");
            }
        }
        let missing = h
            .repo
            .patch_version(
                &entry(),
                id,
                current(&h, id).await,
                "development",
                Some(9),
                &template("x"),
            )
            .await;
        assert_eq!(missing.unwrap_err(), PromptRepoError::NotFound);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_seed_managed_prompt_refuses_every_write() {
    bounded(async {
        let h = harness("prompt_repo_seed").await;
        let id = create(&h, &new_prompt(None, "seeded", "production", "text")).await;
        sqlx::query!(
            "UPDATE prompts SET managed_by = 'seed' WHERE id = $1",
            to_uuid(id.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let version = current(&h, id).await;
        assert!(h.repo.get(id).await.unwrap().unwrap().managed_by_seed);
        assert_eq!(
            append(&h, id, version, "production", "x")
                .await
                .unwrap_err(),
            PromptRepoError::SeedManaged
        );
        assert_eq!(
            h.repo
                .patch_version(&entry(), id, version, "production", None, &template("x"))
                .await
                .unwrap_err(),
            PromptRepoError::SeedManaged
        );
        assert_eq!(
            h.repo.soft_delete(&entry(), id).await.unwrap_err(),
            PromptRepoError::SeedManaged
        );
        assert_eq!(h.repo.versions(id).await.unwrap().len(), 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_soft_delete_hides_every_version_frees_the_name_and_drops_grants() {
    bounded(async {
        let h = harness("prompt_repo_delete").await;
        let id = create(&h, &new_prompt(None, "gone", "development", "one")).await;
        append(&h, id, current(&h, id).await, "production", "two")
            .await
            .unwrap();
        sqlx::query!(
            "INSERT INTO grants (id, prompt_id, team_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
            to_uuid(Ulid::new()),
            to_uuid(id.ulid()),
            to_uuid(h.a.team),
            to_uuid(h.a.user)
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let before = h
            .repo
            .resolve_visible(scope(&h.a), "gone", None, None)
            .await
            .unwrap();
        assert!(before.is_some());
        h.repo.soft_delete(&entry(), id).await.unwrap();
        assert!(h.repo.get(id).await.unwrap().is_none());
        assert!(h.repo.versions(id).await.unwrap().is_empty());
        let gone = h
            .repo
            .resolve_visible(scope(&h.a), "gone", None, None)
            .await
            .unwrap();
        assert!(gone.is_none());
        let grants = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM grants WHERE prompt_id = $1"#,
            to_uuid(id.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(grants, 0);
        assert_eq!(
            h.repo.soft_delete(&entry(), id).await.unwrap_err(),
            PromptRepoError::NotFound
        );
        create(&h, &new_prompt(None, "gone", "development", "again")).await;
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_name_is_unique_per_owner_among_live_prompts() {
    bounded(async {
        let h = harness("prompt_repo_names").await;
        create(&h, &new_prompt(Some(org(&h.a)), "same", "development", "a")).await;
        create(&h, &new_prompt(Some(org(&h.b)), "same", "development", "b")).await;
        create(&h, &new_prompt(None, "same", "development", "g")).await;
        let again = h
            .repo
            .create(
                &entry(),
                PromptId::new(Ulid::new()),
                PromptVersionId::new(Ulid::new()),
                &new_prompt(Some(org(&h.a)), "same", "development", "dup"),
                None,
                None,
            )
            .await;
        assert_eq!(again.unwrap_err(), PromptRepoError::DuplicateName);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn visibility_is_the_own_organization_plus_granted_global_prompts() {
    bounded(async {
        let h = harness("prompt_repo_visible").await;
        let own = create(&h, &new_prompt(Some(org(&h.a)), "own", "development", "x")).await;
        let other = create(&h, &new_prompt(Some(org(&h.b)), "other", "development", "x")).await;
        let granted = create(&h, &new_prompt(None, "granted", "development", "x")).await;
        create(&h, &new_prompt(None, "ungranted", "development", "x")).await;
        sqlx::query!(
            "INSERT INTO grants (id, prompt_id, team_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
            to_uuid(Ulid::new()),
            to_uuid(granted.ulid()),
            to_uuid(h.a.team),
            to_uuid(h.a.user)
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let scope = |ids: &FixtureIds, team: bool| AgentScope {
            org: org(ids),
            team: team.then(|| TeamId::new(ids.team)),
            project: None,
        };
        let sorted = |rows: Vec<Prompt>| {
            let mut ids: Vec<PromptId> = rows.into_iter().map(|row| row.id).collect();
            ids.sort();
            ids
        };
        let mut expected = vec![own, granted];
        expected.sort();
        assert_eq!(
            sorted(h.repo.list_visible(scope(&h.a, true)).await.unwrap()),
            expected
        );
        assert_eq!(
            sorted(h.repo.list_visible(scope(&h.a, false)).await.unwrap()),
            vec![own]
        );
        assert_eq!(
            sorted(h.repo.list_visible(scope(&h.b, true)).await.unwrap()),
            vec![other]
        );
        assert_eq!(h.repo.list_all().await.unwrap().len(), 4);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_idempotent_create_replays_the_first_result_and_refuses_another_request() {
    bounded(async {
        let h = harness("prompt_repo_idempotent").await;
        fn key(digest: u8) -> IdempotencyKey {
            IdempotencyKey {
                principal_id: "principal-1".to_owned(),
                key: "key-1".to_owned(),
                request_sha256: [digest; 32],
            }
        }
        let new = new_prompt(Some(org(&h.a)), "once", "development", "x");
        async fn run(
            h: &Harness,
            new: &NewPrompt,
            digest: u8,
        ) -> Result<CreatedPrompt, PromptRepoError> {
            h.repo
                .create(
                    &entry(),
                    PromptId::new(Ulid::new()),
                    PromptVersionId::new(Ulid::new()),
                    new,
                    None,
                    Some(&key(digest)),
                )
                .await
        }
        let first = run(&h, &new, 1).await.unwrap();
        assert!(!first.replayed);
        let second = run(&h, &new, 1).await.unwrap();
        assert!(second.replayed);
        assert_eq!(second.prompt.id, first.prompt.id);
        assert_eq!(second.version.id, first.version.id);
        assert_eq!(
            run(&h, &new, 2).await.unwrap_err(),
            PromptRepoError::IdempotencyMismatch
        );
        assert_eq!(h.repo.list_all().await.unwrap().len(), 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn every_write_bumps_the_revision_of_its_own_scope_only() {
    bounded(async {
        let h = harness("prompt_repo_revision").await;
        let a = ConfigScope::Org(org(&h.a));
        let b = ConfigScope::Org(org(&h.b));
        let (a0, b0, g0) = (
            h.revision(a).await,
            h.revision(b).await,
            h.revision(ConfigScope::Global).await,
        );
        create(&h, &new_prompt(Some(org(&h.a)), "p", "development", "x")).await;
        assert_eq!(h.revision(a).await, a0 + 1);
        assert_eq!(
            (h.revision(b).await, h.revision(ConfigScope::Global).await),
            (b0, g0)
        );
        create(&h, &new_prompt(None, "g", "development", "x")).await;
        assert_eq!(h.revision(ConfigScope::Global).await, g0 + 1);
        assert_eq!(h.revision(a).await, a0 + 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_prompt_resolves_only_for_the_organization_it_belongs_to_or_was_granted_to() {
    bounded(async {
        let h = harness("prompt_repo_resolve_visible").await;
        let own = create(&h, &new_prompt(Some(org(&h.a)), "shared", "development", "own")).await;
        let global = create(&h, &new_prompt(None, "shared", "development", "global")).await;
        create(&h, &new_prompt(None, "ungranted", "development", "x")).await;
        let foreign = create(&h, &new_prompt(Some(org(&h.b)), "foreign", "development", "x")).await;
        sqlx::query!(
            "INSERT INTO grants (id, prompt_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
            to_uuid(Ulid::new()),
            to_uuid(global.ulid()),
            to_uuid(h.a.org),
            to_uuid(h.a.user)
        )
        .execute(&h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO grants (id, prompt_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
            to_uuid(Ulid::new()),
            to_uuid(global.ulid()),
            to_uuid(h.b.org),
            to_uuid(h.b.user)
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let found = |ids: &FixtureIds, name: &'static str| {
            let scope = scope(ids);
            let repo = h.repo.clone();
            async move {
                repo.resolve_visible(scope, name, None, None)
                    .await
                    .unwrap()
                    .map(|(prompt, _)| prompt.id)
            }
        };
        assert_eq!(found(&h.a, "shared").await, Some(own), "an own prompt shadows a global one");
        assert_eq!(found(&h.b, "shared").await, Some(global), "a granted global prompt resolves");
        assert_eq!(found(&h.a, "ungranted").await, None);
        assert_eq!(found(&h.a, "foreign").await, None, "another organization's prompt does not exist");
        assert_eq!(found(&h.b, "foreign").await, Some(foreign));
        h.close().await;
    })
    .await;
}
