//! The search tool lists of teams, projects and users and the organization switch (plan P9
//! Task 32, design §8.23.9) on real PostgreSQL: who may write them, what is stored, and what the
//! audit holds.

use std::time::Duration;

use litellm_app::UlidGen;
use litellm_app::admin::keys::{KeyRequest, OwnerRef};
use litellm_app::inference::search::{AllowanceError, PolicyHolder, SearchAllowances};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{EventId, OrgId, ProjectId, TeamId, UserId};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::search_tools::PgSearchToolRepo;
use litellm_ports::keys::{Issued, KeyError};
use litellm_ports::platform::{SearchAllowanceRepo, SearchRepoError};
use litellm_ports::tenancy::{Actor, AuditActorKind, AuditEntry};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use serde_json::json;
use sqlx::PgPool;
use ulid::Ulid;

use crate::app::identity::network::Rig;
use crate::app::keys::request;
use crate::support::bounded;

struct Env {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    svc: SearchAllowances<PgSearchToolRepo, UlidGen>,
    a: FixtureIds,
    b: FixtureIds,
    project: ProjectId,
    admin_a: Actor,
    platform: Actor,
    nobody: Actor,
}

fn actor(user: Ulid, grants: Vec<RoleGrant>) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session {
                user: UserId::new(user),
            },
            grants,
        },
        audit_id: "test".to_owned(),
    }
}

async fn env(case: &str) -> Env {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-search-allowances".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let a = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let b = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let project = Ulid::new();
    sqlx::query!(
        "INSERT INTO projects (id, org_id, team_id, name) VALUES ($1, $2, $3, 'p')",
        to_uuid(project),
        to_uuid(a.org),
        to_uuid(a.team)
    )
    .execute(&pool)
    .await
    .unwrap();
    let svc = SearchAllowances::new(PgSearchToolRepo::new(&pools), UlidGen);
    let admin_a = actor(
        a.user,
        vec![RoleGrant {
            role: Role::OrgAdmin,
            scope: RoleScope::Org(OrgId::new(a.org)),
        }],
    );
    let platform = actor(
        a.user,
        vec![RoleGrant {
            role: Role::PlatformAdmin,
            scope: RoleScope::Platform,
        }],
    );
    let nobody = actor(a.user, Vec::new());
    Env {
        _db: db,
        pool,
        pools,
        svc,
        a,
        b,
        project: ProjectId::new(project),
        admin_a,
        platform,
        nobody,
    }
}

impl Env {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    fn holders(&self) -> [PolicyHolder; 3] {
        [
            PolicyHolder::Team(TeamId::new(self.a.team)),
            PolicyHolder::Project(self.project),
            PolicyHolder::User(UserId::new(self.a.user)),
        ]
    }
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|name| (*name).to_owned()).collect()
}

#[tokio::test]
async fn an_admin_sets_and_reads_the_list_of_a_team_project_and_user() {
    bounded(async {
        let env = env("search_allow_set").await;
        for holder in env.holders() {
            let writer = match holder {
                PolicyHolder::User(_) => &env.platform,
                PolicyHolder::Team(_) | PolicyHolder::Project(_) => &env.admin_a,
            };
            assert_eq!(
                env.svc.get(writer, holder).await.unwrap(),
                Vec::<String>::new()
            );
            env.svc
                .set(writer, holder, names(&["web", "news", "web"]))
                .await
                .unwrap();
            assert_eq!(
                env.svc.get(writer, holder).await.unwrap(),
                names(&["news", "web"]),
                "{holder:?}"
            );
            env.svc.set(writer, holder, Vec::new()).await.unwrap();
            assert!(env.svc.get(writer, holder).await.unwrap().is_empty());
        }
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_writer_of_another_organization_or_without_roles_sees_nothing() {
    bounded(async {
        let env = env("search_allow_authz").await;
        let admin_b = actor(
            env.b.user,
            vec![RoleGrant {
                role: Role::OrgAdmin,
                scope: RoleScope::Org(OrgId::new(env.b.org)),
            }],
        );
        let team = PolicyHolder::Team(TeamId::new(env.a.team));
        for stranger in [&admin_b, &env.nobody] {
            assert_eq!(
                env.svc.get(stranger, team).await,
                Err(AllowanceError::NotFound)
            );
            assert_eq!(
                env.svc.set(stranger, team, names(&["web"])).await,
                Err(AllowanceError::NotFound)
            );
        }
        assert_eq!(
            env.svc
                .get(&env.admin_a, PolicyHolder::User(UserId::new(env.a.user)))
                .await,
            Err(AllowanceError::NotFound),
            "an organization admin has no reach over a user"
        );
        assert!(env.svc.get(&env.admin_a, team).await.unwrap().is_empty());
        assert_eq!(
            env.svc
                .deny_by_default(&admin_b, OrgId::new(env.a.org))
                .await,
            Err(AllowanceError::NotFound)
        );
        assert_eq!(
            env.svc
                .set_deny_by_default(&env.nobody, OrgId::new(env.a.org), true)
                .await,
            Err(AllowanceError::NotFound)
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn invalid_or_too_many_names_are_refused_and_nothing_is_stored() {
    bounded(async {
        let env = env("search_allow_invalid").await;
        let team = PolicyHolder::Team(TeamId::new(env.a.team));
        for bad in [
            names(&["has space"]),
            names(&[""]),
            vec!["x".repeat(65)],
            (0..1001).map(|n| format!("tool{n}")).collect(),
        ] {
            assert_eq!(
                env.svc.set(&env.admin_a, team, bad).await,
                Err(AllowanceError::Invalid)
            );
        }
        assert!(env.svc.get(&env.admin_a, team).await.unwrap().is_empty());
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn only_a_platform_admin_writes_the_organization_switch_and_it_is_audited() {
    bounded(async {
        let env = env("search_allow_flag").await;
        let org = OrgId::new(env.a.org);
        assert!(!env.svc.deny_by_default(&env.admin_a, org).await.unwrap());
        assert_eq!(
            env.svc.set_deny_by_default(&env.admin_a, org, true).await,
            Err(AllowanceError::Forbidden),
            "an organization admin reads the switch and cannot change it"
        );
        assert!(!env.svc.deny_by_default(&env.admin_a, org).await.unwrap());
        env.svc
            .set_deny_by_default(&env.platform, org, true)
            .await
            .unwrap();
        assert!(env.svc.deny_by_default(&env.admin_a, org).await.unwrap());
        env.svc
            .set_deny_by_default(&env.platform, org, false)
            .await
            .unwrap();
        assert!(!env.svc.deny_by_default(&env.admin_a, org).await.unwrap());
        let audited = sqlx::query_scalar!(
            "SELECT details FROM audit_log WHERE action = 'search_tools.deny_by_default_set' ORDER BY at"
        )
        .fetch_all(&env.pool)
        .await
        .unwrap();
        assert_eq!(audited.len(), 2);
        assert_eq!(audited[0]["after"], true);
        assert_eq!(audited[1]["after"], false);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_list_write_is_audited_with_hashes_and_never_the_names() {
    bounded(async {
        let env = env("search_allow_audit").await;
        let team = PolicyHolder::Team(TeamId::new(env.a.team));
        env.svc
            .set(&env.admin_a, team, names(&["secret-tool-name"]))
            .await
            .unwrap();
        let audited = sqlx::query_scalar!(
            "SELECT details FROM audit_log WHERE action = 'search_tools.allowance_set'"
        )
        .fetch_all(&env.pool)
        .await
        .unwrap();
        assert_eq!(audited.len(), 1);
        assert_eq!(audited[0]["count"], 1);
        assert!(!audited[0].to_string().contains("secret-tool-name"));
        env.close().await;
    })
    .await;
}

fn key_request(rig: &Rig, tools: Vec<String>) -> KeyRequest {
    KeyRequest {
        allowed_search_tools: tools,
        ..request(rig.fx.team, OwnerRef::User(rig.fx.owner))
    }
}

async fn issue(rig: &Rig, name: &str, tools: Vec<String>) -> Result<Issued, KeyError> {
    rig.keys()
        .create(
            &rig.fx.admin,
            key_request(rig, tools),
            name,
            &json!({"name": name}),
        )
        .await
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_key_stores_the_search_tools_it_lists() {
    bounded(async {
        let rig = Rig::new("search_allow_key").await;
        let issued = issue(&rig, "listed", names(&["web", "news"]))
            .await
            .unwrap();
        let stored = sqlx::query_scalar!(
            "SELECT allowed_search_tools FROM api_keys WHERE id = $1",
            to_uuid(issued.key.ulid())
        )
        .fetch_one(rig.fx.h.pools.admin())
        .await
        .unwrap();
        assert_eq!(stored, names(&["web", "news"]));
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_key_refuses_search_tool_names_that_no_tool_can_have() {
    bounded(async {
        let rig = Rig::new("search_allow_key_names").await;
        for bad in [
            names(&[""]),
            names(&["has space"]),
            vec!["x".repeat(65)],
            (0..1001).map(|n| format!("tool{n}")).collect(),
        ] {
            let refused = issue(&rig, "bad", bad).await;
            assert!(matches!(refused, Err(KeyError::Validation(_))));
        }
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_team_admin_reads_the_list_of_its_team_and_cannot_change_it() {
    bounded(async {
        let env = env("search_allow_team_admin").await;
        let team = TeamId::new(env.a.team);
        let team_admin = actor(
            env.a.user,
            vec![RoleGrant {
                role: Role::TeamAdmin,
                scope: RoleScope::Team(team),
            }],
        );
        let holder = PolicyHolder::Team(team);
        assert!(env.svc.get(&team_admin, holder).await.unwrap().is_empty());
        assert_eq!(
            env.svc.set(&team_admin, holder, names(&["web"])).await,
            Err(AllowanceError::Forbidden)
        );
        assert!(env.svc.get(&env.admin_a, holder).await.unwrap().is_empty());
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_write_against_a_list_that_changed_meanwhile_is_a_conflict() {
    bounded(async {
        let env = env("search_allow_conflict").await;
        let repo = PgSearchToolRepo::new(&env.pools);
        let team = PolicyHolder::Team(TeamId::new(env.a.team));
        let entry = AuditEntry {
            id: EventId::new(Ulid::new()),
            actor_kind: AuditActorKind::User,
            actor_id: "test".to_owned(),
        };
        repo.set_allowance(&entry, team, &[], &names(&["web"]))
            .await
            .unwrap();
        let stale = repo
            .set_allowance(&entry, team, &[], &names(&["news"]))
            .await;
        assert_eq!(stale, Err(SearchRepoError::VersionConflict));
        assert_eq!(
            repo.allowance(team).await.unwrap().unwrap().tools,
            names(&["web"])
        );
        env.close().await;
    })
    .await;
}
