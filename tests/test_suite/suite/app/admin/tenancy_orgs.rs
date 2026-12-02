//! Organization, team, project and membership updates and scoped lists (plan P10 Task 8; design
//! §8.11.2; D3, D7, D8) over real PostgreSQL.

use std::collections::BTreeMap;

use litellm_app::UlidGen;
use litellm_app::admin::tenancy::{Tenancy, TenancyAdmin};
use litellm_app::license::{Gate, GateCounters, LicenseHandle};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{OrgId, ProjectId, TeamId, UserId};
use litellm_infra_postgres::admin_tenancy::PgTenancyAdminRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_ports::tenancy::{
    Actor, NewMembership, NewOrg, NewProject, NewTeam, NewUser, OrgPatch, ProjectPatch, TeamPatch,
    TenancyError,
};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use std::sync::Arc;
use std::time::Duration;
use ulid::Ulid;

type Admin = TenancyAdmin<PgTenancyRepo, PgTenancyAdminRepo, UlidGen, PgLicenseRepo>;

struct Rig {
    _db: TestDb,
    pool: PgPool,
    admin: Admin,
    tenancy: Tenancy<PgTenancyRepo, UlidGen>,
    root: Actor,
    org_a: OrgId,
    org_b: OrgId,
    team_a: TeamId,
    team_b: TeamId,
    project_a: ProjectId,
}

fn actor(user: UserId, role: Role, scope: RoleScope) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant { role, scope }],
        },
        audit_id: user.to_string(),
    }
}

async fn rig(case: &str) -> Rig {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-tenancy-admin".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let root_user = UserId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO users (id, email, platform_role) VALUES ($1, 'root@example.test', 'platform_admin')",
        to_uuid(root_user.ulid())
    )
    .execute(&pool)
    .await
    .unwrap();
    let root = actor(root_user, Role::PlatformAdmin, RoleScope::Platform);
    let (license, _writer) = LicenseHandle::new();
    let make = || Tenancy::new(PgTenancyRepo::new(&pools), UlidGen, license.clone());
    let tenancy = make();
    let org_a = tenancy
        .create_org(
            &root,
            NewOrg {
                name: "org-a".into(),
            },
        )
        .await
        .unwrap();
    let org_b = tenancy
        .create_org(
            &root,
            NewOrg {
                name: "org-b".into(),
            },
        )
        .await
        .unwrap();
    let team_a = tenancy
        .create_team(
            &root,
            NewTeam {
                org: org_a,
                name: "team-a".into(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap();
    let team_b = tenancy
        .create_team(
            &root,
            NewTeam {
                org: org_b,
                name: "team-b".into(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap();
    let project_a = tenancy
        .create_project(
            &root,
            NewProject {
                team: team_a,
                name: "proj-a".into(),
            },
        )
        .await
        .unwrap();
    let gate = Gate::new(
        license.clone(),
        PgLicenseRepo::new(&pools, Arc::new(UlidGen)),
        UlidGen,
        Arc::new(GateCounters::default()),
    );
    let admin = TenancyAdmin::new(make(), PgTenancyAdminRepo::new(&pools), gate);
    Rig {
        _db: db,
        pool,
        admin,
        tenancy,
        root,
        org_a,
        org_b,
        team_a,
        team_b,
        project_a,
    }
}

async fn user(rig: &Rig, email: &str) -> UserId {
    rig.tenancy
        .create_user(
            &rig.root,
            NewUser {
                email: email.to_owned(),
                platform_role: None,
            },
        )
        .await
        .unwrap()
}

fn org_admin(user: UserId, org: OrgId) -> Actor {
    actor(user, Role::OrgAdmin, RoleScope::Org(org))
}

fn renamed(name: &str) -> TeamPatch {
    TeamPatch {
        name: Some(name.to_owned()),
        ..TeamPatch::default()
    }
}

async fn team_version(rig: &Rig, id: TeamId) -> u64 {
    let v = sqlx::query_scalar!(
        r#"SELECT version AS "v!" FROM teams WHERE id = $1"#,
        to_uuid(id.ulid())
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    u64::try_from(v).unwrap()
}

async fn org_revision(rig: &Rig, org: OrgId) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT revision AS "r!" FROM config_revision WHERE org_id = $1"#,
        to_uuid(org.ulid())
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn org_admin_updates_only_the_name_of_its_own_organization() {
    // Design §8.11.2: O updates its own organization. Only the name is a profile field
    // (`UpdateOrgProfile`); the model allowlist and the end-user switches and limits are platform
    // settings on `Write(Organizations)`, as is every field of another organization.
    let rig = rig("tenancy_admin_own_org").await;
    let boss = org_admin(user(&rig, "a@example.test").await, rig.org_a);
    let rename = |name: &str| OrgPatch {
        name: Some(name.into()),
        ..OrgPatch::default()
    };
    let version = rig
        .admin
        .update_org(&boss, rig.org_a, 1, rename("renamed"))
        .await
        .unwrap();
    assert_eq!(
        rig.admin.update_org(&boss, rig.org_b, 1, rename("x")).await,
        Err(TenancyError::Forbidden)
    );
    let switches = [
        OrgPatch {
            allowed_models: Some(vec!["gpt-x".into()]),
            ..OrgPatch::default()
        },
        OrgPatch {
            end_user_auto_create: Some(true),
            ..OrgPatch::default()
        },
        OrgPatch {
            end_user_cap: Some(5),
            ..OrgPatch::default()
        },
        OrgPatch {
            end_user_default_policy: Some(None),
            ..OrgPatch::default()
        },
        // A switch next to the name does not smuggle the name in either.
        OrgPatch {
            name: Some("both".into()),
            end_user_cap: Some(5),
            ..OrgPatch::default()
        },
    ];
    for patch in switches {
        assert_eq!(
            rig.admin.update_org(&boss, rig.org_a, version, patch).await,
            Err(TenancyError::Forbidden)
        );
    }
    let names = sqlx::query!(
        r#"SELECT id AS "id!", name AS "n!" FROM organizations WHERE id = ANY($1)"#,
        &[to_uuid(rig.org_a.ulid()), to_uuid(rig.org_b.ulid())]
    )
    .fetch_all(&rig.pool)
    .await
    .unwrap();
    let name_of = |org: OrgId| {
        names
            .iter()
            .find(|row| row.id == to_uuid(org.ulid()))
            .map(|row| row.n.clone())
    };
    assert_eq!(name_of(rig.org_a).as_deref(), Some("renamed"));
    assert_eq!(name_of(rig.org_b).as_deref(), Some("org-b"));
    // The platform administrator updates every field.
    let all = OrgPatch {
        name: Some("platform".into()),
        end_user_cap: Some(7),
        ..OrgPatch::default()
    };
    rig.admin
        .update_org(&rig.root, rig.org_a, version, all)
        .await
        .unwrap();
}

#[tokio::test]
async fn team_admin_cannot_update_team_fields_only_members() {
    // Design §8.11.2: `teams` writes are P and O; a team admin manages members only.
    let rig = rig("tenancy_admin_team_admin").await;
    let lead = actor(
        user(&rig, "lead@example.test").await,
        Role::TeamAdmin,
        RoleScope::Team(rig.team_a),
    );
    assert_eq!(
        rig.admin
            .update_team(&lead, rig.team_a, 1, renamed("nope"))
            .await,
        Err(TenancyError::Forbidden)
    );
}

#[tokio::test]
async fn update_with_stale_version_conflicts() {
    let rig = rig("tenancy_admin_stale").await;
    let v = team_version(&rig, rig.team_a).await;
    rig.admin
        .update_team(&rig.root, rig.team_a, v, renamed("one"))
        .await
        .unwrap();
    assert!(matches!(
        rig.admin
            .update_team(&rig.root, rig.team_a, v, renamed("two"))
            .await,
        Err(TenancyError::Conflict(_))
    ));
    let missing = TeamId::new(Ulid::new());
    assert_eq!(
        rig.admin
            .update_team(&rig.root, missing, 1, renamed("x"))
            .await,
        Err(TenancyError::NotFound)
    );
}

#[tokio::test]
async fn team_update_bumps_org_revision_so_principal_cache_refreshes() {
    let rig = rig("tenancy_admin_revision").await;
    let before = org_revision(&rig, rig.org_a).await;
    let other = org_revision(&rig, rig.org_b).await;
    let patch = TeamPatch {
        allowed_tags: Some(vec!["gold".into()]),
        ..TeamPatch::default()
    };
    let v = team_version(&rig, rig.team_a).await;
    rig.admin
        .update_team(&rig.root, rig.team_a, v, patch)
        .await
        .unwrap();
    assert_eq!(org_revision(&rig, rig.org_a).await, before + 1);
    assert_eq!(
        org_revision(&rig, rig.org_b).await,
        other,
        "other organizations are untouched"
    );
    let audited = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'team.update'"#
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    assert_eq!(audited, 1);
}

#[tokio::test]
async fn org_default_end_user_policy_write_bumps_org_version() {
    let rig = rig("tenancy_admin_policy").await;
    let clear = OrgPatch {
        end_user_default_policy: Some(None),
        ..OrgPatch::default()
    };
    let v = rig
        .admin
        .update_org(&rig.root, rig.org_a, 1, clear)
        .await
        .unwrap();
    assert_eq!(v, 2);
}

#[tokio::test]
async fn team_alias_to_unknown_or_foreign_group_is_validation_error() {
    let rig = rig("tenancy_admin_alias").await;
    let aliases = BTreeMap::from([("fast".to_owned(), "no-such-group".to_owned())]);
    let patch = TeamPatch {
        model_aliases: Some(aliases),
        ..TeamPatch::default()
    };
    let v = team_version(&rig, rig.team_a).await;
    match rig.admin.update_team(&rig.root, rig.team_a, v, patch).await {
        Err(TenancyError::Validation(why)) => {
            assert!(why.starts_with("model_aliases.fast"), "{why}")
        }
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn role_ceiling_on_member_writes() {
    let rig = rig("tenancy_admin_ceiling").await;
    let member = user(&rig, "m@example.test").await;
    let id = rig
        .tenancy
        .add_membership(
            &rig.root,
            NewMembership {
                user: member,
                org: rig.org_a,
                team: Some(rig.team_a),
                project: None,
                role: Role::Member,
            },
        )
        .await
        .unwrap();
    let lead = actor(
        user(&rig, "lead@example.test").await,
        Role::TeamAdmin,
        RoleScope::Team(rig.team_a),
    );
    // A team admin may make a member a viewer but not an org admin.
    rig.admin
        .update_member_role(&lead, id, 1, Role::Viewer)
        .await
        .unwrap();
    assert!(
        rig.admin
            .update_member_role(&lead, id, 2, Role::OrgAdmin)
            .await
            .is_err()
    );
    // An org admin cannot touch the memberships of a platform administrator.
    let platform_user = user(&rig, "pa@example.test").await;
    sqlx::query!(
        "UPDATE users SET platform_role = 'platform_admin' WHERE id = $1",
        to_uuid(platform_user.ulid())
    )
    .execute(&rig.pool)
    .await
    .unwrap();
    let theirs = rig
        .tenancy
        .add_membership(
            &rig.root,
            NewMembership {
                user: platform_user,
                org: rig.org_a,
                team: Some(rig.team_a),
                project: None,
                role: Role::Member,
            },
        )
        .await
        .unwrap();
    let boss = org_admin(user(&rig, "boss@example.test").await, rig.org_a);
    assert_eq!(
        rig.admin
            .update_member_role(&boss, theirs, 1, Role::Viewer)
            .await,
        Err(TenancyError::RoleAboveActor)
    );
}

#[tokio::test]
async fn targets_come_from_rows_not_request_ids() {
    let rig = rig("tenancy_admin_rows").await;
    let boss = org_admin(user(&rig, "a@example.test").await, rig.org_a);
    // Team B belongs to org B: org A's admin is refused and nothing is written.
    let before = team_version(&rig, rig.team_b).await;
    assert_eq!(
        rig.admin
            .update_team(&boss, rig.team_b, before, renamed("stolen"))
            .await,
        Err(TenancyError::Forbidden)
    );
    assert_eq!(team_version(&rig, rig.team_b).await, before);
    // A missing id looks the same as a foreign one to a non-platform caller.
    assert_eq!(
        rig.admin
            .update_team(&boss, TeamId::new(Ulid::new()), 1, renamed("x"))
            .await,
        Err(TenancyError::Forbidden)
    );
}

#[tokio::test]
async fn project_update_follows_projects_resource() {
    let rig = rig("tenancy_admin_project").await;
    let lead = actor(
        user(&rig, "lead@example.test").await,
        Role::TeamAdmin,
        RoleScope::Team(rig.team_a),
    );
    let patch = ProjectPatch {
        name: Some("renamed".into()),
        ..ProjectPatch::default()
    };
    rig.admin
        .update_project(&lead, rig.project_a, 1, patch.clone())
        .await
        .unwrap();
    let other_lead = actor(
        user(&rig, "other@example.test").await,
        Role::TeamAdmin,
        RoleScope::Team(rig.team_b),
    );
    assert_eq!(
        rig.admin
            .update_project(&other_lead, rig.project_a, 2, patch)
            .await,
        Err(TenancyError::Forbidden)
    );
}

#[tokio::test]
async fn list_is_keyset_ordered_and_filtered_in_sql() {
    let rig = rig("tenancy_admin_list").await;
    for n in 0..5 {
        rig.tenancy
            .create_team(
                &rig.root,
                NewTeam {
                    org: rig.org_a,
                    name: format!("extra-{n}"),
                    limit_policy: None,
                    allowed_models: None,
                },
            )
            .await
            .unwrap();
    }
    let boss = org_admin(user(&rig, "a@example.test").await, rig.org_a);
    let mut seen = Vec::new();
    let mut after = None;
    loop {
        let page = rig
            .admin
            .list_teams(&boss, false, None, None, after.clone(), 2)
            .await
            .unwrap();
        if page.is_empty() {
            break;
        }
        assert!(
            page.iter().all(|row| row.org == rig.org_a),
            "only the caller's organization"
        );
        after = page.last().map(|row| (row.name.clone(), row.id));
        seen.extend(page.into_iter().map(|row| row.name));
    }
    let mut sorted = seen.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(seen, sorted, "ordered and without repeats");
    assert!(seen.contains(&"team-a".to_owned()) && !seen.contains(&"team-b".to_owned()));
    assert!(
        seen.len() >= 6,
        "every visible team, system team included: {seen:?}"
    );
}

#[tokio::test]
async fn list_teams_state_deleted_shows_only_soft_deleted_in_scope() {
    let rig = rig("tenancy_admin_deleted").await;
    let doomed = rig
        .tenancy
        .create_team(
            &rig.root,
            NewTeam {
                org: rig.org_a,
                name: "doomed".into(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap();
    rig.tenancy
        .delete_team(
            &rig.root,
            doomed,
            litellm_ports::tenancy::CascadeMode::Revoke,
        )
        .await
        .unwrap();
    let boss = org_admin(user(&rig, "a@example.test").await, rig.org_a);
    let deleted = rig
        .admin
        .list_teams(&boss, true, None, None, None, 50)
        .await
        .unwrap();
    assert_eq!(
        deleted.iter().map(|r| r.name.as_str()).collect::<Vec<_>>(),
        ["doomed"]
    );
    let live = rig
        .admin
        .list_teams(&boss, false, None, None, None, 50)
        .await
        .unwrap();
    assert!(live.iter().all(|r| r.name != "doomed"));
    let none = rig
        .admin
        .list_teams(
            &actor(
                user(&rig, "n@example.test").await,
                Role::Member,
                RoleScope::Team(rig.team_a),
            ),
            false,
            None,
            None,
            None,
            50,
        )
        .await
        .unwrap();
    assert!(none.is_empty(), "a member lists no teams");
}

#[tokio::test]
async fn list_teams_org_filter_narrows_within_the_visible_scope() {
    let rig = rig("tenancy_teams_org_filter").await;
    let all = rig
        .admin
        .list_teams(&rig.root, false, None, None, None, 50)
        .await
        .unwrap();
    let of_a = rig
        .admin
        .list_teams(&rig.root, false, None, Some(rig.org_a), None, 50)
        .await
        .unwrap();
    assert!(
        !of_a.is_empty() && of_a.len() < all.len(),
        "the filter narrows the platform view"
    );
    assert!(of_a.iter().all(|t| t.org == rig.org_a));
    let boss = org_admin(user(&rig, "a@example.test").await, rig.org_a);
    let foreign = rig
        .admin
        .list_teams(&boss, false, None, Some(rig.org_b), None, 50)
        .await
        .unwrap();
    assert!(
        foreign.is_empty(),
        "an organization filter never widens the caller's scope"
    );
}

#[tokio::test]
async fn get_by_id_hides_foreign_and_missing_rows_alike() {
    let rig = rig("tenancy_admin_get").await;
    let boss = org_admin(user(&rig, "a@example.test").await, rig.org_a);
    assert_eq!(
        rig.admin.get_org(&boss, rig.org_a).await.unwrap().name,
        "org-a"
    );
    assert_eq!(
        rig.admin
            .get_team(&boss, rig.team_a)
            .await
            .unwrap()
            .row
            .name,
        "team-a"
    );
    assert_eq!(
        rig.admin
            .get_project(&boss, rig.project_a)
            .await
            .unwrap()
            .name,
        "proj-a"
    );
    assert_eq!(
        rig.admin.get_org(&boss, rig.org_b).await,
        Err(TenancyError::NotFound)
    );
    assert_eq!(
        rig.admin.get_team(&boss, rig.team_b).await,
        Err(TenancyError::NotFound)
    );
    assert_eq!(
        rig.admin.get_team(&boss, TeamId::new(Ulid::new())).await,
        Err(TenancyError::NotFound)
    );
    let member = actor(
        user(&rig, "m@example.test").await,
        Role::Member,
        RoleScope::Team(rig.team_a),
    );
    assert_eq!(
        rig.admin.get_project(&member, rig.project_a).await,
        Err(TenancyError::NotFound)
    );
}

#[tokio::test]
async fn project_and_member_lists_are_scoped_in_sql() {
    let rig = rig("tenancy_admin_lists").await;
    rig.tenancy
        .create_project(
            &rig.root,
            NewProject {
                team: rig.team_b,
                name: "proj-b".into(),
            },
        )
        .await
        .unwrap();
    let boss = org_admin(user(&rig, "a@example.test").await, rig.org_a);
    let projects = rig.admin.list_projects(&boss, None, 50).await.unwrap();
    assert_eq!(
        projects.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(),
        ["proj-a"]
    );
    let everyone = rig.admin.list_projects(&rig.root, None, 50).await.unwrap();
    assert_eq!(everyone.len(), 2);
    let a = user(&rig, "ma@example.test").await;
    let b = user(&rig, "mb@example.test").await;
    for (who, org, team) in [(a, rig.org_a, rig.team_a), (b, rig.org_b, rig.team_b)] {
        rig.tenancy
            .add_membership(
                &rig.root,
                NewMembership {
                    user: who,
                    org,
                    team: Some(team),
                    project: None,
                    role: Role::Member,
                },
            )
            .await
            .unwrap();
    }
    let members = rig
        .admin
        .list_members(&boss, None, None, None, 50)
        .await
        .unwrap();
    assert_eq!(members.iter().map(|m| m.user).collect::<Vec<_>>(), [a]);
    let plain = actor(
        user(&rig, "plain@example.test").await,
        Role::Member,
        RoleScope::Team(rig.team_a),
    );
    assert!(
        rig.admin
            .list_members(&plain, None, None, None, 50)
            .await
            .unwrap()
            .is_empty()
    );
    let one_team = rig
        .admin
        .list_members(&rig.root, None, Some(rig.team_b), None, 50)
        .await
        .unwrap();
    assert_eq!(one_team.iter().map(|m| m.user).collect::<Vec<_>>(), [b]);
}

#[tokio::test]
async fn team_policy_fields_validate_and_round_trip() {
    use litellm_domain::responses::{StoreMode, StorePolicy};
    let rig = rig("tenancy_admin_team_fields").await;
    let v = team_version(&rig, rig.team_a).await;
    let bad_share = TeamPatch {
        ptu_share: Some(Some(rust_decimal::Decimal::new(15, 1))),
        ..TeamPatch::default()
    };
    assert!(matches!(
        rig.admin
            .update_team(&rig.root, rig.team_a, v, bad_share)
            .await,
        Err(TenancyError::Validation(_))
    ));
    let policy = StorePolicy::new(StoreMode::Honor, Some(14)).unwrap();
    let patch = TeamPatch {
        ptu_share: Some(Some(rust_decimal::Decimal::new(25, 2))),
        store_policy: Some(Some(policy)),
        joinable: Some(true),
        allowed_plugins: Some(vec!["plug".into()]),
        ..TeamPatch::default()
    };
    rig.admin
        .update_team(&rig.root, rig.team_a, v, patch)
        .await
        .unwrap();
    let detail = rig.admin.get_team(&rig.root, rig.team_a).await.unwrap();
    assert_eq!(detail.ptu_share.as_deref(), Some("0.25"));
    assert_eq!(
        detail.store_policy,
        Some(serde_json::to_value(policy).unwrap())
    );
    assert!(detail.joinable);
    assert_eq!(detail.allowed_plugins, ["plug"]);
    let v = team_version(&rig, rig.team_a).await;
    let clear = TeamPatch {
        ptu_share: Some(None),
        store_policy: Some(None),
        ..TeamPatch::default()
    };
    rig.admin
        .update_team(&rig.root, rig.team_a, v, clear)
        .await
        .unwrap();
    let cleared = rig.admin.get_team(&rig.root, rig.team_a).await.unwrap();
    assert_eq!((cleared.ptu_share, cleared.store_policy), (None, None));
}

#[tokio::test]
async fn object_permission_lists_are_validated_and_policies_and_prompts_are_licensed() {
    let rig = rig("tenancy_admin_object_lists").await;
    let v = team_version(&rig, rig.team_a).await;
    let too_many = TeamPatch {
        allowed_search_tools: Some(vec!["not valid name!".into()]),
        ..TeamPatch::default()
    };
    assert!(matches!(
        rig.admin
            .update_team(&rig.root, rig.team_a, v, too_many)
            .await,
        Err(TenancyError::Validation(_))
    ));
    // Without the license a first policy or prompt binding is refused; harnesses and plugins are not gated.
    let policies = TeamPatch {
        policies: Some(vec!["p1".into()]),
        ..TeamPatch::default()
    };
    assert!(matches!(
        rig.admin
            .update_team(&rig.root, rig.team_a, v, policies)
            .await,
        Err(TenancyError::LicenseRequired { .. })
    ));
    let prompts = TeamPatch {
        allowed_prompts: Some(vec!["greeting".into()]),
        ..TeamPatch::default()
    };
    assert!(matches!(
        rig.admin
            .update_team(&rig.root, rig.team_a, v, prompts)
            .await,
        Err(TenancyError::LicenseRequired { .. })
    ));
    let harnesses = TeamPatch {
        allowed_harnesses: Some(vec!["claude-code".into()]),
        ..TeamPatch::default()
    };
    rig.admin
        .update_team(&rig.root, rig.team_a, v, harnesses)
        .await
        .unwrap();
    let project = ProjectPatch {
        policies: Some(vec!["p1".into()]),
        ..ProjectPatch::default()
    };
    assert!(matches!(
        rig.admin
            .update_project(&rig.root, rig.project_a, 1, project)
            .await,
        Err(TenancyError::LicenseRequired { .. })
    ));
    // The refused write changed nothing and bumped no revision beyond the allowed one.
    let detail = rig.admin.get_team(&rig.root, rig.team_a).await.unwrap();
    assert!(detail.policies.is_empty() && detail.allowed_prompts.is_empty());
}

#[tokio::test]
async fn a_project_admin_lists_its_project_and_not_the_teams_other_projects() {
    let rig = rig("tenancy_admin_project_admin").await;
    let sibling = rig
        .tenancy
        .create_project(
            &rig.root,
            NewProject {
                team: rig.team_a,
                name: "proj-sibling".into(),
            },
        )
        .await
        .unwrap();
    let lead = actor(
        user(&rig, "pa@example.test").await,
        Role::ProjectAdmin,
        RoleScope::Project(rig.project_a),
    );
    let listed = rig.admin.list_projects(&lead, None, 50).await.unwrap();
    assert_eq!(
        listed.iter().map(|p| p.id).collect::<Vec<_>>(),
        [rig.project_a]
    );
    assert!(listed.iter().all(|p| p.id != sibling));
    assert_eq!(
        rig.admin.get_project(&lead, sibling).await,
        Err(TenancyError::NotFound)
    );
    assert!(
        rig.admin
            .list_teams(&lead, false, None, None, None, 50)
            .await
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        rig.admin
            .update_project(
                &lead,
                rig.project_a,
                1,
                ProjectPatch {
                    name: Some("x".into()),
                    ..ProjectPatch::default()
                }
            )
            .await,
        Err(TenancyError::Forbidden),
        "a project admin reads its project but does not edit it"
    );
}

#[tokio::test]
async fn team_list_filters_by_name_substring_inside_the_visible_scope() {
    let rig = rig("tenancy_admin_team_q").await;
    for name in ["Alpha Ops", "beta-ops", "gamma"] {
        rig.tenancy
            .create_team(
                &rig.root,
                NewTeam {
                    org: rig.org_a,
                    name: name.into(),
                    limit_policy: None,
                    allowed_models: None,
                },
            )
            .await
            .unwrap();
    }
    let names = |rows: Vec<litellm_ports::tenancy::TeamRow>| {
        rows.into_iter().map(|r| r.name).collect::<Vec<_>>()
    };
    let ops = rig
        .admin
        .list_teams(&rig.root, false, Some("OPS".into()), None, None, 50)
        .await
        .unwrap();
    assert_eq!(
        names(ops),
        ["Alpha Ops", "beta-ops"],
        "case-insensitive substring"
    );
    let none = rig
        .admin
        .list_teams(&rig.root, false, Some("zzz".into()), None, None, 50)
        .await
        .unwrap();
    assert!(none.is_empty());
}

#[tokio::test]
async fn guardrail_governance_flags_are_stored_read_and_org_level_only() {
    let rig = rig("tenancy_admin_guardrail_flags").await;
    let (g1, g2) = (
        litellm_domain::ids::GuardrailId::new(Ulid::new()),
        litellm_domain::ids::GuardrailId::new(Ulid::new()),
    );
    let flags = || TeamPatch {
        allow_request_modification: Some(true),
        disable_global_guardrails: Some(true),
        opted_out_global_guardrails: Some(vec![g1, g2]),
        ..TeamPatch::default()
    };
    let closed = rig.admin.get_team(&rig.root, rig.team_a).await.unwrap();
    assert!(
        !closed.allow_request_modification
            && !closed.disable_global_guardrails
            && closed.opted_out_global_guardrails.is_empty(),
        "a new team modifies nothing and opts out of nothing"
    );

    let lead = actor(
        UserId::new(Ulid::new()),
        Role::TeamAdmin,
        RoleScope::Team(rig.team_a),
    );
    let v = team_version(&rig, rig.team_a).await;
    assert!(
        rig.admin
            .update_team(&lead, rig.team_a, v, flags())
            .await
            .is_err(),
        "a team admin does not write teams"
    );
    let foreign = org_admin(UserId::new(Ulid::new()), rig.org_b);
    assert!(
        rig.admin
            .update_team(&foreign, rig.team_a, v, flags())
            .await
            .is_err(),
        "another organization's admin does not reach the team"
    );
    let unchanged = rig.admin.get_team(&rig.root, rig.team_a).await.unwrap();
    assert!(
        !unchanged.allow_request_modification && unchanged.opted_out_global_guardrails.is_empty()
    );

    let own = org_admin(UserId::new(Ulid::new()), rig.org_a);
    let before = org_revision(&rig, rig.org_a).await;
    rig.admin
        .update_team(&own, rig.team_a, v, flags())
        .await
        .unwrap();
    let open = rig.admin.get_team(&rig.root, rig.team_a).await.unwrap();
    assert!(open.allow_request_modification && open.disable_global_guardrails);
    assert_eq!(
        open.opted_out_global_guardrails
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>(),
        [g1, g2].into_iter().collect()
    );
    assert_eq!(
        org_revision(&rig, rig.org_a).await,
        before + 1,
        "the change reaches the configuration snapshot"
    );

    let too_many = TeamPatch {
        opted_out_global_guardrails: Some(
            (0..300)
                .map(|_| litellm_domain::ids::GuardrailId::new(Ulid::new()))
                .collect(),
        ),
        ..TeamPatch::default()
    };
    let v = team_version(&rig, rig.team_a).await;
    assert!(matches!(
        rig.admin.update_team(&own, rig.team_a, v, too_many).await,
        Err(TenancyError::Validation(_))
    ));
}

#[tokio::test]
async fn blocked_end_users_are_a_platform_setting_that_reaches_the_snapshot() {
    let rig = rig("tenancy_admin_blocked_end_users").await;
    let blocked = || OrgPatch {
        blocked_end_users: Some(vec!["mallory".into(), "eve".into()]),
        ..OrgPatch::default()
    };
    let before = org_revision(&rig, rig.org_a).await;
    let lead = org_admin(UserId::new(Ulid::new()), rig.org_a);
    assert_eq!(
        rig.admin.update_org(&lead, rig.org_a, 1, blocked()).await,
        Err(TenancyError::Forbidden),
        "an organization administrator edits the profile, not the end-user switches"
    );
    assert!(
        rig.admin
            .get_org(&rig.root, rig.org_a)
            .await
            .unwrap()
            .blocked_end_users
            .is_empty()
    );
    let v = rig
        .admin
        .update_org(&rig.root, rig.org_a, 1, blocked())
        .await
        .unwrap();
    let row = rig.admin.get_org(&rig.root, rig.org_a).await.unwrap();
    assert_eq!(row.blocked_end_users, ["mallory", "eve"]);
    assert_eq!(org_revision(&rig, rig.org_a).await, before + 1);
    for bad in [
        vec![String::new()],
        vec!["x".repeat(257)],
        (0..5_001).map(|n| format!("user-{n}")).collect(),
    ] {
        let patch = OrgPatch {
            blocked_end_users: Some(bad),
            ..OrgPatch::default()
        };
        assert!(matches!(
            rig.admin.update_org(&rig.root, rig.org_a, v, patch).await,
            Err(TenancyError::Validation(_))
        ));
    }
    let cleared = OrgPatch {
        blocked_end_users: Some(Vec::new()),
        ..OrgPatch::default()
    };
    rig.admin
        .update_org(&rig.root, rig.org_a, v, cleared)
        .await
        .unwrap();
    assert!(
        rig.admin
            .get_org(&rig.root, rig.org_a)
            .await
            .unwrap()
            .blocked_end_users
            .is_empty()
    );
}

async fn insert_agent(
    pool: &PgPool,
    owner: Option<OrgId>,
    name: &str,
) -> litellm_domain::ids::AgentId {
    let id = litellm_domain::ids::AgentId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO agents (id, owner_org, name, card, card_version, backend_kind)
         VALUES ($1, $2, $3, '{}'::jsonb, '0.3', 'a2a')",
        to_uuid(id.ulid()),
        owner.map(|org| to_uuid(org.ulid())),
        name
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

#[tokio::test]
async fn team_allowed_agents_round_trip_and_refuse_agents_of_another_organization() {
    let rig = rig("tenancy_admin_allowed_agents").await;
    let own = insert_agent(&rig.pool, Some(rig.org_a), "own").await;
    let global = insert_agent(&rig.pool, None, "global").await;
    let foreign = insert_agent(&rig.pool, Some(rig.org_b), "foreign").await;
    let unknown = litellm_domain::ids::AgentId::new(Ulid::new());
    let with = |list: Option<Option<Vec<litellm_domain::ids::AgentId>>>| TeamPatch {
        allowed_agents: list,
        ..TeamPatch::default()
    };

    let detail = rig.admin.get_team(&rig.root, rig.team_a).await.unwrap();
    assert_eq!(detail.allowed_agents, None, "a new team is unrestricted");

    let v = team_version(&rig, rig.team_a).await;
    for bad in [vec![own, foreign], vec![unknown], vec![foreign]] {
        assert!(
            matches!(
                rig.admin
                    .update_team(&rig.root, rig.team_a, v, with(Some(Some(bad))))
                    .await,
                Err(TenancyError::Validation(_))
            ),
            "an agent that is another organization's or unknown is refused"
        );
    }
    assert_eq!(
        team_version(&rig, rig.team_a).await,
        v,
        "a refused write changes nothing"
    );

    rig.admin
        .update_team(
            &rig.root,
            rig.team_a,
            v,
            with(Some(Some(vec![own, global]))),
        )
        .await
        .unwrap();
    let mut got = rig
        .admin
        .get_team(&rig.root, rig.team_a)
        .await
        .unwrap()
        .allowed_agents
        .unwrap();
    got.sort();
    let mut want = vec![own, global];
    want.sort();
    assert_eq!(got, want);

    let v = team_version(&rig, rig.team_a).await;
    rig.admin
        .update_team(&rig.root, rig.team_a, v, with(Some(Some(Vec::new()))))
        .await
        .unwrap();
    assert_eq!(
        rig.admin
            .get_team(&rig.root, rig.team_a)
            .await
            .unwrap()
            .allowed_agents,
        Some(Vec::new()),
        "an empty list reaches no agent"
    );

    let v = team_version(&rig, rig.team_a).await;
    rig.admin
        .update_team(&rig.root, rig.team_a, v, with(Some(None)))
        .await
        .unwrap();
    assert_eq!(
        rig.admin
            .get_team(&rig.root, rig.team_a)
            .await
            .unwrap()
            .allowed_agents,
        None
    );
    let audited = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'team.update'"#
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    assert_eq!(audited, 3, "every accepted write is audited");
}
