//! Tenancy use cases (plan Task 14; roadmap P10 carry (1)(2); D5, D17, D30).

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use litellm_app::UlidGen;
use litellm_app::admin::tenancy::Tenancy;
use litellm_app::license::LicenseHandle;
use litellm_domain::admission::models::{ModelCandidate, resolve_model_group};
use litellm_domain::authz::{Caller, KeyScope, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{ApiKeyId, ModelGroupId, OrgId, ProjectId, TeamId, UserId};
use litellm_domain::limits::{Budget, BudgetPeriod, LimitPolicy};
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_infra_postgres::ids::{from_uuid, to_uuid};
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_ports::config::{Grantee, SnapshotSource};
use litellm_ports::tenancy::{
    Actor, LimitTarget, NewGrant, NewMembership, NewOrg, NewProject, NewServiceAccount, NewTag,
    NewTeam, NewUser, TenancyError,
};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use sqlx::PgPool;
use ulid::Ulid;

use crate::support::bounded;

pub(super) struct Harness {
    pub(super) db: TestDb,
    pub(super) pool: PgPool,
    pub(super) pools: PgPools,
    pub(super) tenancy: Tenancy<PgTenancyRepo, UlidGen>,
    /// A platform admin (inserted directly: bootstrap is Task 19).
    pub(super) root: Actor,
}

pub(super) fn session(user: UserId, grants: Vec<RoleGrant>) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants,
        },
        audit_id: user.to_string(),
    }
}

pub(super) fn at(role: Role, scope: RoleScope) -> Vec<RoleGrant> {
    vec![RoleGrant { role, scope }]
}

/// The `application_name` of the harness pools (the backends a case may terminate).
pub(super) const TENANCY_APP: &str = "litellm-test-tenancy";

pub(super) async fn harness(case: &str) -> Harness {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let cfg = PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: TENANCY_APP.to_owned(),
        close_timeout: Duration::from_secs(30),
    };
    let pools = PgPools::connect(&cfg).await.unwrap();
    let root_user = UserId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO users (id, email, platform_role) VALUES ($1, 'root@example.test', 'platform_admin')",
        to_uuid(root_user.ulid())
    )
    .execute(&pool)
    .await
    .unwrap();
    let tenancy = Tenancy::new(PgTenancyRepo::new(&pools), UlidGen, LicenseHandle::new().0);
    Harness {
        db,
        pool,
        pools,
        tenancy,
        root: session(root_user, at(Role::PlatformAdmin, RoleScope::Platform)),
    }
}

impl Harness {
    pub(super) async fn org(&self, name: &str) -> OrgId {
        let o = NewOrg {
            name: name.to_owned(),
        };
        self.tenancy.create_org(&self.root, o).await.unwrap()
    }

    pub(super) async fn team(&self, org: OrgId, name: &str) -> TeamId {
        let t = NewTeam {
            org,
            name: name.to_owned(),
            limit_policy: None,
            allowed_models: None,
        };
        self.tenancy.create_team(&self.root, t).await.unwrap()
    }

    pub(super) async fn user(&self, email: &str, platform_role: Option<Role>) -> UserId {
        let u = NewUser {
            email: email.to_owned(),
            platform_role,
        };
        self.tenancy.create_user(&self.root, u).await.unwrap()
    }

    /// Makes `user` a `role` member at the team (or the organization when `team` is `None`)
    /// and returns the matching actor.
    pub(super) async fn member(
        &self,
        user: UserId,
        org: OrgId,
        team: Option<TeamId>,
        role: Role,
    ) -> Actor {
        let m = NewMembership {
            user,
            org,
            team,
            project: None,
            role,
        };
        self.tenancy.add_membership(&self.root, m).await.unwrap();
        let scope = team.map_or(RoleScope::Org(org), RoleScope::Team);
        session(user, at(role, scope))
    }

    pub(super) async fn revision(&self, org: OrgId) -> i64 {
        sqlx::query_scalar!(
            "SELECT revision FROM config_revision WHERE org_id = $1",
            to_uuid(org.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    pub(super) async fn audit_rows(&self) -> i64 {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM audit_log"#)
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }

    async fn resolve(&self, org: OrgId, requested: &str) -> Option<ModelGroupId> {
        let listen = format!("litellm-test-tenancy-listen-{}", Ulid::new());
        let source = PgSnapshotSource::new(&self.pools, SecretValue::new(self.db.url()), listen);
        let data = source.load_full().await.unwrap();
        let cfg = &data.orgs[&org];
        let candidates: Vec<ModelCandidate> = data
            .global
            .model_groups
            .iter()
            .chain(&cfg.model_groups)
            .map(|g| ModelCandidate {
                id: g.id,
                owner_org: g.owner_org,
                name: g.name.clone(),
                aliases: g.aliases.clone(),
                granted: cfg
                    .grants
                    .iter()
                    .any(|r| r.model_group_id == g.id && r.grantee == Grantee::Org(org)),
                available: g.settings.is_some(),
            })
            .collect();
        resolve_model_group(requested, &BTreeMap::new(), org, &candidates, &[]).group()
    }

    pub(super) async fn insert_group(&self, owner: Option<OrgId>, name: &str) -> ModelGroupId {
        let id = ModelGroupId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO model_groups (id, owner_org, name) VALUES ($1, $2, $3)",
            to_uuid(id.ulid()),
            owner.map(|o| to_uuid(o.ulid())),
            name
        )
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    /// A current-month team account (hard 1.00, policy version 1), optionally for one model
    /// group; inserted directly as an earlier admission would have left it.
    async fn insert_account(&self, team: TeamId, model_group: Option<sqlx::types::Uuid>) {
        sqlx::query!(
            "INSERT INTO budget_accounts (id, scope_kind, scope_id, resource_kind, resource_id,
                                          period_type, period_start, hard_limit, policy_version)
             VALUES ($1, 'team', $2, CASE WHEN $3::uuid IS NOT NULL THEN 'model_group' END, $3,
                     'month', date_trunc('month', transaction_timestamp() AT TIME ZONE 'UTC')::date,
                     1.00, 1)",
            to_uuid(Ulid::new()),
            team.to_string(),
            model_group
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    /// `(hard_limit, policy_version)` of the team's account.
    async fn account(
        &self,
        team: TeamId,
        model_group: Option<sqlx::types::Uuid>,
    ) -> (Option<Decimal>, i64) {
        let row = sqlx::query!(
            "SELECT hard_limit, policy_version FROM budget_accounts
              WHERE scope_kind = 'team' AND scope_id = $1
                AND resource_id IS NOT DISTINCT FROM $2::uuid",
            team.to_string(),
            model_group
        )
        .fetch_one(&self.pool)
        .await
        .unwrap();
        (row.hard_limit, row.policy_version)
    }
}

fn dec(s: &str) -> Decimal {
    Decimal::from_str_exact(s).unwrap()
}

/// An API-key caller with the given scopes and owner, holding platform-admin grants.
fn key_actor(owner: Option<UserId>, scopes: &[KeyScope]) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Key {
                key: ApiKeyId::new(Ulid::new()),
                owner_user: owner,
                scopes: scopes.iter().copied().collect::<BTreeSet<_>>(),
            },
            grants: at(Role::PlatformAdmin, RoleScope::Platform),
        },
        audit_id: "key".to_owned(),
    }
}

fn hard(limit: &str, soft: Option<&str>) -> LimitPolicy {
    let money = |s: &str| Money::new(Decimal::from_str_exact(s).unwrap());
    LimitPolicy {
        budget: Some(Budget {
            hard_limit: Some(money(limit)),
            soft_limit: soft.map(money),
            period: BudgetPeriod::Month,
        }),
        ..LimitPolicy::default()
    }
}

#[tokio::test]
async fn create_org_bumps_revision_and_creates_system_team() {
    bounded(async {
        let h = harness("tenancy_create_org").await;
        let org = h.org("acme").await;
        assert_eq!(h.revision(org).await, 1);

        let teams = sqlx::query!(
            "SELECT id, name, is_system FROM teams WHERE org_id = $1",
            to_uuid(org.ulid())
        )
        .fetch_all(&h.pool)
        .await
        .unwrap();
        assert_eq!(teams.len(), 1);
        assert_eq!((teams[0].name.as_str(), teams[0].is_system), ("org-system", true));

        let audit = sqlx::query!(
            "SELECT id, actor_kind, actor_id, action, target_id FROM audit_log WHERE org_id = $1",
            to_uuid(org.ulid())
        )
        .fetch_all(&h.pool)
        .await
        .unwrap();
        assert_eq!(audit.len(), 1);
        assert_eq!(audit[0].action, "organization.create");
        assert_eq!(audit[0].actor_kind, "user");
        assert_eq!(audit[0].actor_id, h.root.audit_id);
        assert_eq!(audit[0].target_id, org.to_string());
        let events = sqlx::query!(
            "SELECT event_id, metadata FROM event_outbox WHERE kind = 'admin_audit' AND org_id = $1",
            to_uuid(org.ulid())
        )
        .fetch_all(&h.pool)
        .await
        .unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event_id, audit[0].id);
        assert_eq!(events[0].metadata["action"], "organization.create");

        // The system team takes no members (D30).
        let user = h.user("someone@example.test", None).await;
        let system_team = TeamId::new(from_uuid(teams[0].id));
        let m = NewMembership {
            user,
            org,
            team: Some(system_team),
            project: None,
            role: Role::Member,
        };
        assert!(matches!(
            h.tenancy.add_membership(&h.root, m).await,
            Err(TenancyError::Validation(_))
        ));
        assert_eq!(h.revision(org).await, 1);
    })
    .await;
}

#[tokio::test]
async fn target_comes_from_db_rows_not_input() {
    bounded(async {
        let h = harness("tenancy_db_target").await;
        let org_a = h.org("a").await;
        let org_b = h.org("b").await;
        let team_a = h.team(org_a, "a-team").await;
        let team_b = h.team(org_b, "b-team").await;
        let admin = h.user("admin-a@example.test", None).await;
        let admin_a = h.member(admin, org_a, None, Role::OrgAdmin).await;
        let revision_b = h.revision(org_b).await;

        let foreign = NewProject {
            team: team_b,
            name: "sneaky".to_owned(),
        };
        assert_eq!(
            h.tenancy.create_project(&admin_a, foreign).await,
            Err(TenancyError::Forbidden)
        );
        let projects_b = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM projects WHERE org_id = $1"#,
            to_uuid(org_b.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(projects_b, 0);
        assert_eq!(h.revision(org_b).await, revision_b);

        // Claiming org A for a team of org B does not help: the team row says org B.
        let forged = NewMembership {
            user: admin,
            org: org_a,
            team: Some(team_b),
            project: None,
            role: Role::Member,
        };
        assert!(matches!(
            h.tenancy.add_membership(&admin_a, forged).await,
            Err(TenancyError::Forbidden)
        ));

        let own = NewProject {
            team: team_a,
            name: "fine".to_owned(),
        };
        h.tenancy.create_project(&admin_a, own).await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn team_admin_cannot_grant_org_admin() {
    bounded(async {
        let h = harness("tenancy_team_admin_ceiling").await;
        let org = h.org("acme").await;
        let team = h.team(org, "core").await;
        let lead = h.user("lead@example.test", None).await;
        let team_admin = h.member(lead, org, Some(team), Role::TeamAdmin).await;
        let dev = h.user("dev@example.test", None).await;
        let as_role = |role| NewMembership {
            user: dev,
            org,
            team: Some(team),
            project: None,
            role,
        };
        assert_eq!(
            h.tenancy
                .add_membership(&team_admin, as_role(Role::OrgAdmin))
                .await,
            Err(TenancyError::RoleAboveActor)
        );
        let at_org = NewMembership {
            team: None,
            ..as_role(Role::OrgAdmin)
        };
        assert_eq!(
            h.tenancy.add_membership(&team_admin, at_org).await,
            Err(TenancyError::Forbidden)
        );
        let before = h.revision(org).await;
        h.tenancy
            .add_membership(&team_admin, as_role(Role::Member))
            .await
            .unwrap();
        assert_eq!(h.revision(org).await, before + 1);

        // Nor may it touch the access of the organization's admin.
        let chief = h.user("chief@example.test", None).await;
        h.member(chief, org, None, Role::OrgAdmin).await;
        let chief_in_team = NewMembership {
            user: chief,
            ..as_role(Role::Member)
        };
        assert_eq!(
            h.tenancy.add_membership(&team_admin, chief_in_team).await,
            Err(TenancyError::RoleAboveActor)
        );
    })
    .await;
}

#[tokio::test]
async fn org_admin_cannot_touch_platform_admin() {
    bounded(async {
        let h = harness("tenancy_touch_platform_admin").await;
        let org = h.org("acme").await;
        let team = h.team(org, "core").await;
        let boss = h.user("boss@example.test", None).await;
        let org_admin = h.member(boss, org, None, Role::OrgAdmin).await;
        let platform = h.user("ops@example.test", Some(Role::PlatformAdmin)).await;
        let into_team = |user| NewMembership {
            user,
            org,
            team: Some(team),
            project: None,
            role: Role::Member,
        };
        assert_eq!(
            h.tenancy
                .add_membership(&org_admin, into_team(platform))
                .await,
            Err(TenancyError::RoleAboveActor)
        );
        let held = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM memberships WHERE user_id = $1"#,
            to_uuid(platform.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(held, 0);

        // Nor may it create users with a platform role.
        let elevated = NewUser {
            email: "new-ops@example.test".to_owned(),
            platform_role: Some(Role::PlatformAdmin),
        };
        assert_eq!(
            h.tenancy.create_user(&org_admin, elevated).await,
            Err(TenancyError::Forbidden)
        );

        let plain = h.user("plain@example.test", None).await;
        h.tenancy
            .add_membership(&org_admin, into_team(plain))
            .await
            .unwrap();
    })
    .await;
}

#[tokio::test]
async fn service_account_role_not_above_creator() {
    bounded(async {
        let h = harness("tenancy_sa_ceiling").await;
        let org = h.org("acme").await;
        let team = h.team(org, "core").await;
        let dev = h.user("dev@example.test", None).await;
        let member = h.member(dev, org, Some(team), Role::Member).await;
        let sa = |role| NewServiceAccount {
            team,
            name: "ci-bot".to_owned(),
            role,
        };
        assert_eq!(
            h.tenancy
                .create_service_account(&member, sa(Role::TeamAdmin))
                .await,
            Err(TenancyError::RoleAboveActor)
        );
        let id = h
            .tenancy
            .create_service_account(&member, sa(Role::Member))
            .await
            .unwrap();
        let row = sqlx::query!(
            "SELECT role, created_by_user_id, org_id FROM service_accounts WHERE id = $1",
            to_uuid(id.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(row.role, "member");
        assert_eq!(row.created_by_user_id, to_uuid(dev.ulid()));
        assert_eq!(row.org_id, to_uuid(org.ulid()));
    })
    .await;
}

#[tokio::test]
async fn set_limit_policy_is_versioned_and_refreshes_accounts() {
    bounded(async {
        let h = harness("tenancy_limit_policy").await;
        let org = h.org("acme").await;
        let team = h.team(org, "core").await;
        let group = ModelGroupId::new(Ulid::new());
        let model = ResourceRef::ModelGroup(group);
        let resource = Some(to_uuid(group.ulid()));
        // Current-period accounts written by earlier admissions (owner and per-model budget).
        h.insert_account(team, None).await;
        h.insert_account(team, resource).await;
        let before = h.revision(org).await;

        let mut policy = hard("0.50", None);
        policy
            .resource_budgets
            .insert(model, hard("0.75", None).budget.unwrap());
        assert_eq!(
            h.tenancy
                .set_limit_policy(&h.root, LimitTarget::Team(team), Some(policy.clone()), 1)
                .await,
            Ok(2)
        );
        let row = sqlx::query!(
            "SELECT limit_policy, version FROM teams WHERE id = $1",
            to_uuid(team.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(row.version, 2);
        let stored: LimitPolicy = serde_json::from_value(row.limit_policy.unwrap()).unwrap();
        assert_eq!(stored, policy);
        assert_eq!(h.revision(org).await, before + 1);
        assert_eq!(h.account(team, None).await, (Some(dec("0.50")), 2));
        assert_eq!(h.account(team, resource).await, (Some(dec("0.75")), 2));

        assert!(matches!(
            h.tenancy
                .set_limit_policy(&h.root, LimitTarget::Team(team), None, 1)
                .await,
            Err(TenancyError::Conflict(_))
        ));
        assert_eq!(
            h.tenancy
                .set_limit_policy(
                    &h.root,
                    LimitTarget::Team(TeamId::new(Ulid::new())),
                    None,
                    1
                )
                .await,
            Err(TenancyError::NotFound)
        );
        assert_eq!(h.revision(org).await, before + 1);
        assert_eq!(h.account(team, None).await, (Some(dec("0.50")), 2));

        // An organization's own policy is platform-managed; the org admin manages the team's.
        // Dropping the per-model budget clears that account's copy.
        let boss = h.user("boss@example.test", None).await;
        let org_admin = h.member(boss, org, None, Role::OrgAdmin).await;
        assert_eq!(
            h.tenancy
                .set_limit_policy(&org_admin, LimitTarget::Org(org), None, 1)
                .await,
            Err(TenancyError::Forbidden)
        );
        assert_eq!(
            h.tenancy
                .set_limit_policy(
                    &org_admin,
                    LimitTarget::Team(team),
                    Some(hard("0.40", None)),
                    2
                )
                .await,
            Ok(3)
        );
        assert_eq!(h.account(team, None).await, (Some(dec("0.40")), 3));
        assert_eq!(h.account(team, resource).await, (None, 3));
    })
    .await;
}

#[tokio::test]
async fn invalid_policy_is_rejected() {
    bounded(async {
        let h = harness("tenancy_invalid_policy").await;
        let org = h.org("acme").await;
        let team = h.team(org, "core").await;
        let audits = h.audit_rows().await;
        let revision = h.revision(org).await;
        assert!(matches!(
            h.tenancy
                .set_limit_policy(
                    &h.root,
                    LimitTarget::Team(team),
                    Some(hard("1.00", Some("2.00"))),
                    1
                )
                .await,
            Err(TenancyError::Validation(_))
        ));
        let row = sqlx::query!(
            "SELECT limit_policy, version FROM teams WHERE id = $1",
            to_uuid(team.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!((row.limit_policy, row.version), (None, 1));
        assert_eq!(h.audit_rows().await, audits);
        assert_eq!(h.revision(org).await, revision);

        let tag = NewTag {
            org,
            name: "prod".to_owned(),
            policy: Some(hard("1.00", Some("2.00"))),
        };
        assert!(matches!(
            h.tenancy.create_tag(&h.root, tag).await,
            Err(TenancyError::Validation(_))
        ));
    })
    .await;
}

#[tokio::test]
async fn grant_makes_global_group_resolvable() {
    bounded(async {
        let h = harness("tenancy_grant_global").await;
        let org = h.org("acme").await;
        let other = h.org("other").await;
        let group = h.insert_group(None, "gpt-x").await;
        assert_eq!(h.resolve(org, "gpt-x").await, None);

        let before = h.revision(org).await;
        let grant = NewGrant {
            model_group: group,
            grantee: Grantee::Org(org),
        };
        let id = h.tenancy.grant(&h.root, grant).await.unwrap();
        assert_eq!(h.revision(org).await, before + 1);
        assert_eq!(h.resolve(org, "gpt-x").await, Some(group));

        h.tenancy.revoke_grant(&h.root, id).await.unwrap();
        assert_eq!(h.revision(org).await, before + 2);
        assert_eq!(h.resolve(org, "gpt-x").await, None);

        // An org admin cannot grant itself a global group, and another org's private group is
        // never grantable (Task 13 M3); its own private group can go to its own team.
        let boss = h.user("boss@example.test", None).await;
        let org_admin = h.member(boss, org, None, Role::OrgAdmin).await;
        assert_eq!(
            h.tenancy.grant(&org_admin, grant).await,
            Err(TenancyError::Forbidden)
        );
        let foreign = h.insert_group(Some(other), "theirs").await;
        let foreign_grant = NewGrant {
            model_group: foreign,
            grantee: Grantee::Org(org),
        };
        assert_eq!(
            h.tenancy.grant(&h.root, foreign_grant).await,
            Err(TenancyError::Forbidden)
        );
        let own = h.insert_group(Some(org), "ours").await;
        let team = h.team(org, "core").await;
        let own_grant = NewGrant {
            model_group: own,
            grantee: Grantee::Team(team),
        };
        h.tenancy.grant(&org_admin, own_grant).await.unwrap();
        let grants = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM grants WHERE model_group_id = $1"#,
            to_uuid(foreign.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(grants, 0);
    })
    .await;
}

#[tokio::test]
async fn tag_names_unique_per_org() {
    bounded(async {
        let h = harness("tenancy_tag_names").await;
        let org_a = h.org("a").await;
        let org_b = h.org("b").await;
        let tag = |org, name: &str| NewTag {
            org,
            name: name.to_owned(),
            policy: None,
        };
        h.tenancy
            .create_tag(&h.root, tag(org_a, "prod"))
            .await
            .unwrap();
        assert!(matches!(
            h.tenancy.create_tag(&h.root, tag(org_a, "prod")).await,
            Err(TenancyError::Conflict(_))
        ));
        h.tenancy
            .create_tag(&h.root, tag(org_b, "prod"))
            .await
            .unwrap();
        for bad in ["", "a|b"] {
            assert!(matches!(
                h.tenancy.create_tag(&h.root, tag(org_a, bad)).await,
                Err(TenancyError::Validation(_))
            ));
        }
    })
    .await;
}

#[tokio::test]
async fn foreign_ids_are_forbidden_whether_or_not_they_exist() {
    bounded(async {
        let h = harness("tenancy_no_existence_oracle").await;
        let org_a = h.org("a").await;
        let org_b = h.org("b").await;
        let team_b = h.team(org_b, "b-team").await;
        let group_b = h.insert_group(Some(org_b), "theirs").await;
        let admin = h.user("admin-a@example.test", None).await;
        let admin_a = h.member(admin, org_a, None, Role::OrgAdmin).await;
        let missing_team = TeamId::new(Ulid::new());
        let missing_group = ModelGroupId::new(Ulid::new());

        for team in [team_b, missing_team] {
            let p = NewProject {
                team,
                name: "probe".to_owned(),
            };
            assert_eq!(
                h.tenancy.create_project(&admin_a, p).await,
                Err(TenancyError::Forbidden)
            );
        }
        for model_group in [group_b, missing_group] {
            let g = NewGrant {
                model_group,
                grantee: Grantee::Org(org_a),
            };
            assert_eq!(
                h.tenancy.grant(&admin_a, g).await,
                Err(TenancyError::Forbidden)
            );
        }
        let probe = |user| NewMembership {
            user,
            org: org_a,
            team: None,
            project: None,
            role: Role::OrgAdmin,
        };
        assert_eq!(
            h.tenancy
                .add_membership(&admin_a, probe(UserId::new(Ulid::new())))
                .await,
            Err(TenancyError::Forbidden)
        );

        // A platform admin may write anywhere, so a missing row is reported as such.
        let p = NewProject {
            team: missing_team,
            name: "probe".to_owned(),
        };
        assert_eq!(
            h.tenancy.create_project(&h.root, p).await,
            Err(TenancyError::NotFound)
        );
        let g = NewGrant {
            model_group: missing_group,
            grantee: Grantee::Org(org_a),
        };
        assert_eq!(
            h.tenancy.grant(&h.root, g).await,
            Err(TenancyError::NotFound)
        );
        let missing_project = ProjectId::new(Ulid::new());
        assert_eq!(
            h.tenancy
                .set_limit_policy(&admin_a, LimitTarget::Project(missing_project), None, 1)
                .await,
            Err(TenancyError::Forbidden)
        );
    })
    .await;
}

#[tokio::test]
async fn cross_tenant_writes_are_denied() {
    bounded(async {
        let h = harness("tenancy_cross_tenant").await;
        let org_a = h.org("a").await;
        let org_b = h.org("b").await;
        let team_b = h.team(org_b, "b-team").await;
        let global = h.insert_group(None, "gpt-x").await;
        let grant = NewGrant {
            model_group: global,
            grantee: Grantee::Team(team_b),
        };
        let grant_b = h.tenancy.grant(&h.root, grant).await.unwrap();
        let admin = h.user("admin-a@example.test", None).await;
        let admin_a = h.member(admin, org_a, None, Role::OrgAdmin).await;
        let revision_b = h.revision(org_b).await;

        assert_eq!(
            h.tenancy.revoke_grant(&admin_a, grant_b).await,
            Err(TenancyError::Forbidden)
        );
        assert_eq!(
            h.tenancy
                .set_limit_policy(
                    &admin_a,
                    LimitTarget::Team(team_b),
                    Some(hard("9", None)),
                    1
                )
                .await,
            Err(TenancyError::Forbidden)
        );
        assert_eq!(h.revision(org_b).await, revision_b);
        let team_version = sqlx::query_scalar!(
            "SELECT version FROM teams WHERE id = $1",
            to_uuid(team_b.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(team_version, 1);
    })
    .await;
}

#[tokio::test]
async fn org_admin_cannot_set_limits_on_a_platform_admins_membership() {
    bounded(async {
        let h = harness("tenancy_membership_limit_ceiling").await;
        let org = h.org("acme").await;
        let team = h.team(org, "core").await;
        let boss = h.user("boss@example.test", None).await;
        let org_admin = h.member(boss, org, None, Role::OrgAdmin).await;
        let ops = h.user("ops@example.test", Some(Role::PlatformAdmin)).await;
        let dev = h.user("dev@example.test", None).await;
        let join = |user| NewMembership {
            user,
            org,
            team: Some(team),
            project: None,
            role: Role::Member,
        };
        let ops_membership = h.tenancy.add_membership(&h.root, join(ops)).await.unwrap();
        let dev_membership = h.tenancy.add_membership(&h.root, join(dev)).await.unwrap();
        let revision = h.revision(org).await;
        assert_eq!(
            h.tenancy
                .set_limit_policy(
                    &org_admin,
                    LimitTarget::Membership(ops_membership),
                    Some(hard("1", None)),
                    1
                )
                .await,
            Err(TenancyError::RoleAboveActor)
        );
        assert_eq!(h.revision(org).await, revision);
        assert_eq!(
            h.tenancy
                .set_limit_policy(
                    &org_admin,
                    LimitTarget::Membership(dev_membership),
                    Some(hard("1", None)),
                    1
                )
                .await,
            Ok(2)
        );
    })
    .await;
}

#[tokio::test]
async fn key_callers_need_admin_write_and_an_owner_user() {
    bounded(async {
        let h = harness("tenancy_key_callers").await;
        let org = h.org("acme").await;
        let team = h.team(org, "core").await;
        let owner = h.user("owner@example.test", None).await;

        let read_only = key_actor(Some(owner), &[KeyScope::Inference, KeyScope::AdminRead]);
        let o = NewOrg {
            name: "via-key".to_owned(),
        };
        assert_eq!(
            h.tenancy.create_org(&read_only, o).await,
            Err(TenancyError::Forbidden)
        );

        let ownerless = key_actor(None, &[KeyScope::AdminWrite]);
        let sa = NewServiceAccount {
            team,
            name: "ci-bot".to_owned(),
            role: Role::Member,
        };
        assert_eq!(
            h.tenancy.create_service_account(&ownerless, sa).await,
            Err(TenancyError::Forbidden)
        );
        let global = h.insert_group(None, "gpt-x").await;
        let grant = NewGrant {
            model_group: global,
            grantee: Grantee::Org(org),
        };
        assert_eq!(
            h.tenancy.grant(&ownerless, grant).await,
            Err(TenancyError::Forbidden)
        );

        let writer = key_actor(Some(owner), &[KeyScope::AdminWrite]);
        h.tenancy.grant(&writer, grant).await.unwrap();
        let actor_kind =
            sqlx::query_scalar!("SELECT actor_kind FROM audit_log WHERE action = 'grant.create'")
                .fetch_one(&h.pool)
                .await
                .unwrap();
        assert_eq!(actor_kind, "key");
    })
    .await;
}
