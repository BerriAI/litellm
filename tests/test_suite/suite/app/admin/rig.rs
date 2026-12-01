//! A real-PostgreSQL rig shared by the tenancy administration tests (plan P10 Tasks 9, 9b, 10).

use std::sync::Arc;
use std::time::Duration;

use litellm_app::UlidGen;
use litellm_app::admin::end_user_admin::EndUserAdmin;
use litellm_app::admin::grants::GrantAdmin;
use litellm_app::admin::limits::LimitTemplateAdmin;
use litellm_app::admin::settings::SettingsAdmin;
use litellm_app::admin::tenancy::Tenancy;
use litellm_app::admin::users::UserAdmin;
use litellm_app::license::{Gate, GateCounters, LicenseHandle};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{OrgId, TeamId, UserId};
use litellm_infra_postgres::admin_grants::PgGrantAdminRepo;
use litellm_infra_postgres::admin_limits::PgLimitTemplateRepo;
use litellm_infra_postgres::admin_users::{
    PgEndUserAdminRepo, PgServiceAccountTagRepo, PgUserAdminRepo,
};
use litellm_infra_postgres::end_users::PgEndUserRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::settings::PgSettingsRepo;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_ports::tenancy::{Actor, NewMembership, NewOrg, NewTeam, NewUser};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use ulid::Ulid;

pub(super) type Users = UserAdmin<PgTenancyRepo, PgUserAdminRepo, PgServiceAccountTagRepo, UlidGen>;
pub(super) type Ends = EndUserAdmin<PgTenancyRepo, PgEndUserAdminRepo, PgEndUserRepo, UlidGen>;
pub(super) type Templates = LimitTemplateAdmin<PgTenancyRepo, UlidGen, PgLimitTemplateRepo>;
pub(super) type Grants = GrantAdmin<PgTenancyRepo, UlidGen, PgGrantAdminRepo>;
pub(super) type Settings = SettingsAdmin<PgSettingsRepo, UlidGen, PgLicenseRepo>;

/// How many items one bulk request may hold in the rig.
pub(super) const BULK_MAX: usize = 3;

pub(super) struct Rig {
    _db: TestDb,
    pub(super) pool: PgPool,
    pub(super) tenancy: Tenancy<PgTenancyRepo, UlidGen>,
    pub(super) users: Users,
    pub(super) ends: Ends,
    pub(super) templates: Templates,
    pub(super) grants: Grants,
    pub(super) settings: Settings,
    pub(super) root: Actor,
    pub(super) root_user: UserId,
    pub(super) org_a: OrgId,
    pub(super) org_b: OrgId,
    pub(super) team_a: TeamId,
    pub(super) team_b: TeamId,
}

pub(super) fn actor(user: UserId, role: Role, scope: RoleScope) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant { role, scope }],
        },
        audit_id: user.to_string(),
    }
}

pub(super) async fn rig(case: &str) -> Rig {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-tenancy-users".to_owned(),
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
    let mut orgs = Vec::new();
    for name in ["org-a", "org-b"] {
        let org = tenancy
            .create_org(&root, NewOrg { name: name.into() })
            .await
            .unwrap();
        let team = tenancy
            .create_team(
                &root,
                NewTeam {
                    org,
                    name: format!("team-{name}"),
                    limit_policy: None,
                    allowed_models: None,
                },
            )
            .await
            .unwrap();
        orgs.push((org, team));
    }
    let users = UserAdmin::new(
        make(),
        PgUserAdminRepo::new(&pools),
        PgServiceAccountTagRepo::new(&pools),
        BULK_MAX,
    );
    let ends = EndUserAdmin::new(
        make(),
        PgEndUserAdminRepo::new(&pools),
        PgEndUserRepo::new(&pools, Arc::new(UlidGen)),
    );
    let templates = LimitTemplateAdmin::new(make(), PgLimitTemplateRepo::new(&pools));
    let grants = GrantAdmin::new(make(), PgGrantAdminRepo::new(&pools));
    let gate = Gate::new(
        license.clone(),
        PgLicenseRepo::new(&pools, Arc::new(UlidGen)),
        UlidGen,
        Arc::new(GateCounters::default()),
    );
    let settings = SettingsAdmin::new(
        PgSettingsRepo::new(&pools),
        UlidGen,
        gate,
        365,
        Default::default(),
    );
    Rig {
        _db: db,
        pool,
        tenancy,
        users,
        ends,
        templates,
        grants,
        settings,
        root,
        root_user,
        org_a: orgs[0].0,
        org_b: orgs[1].0,
        team_a: orgs[0].1,
        team_b: orgs[1].1,
    }
}

impl Rig {
    pub(super) async fn user(&self, email: &str) -> UserId {
        self.tenancy
            .create_user(
                &self.root,
                NewUser {
                    email: email.to_owned(),
                    platform_role: None,
                },
            )
            .await
            .unwrap()
    }

    /// A user with a role in an organization (and team).
    pub(super) async fn member(
        &self,
        email: &str,
        role: Role,
        org: OrgId,
        team: Option<TeamId>,
    ) -> UserId {
        let user = self.user(email).await;
        self.tenancy
            .add_membership(
                &self.root,
                NewMembership {
                    user,
                    org,
                    team,
                    project: None,
                    role,
                },
            )
            .await
            .unwrap();
        user
    }

    pub(super) async fn org_revision(&self, org: OrgId) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT revision AS "r!" FROM config_revision WHERE org_id = $1"#,
            to_uuid(org.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    pub(super) async fn user_version(&self, user: UserId) -> u64 {
        let version = sqlx::query_scalar!(
            r#"SELECT version AS "v!" FROM users WHERE id = $1"#,
            to_uuid(user.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .unwrap();
        u64::try_from(version).unwrap()
    }

    /// A key row owned by `owner` in `team`, in the given state and with the given block reasons.
    pub(super) async fn key(
        &self,
        org: OrgId,
        team: TeamId,
        owner: UserId,
        state: &str,
        reasons: &[&str],
    ) -> Ulid {
        let id = Ulid::new();
        let reasons: Vec<String> = reasons.iter().map(|r| (*r).to_owned()).collect();
        sqlx::query!(
            "INSERT INTO api_keys (id, org_id, team_id, state, block_reasons, owner_user_id,
                                   key_hash, key_prefix, issued_at, lineage_root_id)
             VALUES ($1, $2, $3, $4, $5, $6, $7, 'abcd1234', now(), $1)",
            to_uuid(id),
            to_uuid(org.ulid()),
            to_uuid(team.ulid()),
            state,
            &reasons,
            to_uuid(owner.ulid()),
            &id.to_bytes().repeat(2)[..32]
        )
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    pub(super) async fn key_state(&self, key: Ulid) -> (String, Vec<String>) {
        let row = sqlx::query!(
            "SELECT state, block_reasons FROM api_keys WHERE id = $1",
            to_uuid(key)
        )
        .fetch_one(&self.pool)
        .await
        .unwrap();
        (row.state, row.block_reasons)
    }
}
