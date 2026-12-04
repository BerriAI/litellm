//! A real gateway process with the principals the console's frontend suites sign in as.

use std::time::Duration;

use litellm_app::UlidGen;
use litellm_app::admin::tenancy::Tenancy;
use litellm_app::license::LicenseHandle;
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{EventId, OrgId, TeamId, UserId};
use litellm_infra_identity::Argon2Hasher;
use litellm_infra_postgres::ids::{from_uuid, to_uuid};
use litellm_infra_postgres::logins::PgLoginRepo;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_ports::identity::{LoginRepo, PasswordHasher};
use litellm_ports::tenancy::{
    Actor, AuditActorKind, AuditEntry, NewMembership, NewOrg, NewTeam, NewUser,
};
use litellm_test_suite::pg::test_pool_sizes;
use litellm_test_suite::server::ServerProcess;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;

use crate::server::Fixture;
use crate::server::p6_wiring::{ADMIN_EMAIL, MASTER, http};

pub(crate) const ADMIN_PASSWORD: &str = "initial-admin-password";
const USER_PASSWORD: &str = "console-test-password-1";

fn audit() -> AuditEntry {
    AuditEntry {
        id: EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::System,
        actor_id: "console-test".to_owned(),
    }
}

async fn user(
    tenancy: &Tenancy<PgTenancyRepo, UlidGen>,
    logins: &PgLoginRepo,
    root: &Actor,
    email: &str,
) -> UserId {
    let user = tenancy
        .create_user(
            root,
            NewUser {
                email: email.to_owned(),
                platform_role: None,
            },
        )
        .await
        .unwrap();
    let phc = Argon2Hasher::new()
        .hash(&SecretValue::new(USER_PASSWORD))
        .await
        .unwrap();
    logins.set_password(&audit(), user, &phc).await.unwrap();
    user
}

/// Bootstraps `server`, then seeds an organization with one team, a plain member, and a user who
/// administers the organization and is a member of its team. Returns the JSON seed the vitest
/// harness reads (`LITELLM_CONSOLE_SEED`).
pub(crate) async fn seed(fx: &Fixture, server: &ServerProcess) -> String {
    let auth = format!("Bearer {MASTER}");
    let (status, body) = http(
        server,
        "POST",
        "/admin/v1/bootstrap",
        &[
            ("Authorization", auth.as_str()),
            ("Content-Type", "application/json"),
        ],
        &json!({"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD}).to_string(),
    )
    .await;
    assert_eq!(status, 201, "{body}");
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(fx.db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-console-seed".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let admin = sqlx::query_scalar!("SELECT id FROM users WHERE email = $1", ADMIN_EMAIL)
        .fetch_one(pools.admin())
        .await
        .unwrap();
    let admin = UserId::new(from_uuid(admin));
    let root = Actor {
        subject: Subject {
            caller: Caller::Session { user: admin },
            grants: vec![RoleGrant {
                role: Role::PlatformAdmin,
                scope: RoleScope::Platform,
            }],
        },
        audit_id: admin.to_string(),
    };
    let (license, _writer) = LicenseHandle::new();
    let tenancy = Tenancy::new(PgTenancyRepo::new(&pools), UlidGen, license);
    let logins = PgLoginRepo::new(&pools);
    let org: OrgId = tenancy
        .create_org(
            &root,
            NewOrg {
                name: "console-org".to_owned(),
            },
        )
        .await
        .unwrap();
    let team: TeamId = tenancy
        .create_team(
            &root,
            NewTeam {
                org,
                name: "console-team".to_owned(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap();
    let member = user(&tenancy, &logins, &root, "console-member@example.test").await;
    let org_admin = user(&tenancy, &logins, &root, "console-org-admin@example.test").await;
    // A user with no membership and so no grant: holds no permission at all.
    user(&tenancy, &logins, &root, "console-bare@example.test").await;
    let membership = |user: UserId, team: Option<TeamId>, role: Role| NewMembership {
        user,
        org,
        team,
        project: None,
        role,
    };
    for new in [
        membership(member, Some(team), Role::Member),
        membership(org_admin, Some(team), Role::Member),
        membership(org_admin, None, Role::OrgAdmin),
    ] {
        tenancy.add_membership(&root, new).await.unwrap();
    }
    // A user's own MCP credentials belong to the organization they call home; an invitation or a
    // sign-in sets it, so the seed sets it for the two users who hold a membership.
    for user in [member, org_admin] {
        sqlx::query!(
            "UPDATE users SET home_org_id = $2 WHERE id = $1",
            to_uuid(user.ulid()),
            to_uuid(org.ulid())
        )
        .execute(pools.admin())
        .await
        .unwrap();
    }
    let seed: Value = json!({
        "base_url": server.base_url(),
        "admin": {"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD},
        "member": {
            "email": "console-member@example.test", "password": USER_PASSWORD,
            "team_id": team.to_string(), "user_id": member.to_string(),
        },
        "org_admin": {
            "email": "console-org-admin@example.test", "password": USER_PASSWORD,
            "team_id": team.to_string(), "org_id": org.to_string(),
            "user_id": org_admin.to_string(),
        },
        "bare": {"email": "console-bare@example.test", "password": USER_PASSWORD},
    });
    seed.to_string()
}
