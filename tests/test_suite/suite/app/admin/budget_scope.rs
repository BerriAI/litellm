//! `scope=me` budget reads are authorized and limited to what the caller may see (plan P10 Task
//! 13; design §8.11.8) over real PostgreSQL, with principals built directly.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use litellm_app::admin::budgets::BudgetAdmin;
use litellm_app::admin::failure::AdminFailure;
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::authz::{AuthMethod, Caller, KeyScope, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{ApiKeyId, OrgId, TeamId, UserId};
use litellm_infra_postgres::billing::{BillingConfig, PgBillingRepo};
use litellm_infra_postgres::budgets::PgBudgetReadRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_ports::tenancy::Actor;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::TenantFixture;
use litellm_util::secret::SecretValue;
use ulid::Ulid;

fn actor(caller: Caller, grants: Vec<RoleGrant>) -> Actor {
    Actor {
        subject: Subject { caller, grants },
        audit_id: "test".to_owned(),
    }
}

async fn account(pool: &sqlx::PgPool, kind: &str, id: &str) {
    sqlx::query(
        "INSERT INTO budget_accounts (id, scope_kind, scope_id, period_type, period_start, hard_limit, policy_version)
         VALUES ($1, $2, $3, 'month', date_trunc('month', now() AT TIME ZONE 'UTC')::date, 1.00, 1)",
    )
    .bind(uuid::Uuid::from_u128(Ulid::new().0))
    .bind(kind)
    .bind(id)
    .execute(pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn a_key_sees_only_its_own_scope_an_external_principal_is_refused_and_a_roleless_user_too() {
    let db = TestDb::fresh("budget_scope_me").unwrap();
    let pool = db.pool().await.unwrap();
    let ids = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-budget-scope".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let admin = BudgetAdmin::new(
        PgBillingRepo::new(
            &pools,
            BillingConfig {
                lease_ttl: Duration::from_secs(600),
                accrual_lookback_days: 7,
            },
            Arc::new(UlidGen),
        ),
        PgBudgetReadRepo::new(&pools),
        PgTenancyRepo::new(&pools),
        SystemClock,
    );
    let (org, team) = (OrgId::new(ids.org), TeamId::new(ids.team));
    let owner = UserId::new(ids.user);
    // The owner's key, a second key of the same owner, and the team's own account.
    let key = ApiKeyId::new(ids.key);
    let other_key = Ulid::new();
    sqlx::query("INSERT INTO api_keys (id, lineage_root_id, org_id, team_id, state, owner_user_id, scopes, name, key_hash, key_prefix, issued_at) VALUES ($1, $1, $2, $3, 'active', $4, '{inference}', 'second', sha256(convert_to($1::text, 'UTF8')), 'second00', now())")
        .bind(uuid::Uuid::from_u128(other_key.0))
        .bind(to_uuid(org.ulid()))
        .bind(to_uuid(team.ulid()))
        .bind(to_uuid(owner.ulid()))
        .execute(&pool)
        .await
        .unwrap();
    account(&pool, "key", &ids.key.to_string()).await;
    account(&pool, "key", &other_key.to_string()).await;
    account(&pool, "team", &ids.team.to_string()).await;
    let key_actor = |scopes: &[KeyScope]| {
        actor(
            Caller::Key {
                key,
                scopes: scopes.iter().copied().collect::<BTreeSet<_>>(),
                owner_user: Some(owner),
            },
            vec![RoleGrant {
                role: Role::OrgAdmin,
                scope: RoleScope::Org(org),
            }],
        )
    };
    // A key with admin:read sees its own account only: not the owner's other key, not the team.
    let rows = admin
        .my_balances(&key_actor(&[KeyScope::AdminRead]), None)
        .await
        .unwrap();
    assert_eq!(
        rows.iter()
            .map(|r| (r.scope_kind.as_str(), r.scope_id.as_str()))
            .collect::<Vec<_>>(),
        [("key", ids.key.to_string().as_str())]
    );
    // Without admin:read the key is refused outright.
    assert_eq!(
        admin
            .my_balances(&key_actor(&[KeyScope::Inference]), None)
            .await,
        Err(AdminFailure::Forbidden)
    );
    // An external principal and the master key are refused.
    let external = actor(
        Caller::External {
            user: Some(owner),
            method: AuthMethod::VirtualKey,
            scopes: BTreeSet::from([KeyScope::AdminRead]),
        },
        Vec::new(),
    );
    assert_eq!(
        admin.my_balances(&external, None).await,
        Err(AdminFailure::Forbidden)
    );
    assert_eq!(
        admin
            .my_balances(&actor(Caller::MasterKey, Vec::new()), None)
            .await,
        Err(AdminFailure::Forbidden)
    );
    // A session without a role that reads spend is refused; with one it sees only its own accounts.
    let roleless = actor(Caller::Session { user: owner }, Vec::new());
    assert_eq!(
        admin.my_balances(&roleless, None).await,
        Err(AdminFailure::Forbidden)
    );
    let member = actor(
        Caller::Session { user: owner },
        vec![RoleGrant {
            role: Role::Member,
            scope: RoleScope::Team(team),
        }],
    );
    let mine = admin.my_balances(&member, None).await.unwrap();
    let mut seen: Vec<&str> = mine.iter().map(|r| r.scope_id.as_str()).collect();
    seen.sort_unstable();
    let mut expected = vec![ids.key.to_string(), other_key.to_string()];
    expected.sort();
    assert_eq!(
        seen,
        expected.iter().map(String::as_str).collect::<Vec<_>>(),
        "never the team's account"
    );
    // A member of another team reaches none of these.
    let elsewhere = actor(
        Caller::Session { user: owner },
        vec![RoleGrant {
            role: Role::Member,
            scope: RoleScope::Team(TeamId::new(Ulid::new())),
        }],
    );
    assert!(
        admin
            .my_balances(&elsewhere, None)
            .await
            .unwrap()
            .is_empty()
    );
}
