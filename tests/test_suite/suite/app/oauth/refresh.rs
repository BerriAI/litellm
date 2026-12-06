//! Refresh families on the real stores (design §8.10.12): PostgreSQL is the fact, so a Redis
//! outage does not touch a refresh, and of any number of concurrent presentations of one token
//! exactly one rotates it.

use std::sync::Arc;
use std::time::Duration;

use futures_util::future::join_all;
use litellm_app::OsSecretRng;
use litellm_app::oauth::OAuthErrorKind;
use litellm_app::admin::failure::AdminFailure;
use litellm_app::oauth::grants::{
    GrantService, IssuedTokens, NewGrant, OAuthClientAdmin, OAuthClientFlows,
};
use litellm_app::oauth::registration::{ClientRecord, RegistrationService};
use litellm_app::oauth::token::{CodeExchange, TokenService};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{OAuthGrantId, OrgId, TeamId, UserId};
use litellm_domain::oauth::client::RegistrationRequest;
use litellm_domain::oauth::grant::GrantKind;
use litellm_infra_identity::{GatewayTokenSigner, GatewayTokenVerifier};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::oauth::{PgGrants, PgOAuthClients};
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_redis::{KeySpace, RedisClient, RedisConfig, RedisFlowStore, RedisMode};
use litellm_ports::sessions::{FlowKind, FlowStore};
use litellm_ports::tenancy::Actor;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use ulid::Ulid;
use url::Url;

use super::support::{BASE, Ids, NoFetch, REDIRECT, TestClock, rig, scopes_of, shared_keys};
use crate::support::bounded;

type Tokens =
    TokenService<RegistrationService<PgOAuthClients, RedisFlowStore>, RedisFlowStore, PgGrants>;

/// A flow store on a Redis nobody listens on: every operation fails.
fn redis_down() -> RedisFlowStore {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut cfg = RedisConfig::new(RedisMode::Single {
        url: SecretValue::new(format!("redis://127.0.0.1:{port}")),
    });
    cfg.connect_timeout = Duration::from_millis(300);
    cfg.key_prefix = "oauth-refresh-outage".to_owned();
    RedisFlowStore::new(
        RedisClient::connect_lazy(cfg),
        KeySpace::new("oauth-refresh-outage"),
    )
}

struct Env {
    db: TestDb,
    pool: PgPool,
    pools: PgPools,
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
        application_name: "litellm-test-oauth-refresh".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    Env { db, pool, pools }
}

impl Env {
    async fn org(&self, name: &str) -> OrgId {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO organizations (id, name) VALUES ($1, $2)",
            to_uuid(id),
            name
        )
        .execute(&self.pool)
        .await
        .unwrap();
        OrgId::new(id)
    }

    async fn team(&self, org: OrgId, name: &str) -> TeamId {
        let id = TeamId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, $3)",
            to_uuid(id.ulid()),
            to_uuid(org.ulid()),
            name
        )
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    async fn user(&self) -> UserId {
        let id = UserId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO users (id, email) VALUES ($1, 'creator@example.test')",
            to_uuid(id.ulid())
        )
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
        drop(self.db);
    }
}

struct Setup {
    tokens: Arc<Tokens>,
    grants: Arc<GrantService<PgGrants>>,
    client: ClientRecord,
    issued: IssuedTokens,
    /// The user who authorized the client.
    user: UserId,
}

/// A grant family in PostgreSQL, served by a token service whose flow store is down.
async fn setup(e: &Env) -> Setup {
    let base = rig();
    let clock = TestClock::new();
    let org = e.org("acme").await;
    let (user, team) = (e.user().await, e.team(org, "core").await);
    let registration = Arc::new(RegistrationService::new(
        PgOAuthClients::new(&e.pools),
        redis_down(),
        Arc::new(NoFetch),
        Arc::new(Ids),
        Arc::clone(&base.cfg),
    ));
    let registered = registration
        .register(RegistrationRequest {
            redirect_uris: vec![REDIRECT.to_owned()],
            client_name: Some("Refresh Client".to_owned()),
            software_id: None,
        })
        .await
        .unwrap();
    let client = registration
        .resolve_client(&registered.client_id.to_string())
        .await
        .unwrap();
    let signer = GatewayTokenSigner::new(
        Arc::clone(&base.keys),
        base.cfg.issuer(),
        Arc::new(clock.clone()),
        Arc::new(OsSecretRng),
    );
    let verifier = GatewayTokenVerifier::new(Arc::clone(&base.keys), base.cfg.issuer());
    let grants = Arc::new(GrantService::new(
        PgGrants::new(&e.pools),
        Arc::new(signer),
        Arc::new(verifier),
        Arc::new(clock.clone()),
        Arc::new(OsSecretRng),
        Arc::new(Ids),
    ));
    let issued = grants
        .issue(NewGrant {
            user,
            client: &client,
            team,
            key: None,
            kind: GrantKind::Mcp,
            scopes: scopes_of(&["mcp"]),
            audience: Url::parse(&format!("{BASE}/mcp")).unwrap(),
        })
        .await
        .unwrap();
    let tokens = Arc::new(TokenService::new(
        registration,
        redis_down(),
        Arc::clone(&grants),
        shared_keys(),
        Arc::new(clock),
    ));
    Setup {
        tokens,
        grants,
        client,
        issued,
        user,
    }
}

#[tokio::test]
async fn refresh_survives_redis_outage_because_pg_is_the_fact() {
    bounded(async {
        let e = env("oauth_refresh_outage").await;
        let s = setup(&e).await;
        assert!(
            redis_down().take(FlowKind::OAuthCode, "any").await.is_err(),
            "the flow store is really down"
        );
        let code = SecretValue::new("any-code");
        let verifier = SecretValue::new("v".repeat(43));
        assert_eq!(
            s.tokens
                .authorization_code(CodeExchange {
                    client_id: &s.client.wire_id,
                    code: &code,
                    redirect_uri: Some(REDIRECT),
                    code_verifier: Some(&verifier),
                })
                .await
                .unwrap_err()
                .kind,
            OAuthErrorKind::TemporarilyUnavailable,
            "what lives in Redis is unavailable during the outage"
        );

        let second = s
            .tokens
            .refresh_token(&s.client.wire_id, &s.issued.refresh_token)
            .await
            .unwrap();
        let third = s
            .tokens
            .refresh_token(&s.client.wire_id, &second.refresh_token)
            .await
            .unwrap();
        assert_ne!(second.refresh_token, third.refresh_token);
        // Reuse detection is PostgreSQL's too, and it does not fail open: the replay is refused
        // and the live successor dies with the family.
        for stale in [&s.issued.refresh_token, &third.refresh_token] {
            assert_eq!(
                s.tokens
                    .refresh_token(&s.client.wire_id, stale)
                    .await
                    .unwrap_err()
                    .kind,
                OAuthErrorKind::InvalidGrant
            );
        }
        assert!(!s.grants.is_active(s.issued.grant).await.unwrap());
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn concurrent_refresh_of_the_same_token_yields_exactly_one_success() {
    bounded(async {
        let e = env("oauth_refresh_race").await;
        let s = setup(&e).await;
        let attempts = (0..16).map(|_| {
            let tokens = Arc::clone(&s.tokens);
            let wire = s.client.wire_id.clone();
            let presented = s.issued.refresh_token.clone();
            tokio::spawn(async move { tokens.refresh_token(&wire, &presented).await })
        });
        let outcomes: Vec<_> = join_all(attempts)
            .await
            .into_iter()
            .map(|joined| joined.unwrap())
            .collect();
        let winners: Vec<&IssuedTokens> = outcomes.iter().filter_map(|o| o.as_ref().ok()).collect();
        assert_eq!(
            winners.len(),
            1,
            "exactly one presentation rotates the token"
        );
        for loser in outcomes.iter().filter_map(|o| o.as_ref().err()) {
            assert_eq!(loser.kind, OAuthErrorKind::InvalidGrant);
        }
        // The losers presented a retired token: the family is revoked, the winner's token with it.
        assert!(!s.grants.is_active(s.issued.grant).await.unwrap());
        assert_eq!(
            s.tokens
                .refresh_token(&s.client.wire_id, &winners[0].refresh_token)
                .await
                .unwrap_err()
                .kind,
            OAuthErrorKind::InvalidGrant
        );
        e.close().await;
    })
    .await;
}

fn actor(caller: Caller, grants: Vec<RoleGrant>) -> Actor {
    Actor {
        subject: Subject { caller, grants },
        audit_id: "suite".to_owned(),
    }
}

async fn revocation_audits(pool: &PgPool) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "count!" FROM audit_log WHERE action = 'oauth_grant.revoke'"#
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn oauth_grants_are_listed_and_revoked_by_their_user_and_a_platform_admin_only() {
    bounded(async {
        let e = env("oauth_client_admin").await;
        let s = setup(&e).await;
        let admin = OAuthClientAdmin::new(PgGrants::new(&e.pools), Arc::new(Ids));
        let grant = s.issued.grant;
        let owner = actor(Caller::Session { user: s.user }, vec![]);
        let stranger = actor(
            Caller::Session {
                user: UserId::new(Ulid::new()),
            },
            vec![],
        );
        let platform = |role| {
            actor(
                Caller::Session {
                    user: UserId::new(Ulid::new()),
                },
                vec![RoleGrant {
                    role,
                    scope: RoleScope::Platform,
                }],
            )
        };
        let org_admin = actor(
            Caller::Session {
                user: UserId::new(Ulid::new()),
            },
            vec![RoleGrant {
                role: Role::OrgAdmin,
                scope: RoleScope::Org(e.org("other").await),
            }],
        );
        // The user lists its own grants without naming itself.
        let own = admin.list(&owner, None).await.unwrap();
        assert_eq!(own.len(), 1);
        assert_eq!(own[0].id, grant);
        assert!(!own[0].revoked);
        // Another user's grants are refused to everyone but a platform admin.
        for refused in [&stranger, &org_admin, &platform(Role::PlatformViewer)] {
            assert_eq!(
                admin.list(refused, Some(s.user)).await,
                Err(AdminFailure::Forbidden)
            );
            assert_eq!(
                admin.revoke(refused, grant).await,
                Err(AdminFailure::NotFound)
            );
        }
        assert_eq!(revocation_audits(&e.pool).await, 0);
        assert!(s.grants.is_active(grant).await.unwrap());
        let master = actor(Caller::MasterKey, vec![]);
        assert!(matches!(
            admin.list(&master, None).await,
            Err(AdminFailure::InvalidRequest { .. })
        ));
        assert_eq!(
            admin
                .list(&platform(Role::PlatformAdmin), Some(s.user))
                .await
                .unwrap()
                .len(),
            1
        );
        // The user revokes its own grant: the family ends at once and the revocation is audited;
        // revoking it again succeeds. An unknown grant is absent.
        admin.revoke(&owner, grant).await.unwrap();
        assert!(!s.grants.is_active(grant).await.unwrap());
        assert!(admin.list(&owner, None).await.unwrap()[0].revoked);
        assert_eq!(revocation_audits(&e.pool).await, 1);
        admin
            .revoke(&platform(Role::PlatformAdmin), grant)
            .await
            .unwrap();
        assert_eq!(revocation_audits(&e.pool).await, 2);
        assert_eq!(
            admin
                .revoke(&owner, OAuthGrantId::new(Ulid::new()))
                .await,
            Err(AdminFailure::NotFound)
        );
        e.close().await;
    })
    .await;
}
