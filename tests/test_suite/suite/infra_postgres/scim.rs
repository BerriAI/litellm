//! SCIM repository: token limits and lookup, and the change guard under concurrency (plan Task
//! 26; design §8.21.7, D37, D42).

use std::sync::Arc;
use std::time::Duration;

use futures_util::future::join_all;
use jiff::{SignedDuration, Timestamp};
use litellm_app::UlidGen;
use litellm_domain::authz::Role;
use litellm_domain::identity::mapping::RoleSync;
use litellm_domain::identity::provider::{GuardConfig, ProviderKind};
use litellm_domain::identity::scim::{GroupChange, ScimGroup, ScimUser};
use litellm_domain::ids::{
    EventId, IdentityProviderId, ScimGroupId, ScimTokenId, TeamId, UserId, UserIdentityId,
};
use litellm_domain::license::limits::LimitPoint;
use litellm_infra_postgres::identity::{PgIdentityRepo, PgUserIdentityRepo};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_infra_postgres::scim::PgScimRepo;
use litellm_ports::identity::{
    GuardRequest, IdentityRepo, NewProvider, NewScimGroup, NewScimToken, NewScimUser,
    ProviderDraft, ProviderMode, ScimContext, ScimRepo, ScimRepoError, ScimTokenError,
};
use litellm_ports::identity::{MergeRequest, UserIdentityRepo};
use litellm_ports::license::LimitContext;
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use serde_json::json;
use sqlx::PgPool;
use ulid::Ulid;

use super::bounded;

struct Harness {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    repo: PgScimRepo,
    provider: IdentityProviderId,
}

fn audit() -> AuditEntry {
    AuditEntry {
        id: EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::System,
        actor_id: "test".to_owned(),
    }
}

fn limit(point: LimitPoint) -> LimitContext {
    LimitContext {
        point,
        limits: None,
        auto_router_entitled: false,
        audit_id: EventId::new(Ulid::new()),
        alert_id: EventId::new(Ulid::new()),
    }
}

async fn harness(case: &str) -> Harness {
    harness_with(case, test_pool_sizes().admin).await
}

async fn harness_with(case: &str, admin: u32) -> Harness {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: PoolSizes {
            admin,
            ..test_pool_sizes()
        },
        acquire_timeout: Duration::from_secs(30),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-scim-repo".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let identity = PgIdentityRepo::new(&pools);
    let provider = IdentityProviderId::new(Ulid::new());
    let draft = ProviderDraft {
        owner_org: None,
        name: "scim".to_owned(),
        kind: ProviderKind::Scim,
        enabled: true,
        mode: ProviderMode::Active,
        config: json!({}),
        credential_id: None,
        aux_credential_id: None,
        max_role: Role::OrgAdmin,
        role_sync: RoleSync::Sync,
        jit_enabled: false,
    };
    let new = NewProvider {
        id: provider,
        draft,
        created_by_user: None,
        created_by_role: Some(Role::PlatformAdmin),
    };
    identity
        .create_provider(&audit(), &new, None)
        .await
        .unwrap();
    Harness {
        _db: db,
        pool,
        repo: PgScimRepo::new(&pools, Arc::new(UlidGen)),
        pools,
        provider,
    }
}

impl Harness {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    fn ctx(&self, threshold_min: u32) -> ScimContext {
        ScimContext {
            provider: self.provider,
            owner_org: None,
            auto_create_team_org: None,
            max_role: Role::Member,
            role_sync: RoleSync::Sync,
            mappings: Vec::new(),
            guard: GuardConfig {
                threshold_min,
                ..GuardConfig::default()
            },
        }
    }

    fn token(&self, seed: u8) -> NewScimToken {
        NewScimToken {
            id: ScimTokenId::new(Ulid::new()),
            token_hash: [seed; 32],
            prefix: format!("{seed:08}"),
            expires_at: Timestamp::now()
                .checked_add(SignedDuration::from_hours(24))
                .unwrap(),
            allowed_cidrs: None,
            idempotency: None,
        }
    }

    async fn last_used_us(&self, id: ScimTokenId) -> Option<i64> {
        sqlx::query_scalar!(
            r#"SELECT (extract(epoch from last_used_at) * 1000000)::bigint AS "us?"
                 FROM scim_tokens WHERE id = $1"#,
            to_uuid(id.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }
}

#[tokio::test]
async fn token_count_is_enforced_per_provider() {
    bounded(async {
        let h = harness("scim_repo_tokens").await;
        let results = join_all((1..=5u8).map(|seed| {
            let row = h.token(seed);
            let repo = &h.repo;
            let provider = h.provider;
            async move { repo.create_token(&audit(), provider, &row).await }
        }))
        .await;
        let created = results.iter().filter(|r| r.is_ok()).count();
        let refused = results
            .iter()
            .filter(|r| matches!(r, Err(ScimTokenError::TooMany)))
            .count();
        assert_eq!((created, refused), (2, 3));
        let listed = h.repo.list_tokens(h.provider).await.unwrap();
        assert_eq!(listed.len(), 2);

        h.repo
            .revoke_token(&audit(), h.provider, listed[0].id)
            .await
            .unwrap();
        h.repo
            .create_token(&audit(), h.provider, &h.token(9))
            .await
            .unwrap();
        assert_eq!(
            h.repo
                .create_token(&audit(), h.provider, &h.token(10))
                .await,
            Err(ScimTokenError::TooMany)
        );
        assert_eq!(
            h.repo
                .revoke_token(&audit(), h.provider, listed[0].id)
                .await,
            Err(ScimTokenError::NotFound),
            "a revoked token is revoked once"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn token_lookup_stamps_last_used_at_once_a_minute() {
    bounded(async {
        let h = harness("scim_repo_last_used").await;
        let row = h.token(7);
        h.repo
            .create_token(&audit(), h.provider, &row)
            .await
            .unwrap();
        assert_eq!(h.last_used_us(row.id).await, None);

        let found = h.repo.token_lookup(&[7; 32]).await.unwrap().unwrap();
        assert_eq!(
            (found.id, found.provider, found.revoked),
            (row.id, h.provider, false)
        );
        let first = h.last_used_us(row.id).await.unwrap();

        h.repo.token_lookup(&[7; 32]).await.unwrap().unwrap();
        assert_eq!(
            h.last_used_us(row.id).await,
            Some(first),
            "throttled within a minute"
        );

        sqlx::query!(
            "UPDATE scim_tokens SET last_used_at = now() - interval '2 minutes' WHERE id = $1",
            to_uuid(row.id.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        h.repo.token_lookup(&[7; 32]).await.unwrap().unwrap();
        assert!(
            h.last_used_us(row.id).await.unwrap() >= first,
            "stamped again after a minute"
        );

        assert_eq!(h.repo.token_lookup(&[8; 32]).await.unwrap(), None);
        h.repo
            .revoke_token(&audit(), h.provider, row.id)
            .await
            .unwrap();
        let revoked = h.repo.token_lookup(&[7; 32]).await.unwrap().unwrap();
        assert!(revoked.revoked);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn concurrent_deactivations_stop_at_the_guard_threshold() {
    bounded(async {
        let h = harness("scim_repo_guard").await;
        let ctx = h.ctx(5);
        let mut users = Vec::new();
        for i in 0..12 {
            let new = NewScimUser {
                id: UserId::new(Ulid::new()),
                identity: UserIdentityId::new(Ulid::new()),
                user: ScimUser {
                    user_name: format!("u{i}@example.test"),
                    external_id: None,
                    display_name: None,
                    active: true,
                },
            };
            h.repo
                .create_user(&audit(), &ctx, &new, &limit(LimitPoint::ScimProvision))
                .await
                .unwrap();
            users.push(new.id);
        }

        let now = Timestamp::now();
        let results = join_all(users.iter().map(|user| {
            let (repo, ctx) = (&h.repo, &ctx);
            async move {
                let guard = GuardRequest {
                    now,
                    alert: EventId::new(Ulid::new()),
                };
                repo.deactivate_user(&audit(), ctx, *user, &limit(LimitPoint::ScimReactivate), &guard)
                    .await
            }
        }))
        .await;
        let passed = results.iter().filter(|r| r.is_ok()).count();
        let tripped = results
            .iter()
            .filter(|r| matches!(r, Err(ScimRepoError::GuardTripped { retry_after_s }) if *retry_after_s > 0))
            .count();
        assert_eq!((passed, tripped), (5, 7), "{results:?}");

        let deactivated = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM users WHERE status = 'scim_deactivated'"#
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(deactivated, 5);
        let alerts = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox
                WHERE kind = 'identity' AND metadata->>'alert_type' = 'scim_change_guard_tripped'"#
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(alerts, 1, "one alert per provider and hour");
        let state = h.repo.guard_state(h.provider, &ctx.guard, now).await.unwrap();
        assert_eq!(state.in_window, 5);
        assert!(state.tripped_at.is_some());
        h.close().await;
    })
    .await;
}

struct Fixture {
    users: Vec<UserId>,
    group: ScimGroupId,
}

async fn fixture(h: &Harness, ctx: &ScimContext) -> Fixture {
    let mut users = Vec::new();
    for i in 0..2 {
        let new = NewScimUser {
            id: UserId::new(Ulid::new()),
            identity: UserIdentityId::new(Ulid::new()),
            user: ScimUser {
                user_name: format!("o{i}@example.test"),
                external_id: None,
                display_name: None,
                active: true,
            },
        };
        h.repo
            .create_user(&audit(), ctx, &new, &limit(LimitPoint::ScimProvision))
            .await
            .unwrap();
        users.push(new.id);
    }
    users.sort();
    let new = NewScimGroup {
        id: ScimGroupId::new(Ulid::new()),
        team: TeamId::new(Ulid::new()),
        group: ScimGroup {
            display_name: "ordered".to_owned(),
            external_id: None,
            members: users.iter().copied().collect(),
        },
    };
    let group = h
        .repo
        .create_group(&audit(), ctx, &new, &limit(LimitPoint::CreateTeamScim))
        .await
        .unwrap()
        .id;
    Fixture { users, group }
}

async fn wait_for_lock_waiters(pool: &PgPool, expected: i64) {
    for _ in 0..400 {
        let waiting = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM pg_stat_activity
                WHERE datname = current_database() AND wait_event_type = 'Lock'"#
        )
        .fetch_one(pool)
        .await
        .unwrap();
        if waiting >= expected {
            return;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("the writers never blocked on a lock");
}

/// Whether the rows can be locked right now: `(users, group)`.
async fn free(h: &Harness, users: &[UserId], group: ScimGroupId) -> (bool, bool) {
    let ids: Vec<_> = users.iter().map(|u| to_uuid(u.ulid())).collect();
    let mut tx = h.pool.begin().await.unwrap();
    let users_free = sqlx::query_scalar!(
        "SELECT id FROM users WHERE id = ANY($1) ORDER BY id FOR UPDATE NOWAIT",
        &ids
    )
    .fetch_all(&mut *tx)
    .await
    .is_ok();
    drop(tx);
    let mut tx = h.pool.begin().await.unwrap();
    let group_free = sqlx::query_scalar!(
        "SELECT id FROM scim_groups WHERE id = $1 FOR UPDATE NOWAIT",
        to_uuid(group.ulid())
    )
    .fetch_all(&mut *tx)
    .await
    .is_ok();
    (users_free, group_free)
}

async fn hold_guard(h: &Harness) -> sqlx::Transaction<'static, sqlx::Postgres> {
    sqlx::query!(
        "INSERT INTO scim_change_guard (provider_id) VALUES ($1) ON CONFLICT DO NOTHING",
        to_uuid(h.provider.ulid())
    )
    .execute(&h.pool)
    .await
    .unwrap();
    let mut tx = h.pool.begin().await.unwrap();
    sqlx::query_scalar!(
        "SELECT provider_id FROM scim_change_guard WHERE provider_id = $1 FOR UPDATE",
        to_uuid(h.provider.ulid())
    )
    .fetch_one(&mut *tx)
    .await
    .unwrap();
    tx
}

#[tokio::test]
async fn writes_wait_for_the_guard_before_taking_user_or_group_locks() {
    bounded(async {
        let h = harness_with("scim_repo_guard_first", 4).await;
        let ctx = h.ctx(100);
        let fx = fixture(&h, &ctx).await;
        let holder = hold_guard(&h).await;
        let request = || GuardRequest {
            now: Timestamp::now(),
            alert: EventId::new(Ulid::new()),
        };

        let deactivate = {
            let (repo, ctx, user, request) = (h.repo.clone(), ctx.clone(), fx.users[0], request());
            tokio::spawn(async move {
                repo.deactivate_user(
                    &audit(),
                    &ctx,
                    user,
                    &limit(LimitPoint::ScimReactivate),
                    &request,
                )
                .await
            })
        };
        let update = {
            let (repo, ctx, group, request) = (h.repo.clone(), ctx.clone(), fx.group, request());
            let change = GroupChange {
                remove: std::iter::once(fx.users[1]).collect(),
                ..GroupChange::default()
            };
            tokio::spawn(async move {
                repo.update_group(&audit(), &ctx, group, &change, &request)
                    .await
                    .map(drop)
            })
        };
        wait_for_lock_waiters(&h.pool, 2).await;

        assert_eq!(
            free(&h, &fx.users, fx.group).await,
            (true, true),
            "both writers wait for the guard and hold no user or group lock yet"
        );
        holder.rollback().await.unwrap();
        deactivate.await.unwrap().unwrap();
        update.await.unwrap().unwrap();
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn group_writes_lock_their_users_in_id_order() {
    bounded(async {
        let h = harness_with("scim_repo_user_order", 4).await;
        let ctx = h.ctx(100);
        let fx = fixture(&h, &ctx).await;
        let (low, high) = (fx.users[0], fx.users[1]);
        let mut holder = h.pool.begin().await.unwrap();
        sqlx::query_scalar!(
            "SELECT id FROM users WHERE id = $1 FOR UPDATE",
            to_uuid(high.ulid())
        )
        .fetch_one(&mut *holder)
        .await
        .unwrap();
        let update = {
            let (repo, ctx, group) = (h.repo.clone(), ctx.clone(), fx.group);
            let change = GroupChange {
                remove: fx.users.iter().copied().collect(),
                ..GroupChange::default()
            };
            let request = GuardRequest {
                now: Timestamp::now(),
                alert: EventId::new(Ulid::new()),
            };
            tokio::spawn(async move {
                repo.update_group(&audit(), &ctx, group, &change, &request)
                    .await
                    .map(drop)
            })
        };
        wait_for_lock_waiters(&h.pool, 1).await;

        assert_eq!(
            free(&h, &[low], fx.group).await,
            (false, false),
            "the lower user and the group are locked while the writer waits for the higher user"
        );
        holder.rollback().await.unwrap();
        update.await.unwrap().unwrap();
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn merge_takes_guard_and_group_locks_before_the_users() {
    bounded(async {
        let h = harness_with("scim_repo_merge_order", 4).await;
        let ctx = h.ctx(100);
        let fx = fixture(&h, &ctx).await;
        let holder = hold_guard(&h).await;
        let merge = {
            let repo = PgUserIdentityRepo::new(&h.pools);
            let req = MergeRequest {
                from: fx.users[0],
                into: fx.users[1],
                org: None,
                limits: None,
                source_audit: EventId::new(Ulid::new()),
                foreign_links_allowed: true,
            };
            tokio::spawn(async move { repo.merge(&audit(), &req).await })
        };
        wait_for_lock_waiters(&h.pool, 1).await;

        assert_eq!(
            free(&h, &fx.users, fx.group).await,
            (true, true),
            "the merge waits for the guard before locking groups or users"
        );
        holder.rollback().await.unwrap();
        merge.await.unwrap().unwrap();
        h.close().await;
    })
    .await;
}
