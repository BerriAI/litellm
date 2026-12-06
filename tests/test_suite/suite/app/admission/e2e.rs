//! The call-shape admission pipeline end to end on real PostgreSQL and Redis (plan Task 21;
//! design §4.2 steps 1a, 3, 5, 6, 8, 10, §8.2, §8.18.1, §11 Redis/PG rows; D3, D9, D11, D32,
//! D34): a key issued by the key use cases, authenticated by the authenticator, gated, admitted,
//! dispatched and settled by `AdmissionService`, with the Redis counters and the ledger read
//! back after each step.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use litellm_app::UlidGen;
use litellm_app::admin::keys::OwnerRef;
use litellm_app::admission::backlog::{BacklogBlocked, BacklogConfig, BacklogGuard};
use litellm_app::admission::degrade::LocalLimiter;
use litellm_app::admission::{
    AdmissionConfig, AdmissionFailure, AdmissionParts, AdmissionService, AdmissionShape, CallPlan,
    PlannedOp, SettleError, SettleRetry, ToolCallPlan,
};
use litellm_app::auth::{AuthConfig, KeyAdmission, Principal};
use litellm_app::end_users::EndUserCache;
use litellm_app::license::RuntimeGate;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::scopes::AllowedModels;
use litellm_domain::authz::{AuthMethod, Caller, KeyScope};
use litellm_domain::billing::{
    AttachedRole, BillingEvent, ChargePolicy, OperationRole, SettlementBasis, SettlementContract,
    Slot, UsageOrigin,
};
use litellm_domain::cost::apply::CostBreakdown;
use litellm_domain::cost::bound::{PRICE_MISSING, PRICE_REQUIRED, Unboundable, UpperBound};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::error::DomainError;
use litellm_domain::ids::{
    CatalogVersionId, DeploymentId, GuardrailId, InstanceId, McpServerId, McpToolId, ModelGroupId,
    OperationId, OrgId, RequestId, ResponseId,
};
use litellm_domain::limits::{
    Budget, BudgetPeriod, Enforce, LimitPolicy, LimitScope, RATE_LIMIT_MAX, RateLimits, ScopeKind,
};
use litellm_domain::money::Money;
use litellm_domain::ratelimit::InputTokens;
use litellm_domain::resource::ResourceRef;
use litellm_domain::responses::ResponseProtocol;
use litellm_domain::state::response::ResponseState;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_infra_postgres::billing::{BillingConfig, PgBillingRepo};
use litellm_infra_postgres::end_users::PgEndUserRepo;
use litellm_infra_postgres::ids::{from_uuid, to_uuid};
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_infra_postgres::revision::bump;
use litellm_infra_redis::limiter::keys::ScopeKeys;
use litellm_infra_redis::{
    KeySpace, RedisClient, RedisConfig, RedisLimiter, RedisMode, RedisStatus,
};
use litellm_ports::billing::{
    AdmitEffect, BillingError, BillingRepo, OperationKey, SettleEffect, SettleItem, SettleOutcome,
};
use litellm_ports::config::ConfigScope;
use litellm_ports::keys::Issued;
use litellm_ports::limits::{ConcurrencyLimiter, LimitKind};
use litellm_ports::responses::{NewResponseRow, ResponseRecord, SealedBytes};
use litellm_ports::tenancy::LimitTarget;
use litellm_test_suite::env::TestEnv;
use litellm_test_suite::pg::{terminate_own_backends, test_pool_sizes};
use litellm_test_suite::redis::{TestRedis, kill_client, unlink_case_keys};
use litellm_test_suite::spans::SpanCapture;
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use super::super::auth::{Running, start};
use super::super::keys::{Fx, body, fixture, request};
use crate::infra_postgres::billing::{
    activate_embedded_catalog, counted, money, monthly, statement_counts,
};
use crate::support::license_kit::LicenseKit;
use crate::support::{LogBuf, bounded, capture_logs, logged_times, wait_for_lock_waiters};

/// Upper bound of one test operation.
const BOUND: &str = "0.05";
/// The configuration deadline of the test authenticator (`AuthConfig::default`).
const DEADLINE: Duration = Duration::from_secs(120);

pub(in crate::app) type Service = AdmissionService<
    PgBillingRepo,
    RedisLimiter,
    PgEndUserRepo,
    super::super::keys::TestClock,
    UlidGen,
>;

/// Which Redis the admission limiter talks to.
#[derive(Clone)]
pub(crate) enum RedisChoice {
    /// The shared test server under the case prefix.
    Case,
    /// A closed port: every limiter call fails `Unavailable`.
    Unreachable,
    /// Redis Cluster seed nodes (the live failover case).
    Cluster(Vec<String>),
}

/// What one stack is configured with before the reloader starts.
#[derive(Clone)]
pub(crate) struct Setup {
    pub(crate) team_policy: Option<LimitPolicy>,
    pub(crate) key_policy: Option<LimitPolicy>,
    pub(crate) key_models: Vec<String>,
    pub(crate) admission: &'static str,
    /// `(tpm, ptu_count)` of each deployment of the group; the first is the plan's.
    pub(crate) deployments: Vec<(Option<i64>, Option<i32>)>,
    pub(crate) ptu_share: Option<Decimal>,
    pub(crate) end_user_cap: i32,
    pub(crate) auto_create: bool,
    pub(crate) end_user_default: Option<LimitPolicy>,
    pub(crate) permit_ttl: Duration,
    pub(crate) lease_ttl: Duration,
    pub(crate) fail_open: bool,
    pub(crate) redis: RedisChoice,
    pub(crate) backlog_org_threshold: u64,
    pub(crate) key_allowed_tags: Vec<String>,
    pub(crate) key_default_tags: Vec<String>,
    /// The key's end-user sources (`None` = not configured).
    pub(crate) key_sources: Option<Vec<String>>,
    pub(crate) key_class: Option<String>,
    pub(crate) team_allowed_tags: Vec<String>,
    /// Tags of the organization: `(name, policy)`.
    pub(crate) tags: Vec<(String, Option<LimitPolicy>)>,
    /// Whether a license grants `priority_reservation` (a real signed license is imported).
    pub(crate) licensed: bool,
    pub(crate) mcp: McpSetup,
}

/// The limits of the one global MCP server every stack carries.
#[derive(Clone, Default)]
pub(crate) struct McpSetup {
    pub(crate) rpm: Option<i32>,
    pub(crate) max_concurrent: Option<i32>,
}

impl Default for Setup {
    fn default() -> Setup {
        Setup {
            team_policy: None,
            key_policy: None,
            key_models: Vec::new(),
            admission: "{}",
            deployments: vec![(None, None)],
            ptu_share: None,
            end_user_cap: 100,
            auto_create: true,
            end_user_default: None,
            permit_ttl: Duration::from_secs(30),
            lease_ttl: Duration::from_secs(600),
            fail_open: false,
            redis: RedisChoice::Case,
            backlog_org_threshold: 100,
            key_allowed_tags: Vec::new(),
            key_default_tags: Vec::new(),
            key_sources: None,
            key_class: None,
            team_allowed_tags: Vec::new(),
            tags: Vec::new(),
            licensed: true,
            mcp: McpSetup::default(),
        }
    }
}

pub(crate) fn rates(rpm: Option<u64>, tpm: Option<u64>, conc: Option<u32>) -> RateLimits {
    RateLimits {
        rpm,
        tpm,
        max_concurrency: conc,
        ..RateLimits::default()
    }
}

pub(crate) fn policy(budget: Option<Budget>, rate: Option<RateLimits>) -> LimitPolicy {
    LimitPolicy {
        budget,
        rate,
        ..LimitPolicy::default()
    }
}

/// A client of the shared Redis whose health ping never fires during a case: a killed connection
/// is found only by the next command sent on it.
async fn case_client(t: &TestRedis) -> RedisClient {
    let mut cfg = RedisConfig::new(RedisMode::Single {
        url: SecretValue::new(TestEnv::get().unwrap().redis_url.clone()),
    });
    cfg.key_prefix = t.prefix().to_owned();
    cfg.health_interval = Duration::from_secs(600);
    let client = RedisClient::connect_lazy(cfg);
    wait_up(&client).await;
    client
}

/// A client of a closed port: every limiter call over it fails `Unavailable`.
fn unreachable_client() -> RedisClient {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    RedisClient::connect_lazy(RedisConfig::new(RedisMode::Single {
        url: SecretValue::new(format!("redis://127.0.0.1:{port}")),
    }))
}

pub(in crate::app) async fn wait_up(client: &RedisClient) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while client.status() != RedisStatus::Up {
        assert!(Instant::now() < deadline, "redis did not come up");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Everything one admission case runs on.
pub(crate) struct Stack {
    pub(in crate::app) fx: Fx,
    pub(in crate::app) running: Running,
    pub(crate) redis: TestRedis,
    pub(in crate::app) client: RedisClient,
    pub(in crate::app) limiter: Arc<RedisLimiter>,
    pub(in crate::app) pools: PgPools,
    pub(in crate::app) app_name: String,
    pub(in crate::app) repo: PgBillingRepo,
    pub(in crate::app) end_users: Arc<EndUserCache<PgEndUserRepo>>,
    pub(in crate::app) backlog: BacklogGuard,
    pub(in crate::app) service: Service,
    pub(in crate::app) licensing: LicenseKit,
    pub(in crate::app) gate: Arc<dyn RuntimeGate>,
    pub(in crate::app) cfg: AdmissionConfig,
    pub(in crate::app) price: PriceVersion,
    pub(in crate::app) group: ModelGroupId,
    pub(in crate::app) deployment: DeploymentId,
    pub(in crate::app) server: McpServerId,
    pub(in crate::app) tool: McpToolId,
    pub(in crate::app) foreign_server: McpServerId,
    pub(in crate::app) disabled_server: McpServerId,
    pub(crate) key: Issued,
    pub(in crate::app) shutdown: CancellationToken,
}

impl Stack {
    pub(in crate::app) async fn open(case: &str, s: Setup) -> Stack {
        let fx = fixture(case).await;
        let catalog = activate_embedded_catalog(&fx.h.db).await;
        let price = PriceVersion {
            catalog: CatalogVersionId::new(from_uuid(catalog)),
            overrides: OverridesRevision(0),
        };
        let group = ModelGroupId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO model_groups (id, name, admission) VALUES ($1, $2, $3::text::jsonb)",
            to_uuid(group.ulid()),
            format!("e2e-group-{group}"),
            s.admission
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        let mut deployments = Vec::new();
        for (tpm, ptu) in &s.deployments {
            let id = Ulid::new();
            sqlx::query!(
                "INSERT INTO deployments (id, model_group_id, provider, endpoint, upstream_model, tpm, ptu_count)
                 VALUES ($1, $2, 'openai', '{\"kind\":\"url\",\"base_url\":\"https://api.openai.com\"}'::jsonb, 'gpt-4o',
                         $3, $4)",
                to_uuid(id),
                to_uuid(group.ulid()),
                *tpm,
                *ptu
            )
            .execute(&fx.h.pool)
            .await
            .unwrap();
            deployments.push(DeploymentId::new(id));
        }
        sqlx::query!(
            "UPDATE teams SET limit_policy = $2, ptu_share = $3, allowed_tags = $4,
                              version = version + 1
              WHERE id = $1",
            to_uuid(fx.team.ulid()),
            s.team_policy
                .as_ref()
                .map(|p| serde_json::to_value(p).unwrap()),
            s.ptu_share,
            &s.team_allowed_tags
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE organizations
                SET end_user_cap = $2, end_user_auto_create = $3, end_user_default_policy = $4,
                    version = version + 1
              WHERE id = $1",
            to_uuid(fx.org.ulid()),
            s.end_user_cap,
            s.auto_create,
            s.end_user_default
                .as_ref()
                .map(|p| serde_json::to_value(p).unwrap())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        for (name, policy) in &s.tags {
            sqlx::query!(
                "INSERT INTO tags (id, org_id, name, limit_policy) VALUES ($1, $2, $3, $4)",
                to_uuid(Ulid::new()),
                to_uuid(fx.org.ulid()),
                name,
                policy.as_ref().map(|p| serde_json::to_value(p).unwrap())
            )
            .execute(&fx.h.pool)
            .await
            .unwrap();
        }
        let server = McpServerId::new(Ulid::new());
        let tool = McpToolId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO mcp_servers (id, name, transport, url, auth, rpm, max_concurrent_requests)
             VALUES ($1, 'e2e_tools', 'http', 'https://mcp.example.test/rpc',
                     '{\"kind\":\"none\"}'::jsonb, $2, $3)",
            to_uuid(server.ulid()),
            s.mcp.rpm,
            s.mcp.max_concurrent
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        // The server states its default per-call price, free (user ruling 2026-12-06, ruling 108).
        sqlx::query!(
            "INSERT INTO mcp_tool_prices (server_id, tool_name, unit_price) VALUES ($1, '*', 0)",
            to_uuid(server.ulid())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO mcp_tools (id, server_id, tool_name) VALUES ($1, $2, 'echo')",
            to_uuid(tool.ulid()),
            to_uuid(server.ulid())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        let other_org = Ulid::new();
        sqlx::query!(
            "INSERT INTO organizations (id, name) VALUES ($1, 'e2e-other')",
            to_uuid(other_org)
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        let foreign_server = McpServerId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO mcp_servers (id, owner_org, name, transport, url, auth)
             VALUES ($1, $2, 'e2e_private', 'http', 'https://mcp.example.test/private',
                     '{\"kind\":\"none\"}'::jsonb)",
            to_uuid(foreign_server.ulid()),
            to_uuid(other_org)
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        let disabled_server = McpServerId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO mcp_servers (id, name, transport, url, auth, approval_status)
             VALUES ($1, 'e2e_disabled', 'http', 'https://mcp.example.test/off',
                     '{\"kind\":\"none\"}'::jsonb, 'disabled')",
            to_uuid(disabled_server.ulid())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        let mut key_request = request(fx.team, OwnerRef::User(fx.owner));
        key_request.scopes.insert(KeyScope::Mcp);
        let key = fx
            .keys
            .create(&fx.member, key_request, "k-1", &body("k-1"))
            .await
            .unwrap();
        sqlx::query!(
            "UPDATE api_keys SET limit_policy = $2, allowed_models = $3, allowed_tags = $4,
                                default_tags = $5, end_user_sources = $6, priority_class = $7
              WHERE id = $1",
            to_uuid(key.key.ulid()),
            s.key_policy
                .as_ref()
                .map(|p| serde_json::to_value(p).unwrap()),
            &s.key_models,
            &s.key_allowed_tags,
            &s.key_default_tags,
            s.key_sources.as_deref(),
            s.key_class.as_deref()
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        let running = start(&fx, case, AuthConfig::default()).await;
        let redis = TestRedis::new(case).unwrap();
        let client = match &s.redis {
            RedisChoice::Case => case_client(&redis).await,
            RedisChoice::Unreachable => unreachable_client(),
            RedisChoice::Cluster(urls) => {
                let mut cfg = RedisConfig::new(RedisMode::Cluster {
                    urls: urls.iter().cloned().map(SecretValue::new).collect(),
                });
                cfg.key_prefix = redis.prefix().to_owned();
                let client = RedisClient::connect_lazy(cfg);
                wait_up(&client).await;
                client
            }
        };
        let limiter = Arc::new(RedisLimiter::new(
            client.clone(),
            KeySpace::new(redis.prefix()),
            s.permit_ttl,
        ));
        let app_name = format!("litellm-test-admission-{}", Ulid::new());
        let pools = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(fx.h.db.url()),
            read_replica_url: None,
            sizes: PoolSizes {
                admission: 4,
                ..test_pool_sizes()
            },
            acquire_timeout: Duration::from_secs(30),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: app_name.clone(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let repo = PgBillingRepo::new(
            &pools,
            BillingConfig {
                lease_ttl: s.lease_ttl,
                accrual_lookback_days: 7,
            },
            Arc::new(UlidGen),
        );
        let shutdown = CancellationToken::new();
        let (backlog, refresh) = BacklogGuard::new(
            repo.clone(),
            BacklogConfig {
                org_deployment_threshold: s.backlog_org_threshold,
                platform_deployment_threshold: 1_000,
                refresh: Duration::from_millis(100),
            },
            shutdown.clone(),
        );
        tokio::spawn(refresh);
        let end_users = Arc::new(EndUserCache::new(
            PgEndUserRepo::new(&fx.h.pools, Arc::new(UlidGen)),
            Duration::from_secs(60),
            1_000,
        ));
        let cfg = AdmissionConfig {
            config_deadline: DEADLINE,
            fail_open: s.fail_open,
            per_scope_headers: true,
            maintenance: false,
        };
        let licensing = LicenseKit::new(&fx.h.pools, &fx.h.pool, fx.h.root.clone());
        if s.licensed {
            licensing.grant(&["priority_reservation"]).await;
        }
        let gate = licensing.runtime_gate();
        Stack {
            service: service_over(
                &repo, &limiter, &end_users, &backlog, &running, &fx, &gate, cfg,
            ),
            licensing,
            gate,
            fx,
            running,
            redis,
            client,
            limiter,
            pools,
            app_name,
            repo,
            end_users,
            backlog,
            cfg,
            price,
            group,
            deployment: deployments[0],
            server,
            tool,
            foreign_server,
            disabled_server,
            key,
            shutdown,
        }
    }

    /// Another service over the same parts with `cfg`.
    pub(in crate::app) fn service_with(&self, cfg: AdmissionConfig) -> Service {
        service_over(
            &self.repo,
            &self.limiter,
            &self.end_users,
            &self.backlog,
            &self.running,
            &self.fx,
            &self.gate,
            cfg,
        )
    }

    /// A ledger whose pools give up acquiring after one second, so a closed database shows within
    /// the case.
    pub(in crate::app) async fn quick_repo(&self) -> (PgPools, PgBillingRepo) {
        let quick = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(self.fx.h.db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(1),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: self.app_name.clone(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let repo = PgBillingRepo::new(
            &quick,
            BillingConfig {
                lease_ttl: Duration::from_secs(600),
                accrual_lookback_days: 7,
            },
            Arc::new(UlidGen),
        );
        (quick, repo)
    }

    /// Another service over `repo`.
    pub(in crate::app) fn service_on(&self, repo: &PgBillingRepo) -> Service {
        service_over(
            repo,
            &self.limiter,
            &self.end_users,
            &self.backlog,
            &self.running,
            &self.fx,
            &self.gate,
            self.cfg,
        )
    }

    /// Another service over `repo` whose limiter talks to a closed port (Redis gone for this
    /// instance only), with `fail_open`.
    pub(in crate::app) fn service_without_redis(
        &self,
        repo: &PgBillingRepo,
        fail_open: bool,
    ) -> Service {
        let limiter = Arc::new(RedisLimiter::new(
            unreachable_client(),
            KeySpace::new(self.redis.prefix()),
            self.limiter.permit_ttl(),
        ));
        service_over(
            repo,
            &limiter,
            &self.end_users,
            &self.backlog,
            &self.running,
            &self.fx,
            &self.gate,
            AdmissionConfig {
                fail_open,
                ..self.cfg
            },
        )
    }

    pub(crate) async fn principal(&self) -> Arc<Principal> {
        self.running.auth(&self.key.secret).await.unwrap()
    }

    pub(in crate::app) fn org(&self) -> OrgId {
        self.fx.org
    }

    pub(in crate::app) fn key_scope(&self) -> LimitScope {
        LimitScope::owner(ScopeKind::Key, self.key.key.to_string())
    }

    pub(crate) fn team_scope(&self) -> LimitScope {
        LimitScope::owner(ScopeKind::Team, self.fx.team.to_string())
    }

    pub(in crate::app) fn op(
        &self,
        request: RequestId,
        part: u32,
        slot: u16,
        bound: &str,
    ) -> PlannedOp {
        PlannedOp {
            priced_at: jiff::Timestamp::UNIX_EPOCH,
            key: OperationKey {
                request_id: request,
                attempt_index: 0,
                part_index: part,
                slot: Slot(slot),
            },
            role: OperationRole::Primary,
            parent: None,
            origin: UsageOrigin::User,
            resource: ResourceRef::ModelGroup(self.group),
            contract: SettlementContract::Metered,
            charge: ChargePolicy::Billable,
            bound: UpperBound {
                amount: money(bound),
                units: BTreeMap::new(),
                price_version: self.price,
            },
        }
    }

    /// A one-operation call of a new request: 1000 input tokens, 200 output tokens, `n = 1`.
    pub(in crate::app) fn plan(&self, user: Option<&str>) -> CallPlan {
        self.plan_tokens(user, 1_000, 200)
    }

    pub(in crate::app) fn plan_tokens(
        &self,
        user: Option<&str>,
        input: u64,
        output: u64,
    ) -> CallPlan {
        let request = RequestId::from_ulid(Ulid::new());
        CallPlan {
            admit_effects: Vec::new(),
            served_group: self.group,
            deployment: Some(self.deployment),
            provider: Some("openai".to_owned()),
            captured_model: None,
            tags: Vec::new(),
            requested_class: None,
            end_user: RequestIdentities {
                header: None,
                body_user: user.map(str::to_owned),
                anthropic_user_id: None,
                safety_identifier: None,
            },
            input: InputTokens {
                uncached: input,
                cache_read: 0,
            },
            max_output: output,
            unboundable: None,
            n: 1,
            ops: vec![self.op(request, 0, 0, BOUND)],
        }
    }

    pub(in crate::app) fn server_scope(&self) -> LimitScope {
        LimitScope::owner(ScopeKind::McpServer, self.server.to_string())
    }

    /// A call of the stack's tool: priced at `price` with one price-contract operation bounded by
    /// it, or free (an explicit 0.0, §8.10.16) with none.
    pub(in crate::app) fn tool_plan(&self, price: Option<&str>) -> ToolCallPlan {
        ToolCallPlan {
            server: self.server,
            tool: self.tool,
            tags: Vec::new(),
            end_user: RequestIdentities {
                header: None,
                body_user: None,
                anthropic_user_id: None,
                safety_identifier: None,
            },
            price: price.map_or(Money::ZERO, money),
            ops: price.map(|price| self.tool_op(price)).into_iter().collect(),
        }
    }

    /// The price-contract operation of a new request on the stack's tool, bounded by `bound`.
    pub(in crate::app) fn tool_op(&self, bound: &str) -> PlannedOp {
        PlannedOp {
            priced_at: jiff::Timestamp::UNIX_EPOCH,
            resource: ResourceRef::McpTool(self.tool),
            contract: SettlementContract::PriceContract,
            ..self.op(RequestId::from_ulid(Ulid::new()), 0, 0, bound)
        }
    }

    /// The settlement of a tool call's `op` at `total` on `event`.
    pub(in crate::app) fn tool_item(
        &self,
        op: OperationId,
        total: &str,
        event: BillingEvent,
    ) -> SettleItem {
        SettleItem {
            event,
            usage_detail: UsageDetail::Tool {
                mcp_server: self.server,
                tool: self.tool,
                calls: 1,
            },
            ..self.item(op, total)
        }
    }

    /// The settlement basis the ledger recorded for `op`.
    pub(in crate::app) async fn basis(&self, op: OperationId) -> Option<String> {
        sqlx::query_scalar!(
            "SELECT settlement_basis FROM spend_events WHERE operation_id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    /// An `Authoritative` settlement of `op` at `total` (zero metered usage: no contract overage).
    pub(in crate::app) fn item(&self, op: OperationId, total: &str) -> SettleItem {
        SettleItem {
            op,
            event: BillingEvent::Settle {
                basis: SettlementBasis::Authoritative,
            },
            usage_detail: UsageDetail::Llm {
                requested_group: self.group,
                served_group: self.group,
                deployment: self.deployment,
                provider: "openai".to_owned(),
                captured_model: None,
                usage: Usage::default(),
                cache_hit: false,
            },
            cost: CostBreakdown {
                total: money(total),
                lines: Vec::new(),
                price_missing: BTreeSet::new(),
                price_tier_fallback: BTreeSet::new(),
                price_version: self.price,
            },
            evidence: None,
            meta: Default::default(),
            free_quota: None,
            settle_at_reservation: None,
        }
    }

    fn keys(&self, scope: &LimitScope) -> ScopeKeys {
        ScopeKeys::new(&KeySpace::new(self.redis.prefix()), scope)
    }

    /// The current-window count of a windowed counter (`cur`; 0 when absent).
    async fn current(&self, key: &str) -> u64 {
        let mut conn = self.redis.connection().await.unwrap();
        let cur: Option<u64> = redis::cmd("HGET")
            .arg(key)
            .arg("cur")
            .query_async(&mut conn)
            .await
            .unwrap();
        cur.unwrap_or(0)
    }

    pub(in crate::app) async fn rpm(&self, scope: &LimitScope) -> u64 {
        self.current(&self.keys(scope).rpm).await
    }

    pub(in crate::app) async fn tpm(&self, scope: &LimitScope) -> u64 {
        self.current(&self.keys(scope).tpm).await
    }

    /// `(member, expiry ms)` of every permit of `scope`.
    pub(in crate::app) async fn permits(&self, scope: &LimitScope) -> Vec<(String, f64)> {
        let mut conn = self.redis.connection().await.unwrap();
        redis::cmd("ZRANGE")
            .arg(self.keys(scope).conc)
            .arg(0)
            .arg(-1)
            .arg("WITHSCORES")
            .query_async(&mut conn)
            .await
            .unwrap()
    }

    /// `(rpm, tpm, permits)` of `scope`.
    pub(in crate::app) async fn counters(&self, scope: &LimitScope) -> (u64, u64, usize) {
        (
            self.rpm(scope).await,
            self.tpm(scope).await,
            self.permits(scope).await.len(),
        )
    }

    /// Polls until `scope`'s counters equal `want` (the release after settlement is asynchronous).
    pub(in crate::app) async fn counters_become(
        &self,
        scope: &LimitScope,
        want: (u64, u64, usize),
    ) {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let now = self.counters(scope).await;
            if now == want {
                return;
            }
            assert!(Instant::now() < deadline, "{scope}: {now:?}, want {want:?}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    pub(crate) async fn operations(&self) -> i64 {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM billing_operations"#)
            .fetch_one(&self.fx.h.pool)
            .await
            .unwrap()
    }

    pub(crate) async fn in_state(&self, state: &str) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM billing_operations WHERE state = $1"#,
            state
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    pub(in crate::app) async fn state(&self, op: OperationId) -> String {
        sqlx::query_scalar!(
            "SELECT state FROM billing_operations WHERE id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    /// Recovery, as another instance, of every reserved or dispatched operation of `request`:
    /// their leases are set in the past and each claimed one is expired, until none is left (a
    /// renewal of the lease keeper in between makes an expiry miss; the next round retries).
    pub(in crate::app) async fn recover_request(&self, request: RequestId) {
        let other = InstanceId::new(Ulid::new());
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let open = sqlx::query_scalar!(
                "UPDATE billing_operations SET lease_until = clock_timestamp() - interval '1 hour'
                  WHERE request_id = $1 AND state IN ('reserved', 'dispatched') RETURNING id",
                to_uuid(request.ulid())
            )
            .fetch_all(&self.fx.h.pool)
            .await
            .unwrap();
            if open.is_empty() {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "recovery never took {request} over"
            );
            let claimed = self
                .repo
                .claim_expired(100, false, Duration::ZERO)
                .await
                .unwrap();
            for expired in claimed {
                if let Err(error) = self
                    .repo
                    .expire(expired.id, expired.generation, other)
                    .await
                {
                    tracing::debug!(%error, "expiry raced with a renewal");
                }
            }
        }
    }

    pub(in crate::app) async fn end_users(&self) -> (i64, i32, i64) {
        let rows = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM end_users WHERE org_id = $1"#,
            to_uuid(self.org().ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap();
        let used = sqlx::query_scalar!(
            "SELECT used FROM org_end_user_quota WHERE org_id = $1",
            to_uuid(self.org().ulid())
        )
        .fetch_optional(&self.fx.h.pool)
        .await
        .unwrap()
        .unwrap_or(0);
        let alerts = self.outbox("end_user_capacity").await;
        (rows, used, alerts)
    }

    pub(in crate::app) async fn outbox(&self, kind: &str) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox WHERE kind = $1"#,
            kind
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    /// Updates the organization's end-user settings, bumps its revision and waits until the
    /// snapshot carries the change.
    pub(in crate::app) async fn update_org(&mut self, cap: i32, auto_create: bool) {
        let mut tx = self.fx.h.pool.begin().await.unwrap();
        sqlx::query!(
            "UPDATE organizations SET end_user_cap = $2, end_user_auto_create = $3,
                    version = version + 1
              WHERE id = $1",
            to_uuid(self.org().ulid()),
            cap,
            auto_create
        )
        .execute(&mut *tx)
        .await
        .unwrap();
        bump(&mut tx, &ConfigScope::Org(self.org())).await.unwrap();
        tx.commit().await.unwrap();
        self.running.caught_up(&self.fx).await;
    }

    /// Lists `ids` as the organization's blocked end users, bumps its revision and waits until
    /// the snapshot carries the change.
    pub(in crate::app) async fn block_end_users(&mut self, ids: &[&str]) {
        let ids: Vec<String> = ids.iter().map(|id| (*id).to_owned()).collect();
        let mut tx = self.fx.h.pool.begin().await.unwrap();
        sqlx::query!(
            "UPDATE organizations SET blocked_end_users = $2, version = version + 1
              WHERE id = $1",
            to_uuid(self.org().ulid()),
            &ids
        )
        .execute(&mut *tx)
        .await
        .unwrap();
        bump(&mut tx, &ConfigScope::Org(self.org())).await.unwrap();
        tx.commit().await.unwrap();
        self.running.caught_up(&self.fx).await;
    }

    pub(in crate::app) async fn close(self) {
        self.shutdown.cancel();
        self.running.stop().await;
        self.pools.close().await.unwrap();
        drop(self.redis);
    }
}

#[allow(clippy::too_many_arguments)]
fn service_over(
    repo: &PgBillingRepo,
    limiter: &Arc<RedisLimiter>,
    end_users: &Arc<EndUserCache<PgEndUserRepo>>,
    backlog: &BacklogGuard,
    running: &Running,
    fx: &Fx,
    gate: &Arc<dyn RuntimeGate>,
    cfg: AdmissionConfig,
) -> Service {
    let (_, live) = watch::channel(1_u32);
    AdmissionService::new(
        AdmissionParts {
            repo: repo.clone(),
            instance: InstanceId::new(Ulid::new()),
            limiter: Arc::clone(limiter),
            local: Arc::new(LocalLimiter::new(live)),
            end_users: Arc::clone(end_users),
            backlog: backlog.clone(),
            snapshot: running.handle.clone(),
            clock: fx.clock.clone(),
            ids: UlidGen,
            gate: Arc::clone(gate),
        },
        cfg,
    )
}

/// A principal whose own facts were changed by `change` (a cached principal that has gone stale,
/// or one whose key lost a permission).
fn altered(p: &Principal, change: impl FnOnce(&mut Principal)) -> Principal {
    let mut p = p.clone();
    change(&mut p);
    p
}

pub(super) fn team_limits() -> LimitPolicy {
    policy(
        Some(monthly("10.00")),
        Some(rates(Some(100), Some(1_000_000), Some(5))),
    )
}

fn logged(logs: &LogBuf) -> String {
    logs.text()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn call_shape_happy_path() {
    bounded(async {
        let s = Stack::open(
            "adm_happy",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        let cap = SpanCapture::install();
        let p = s.principal().await;
        s.service.gate(&p, AdmissionShape::CALL).await.unwrap();
        assert_eq!(s.counters(&s.team_scope()).await, (0, 0, 0), "the gate writes nothing");
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let mut t = s.service.admit(&p, AdmissionShape::CALL, plan).await.unwrap();
        assert_eq!(s.counters(&s.team_scope()).await, (1, 1_200, 1));
        assert!(
            t.headers()
                .generic
                .contains(&("x-ratelimit-limit-requests".to_owned(), "100".to_owned())),
            "{:?}",
            t.headers()
        );
        s.service.dispatch(&mut t, &[key]).await.unwrap();
        let op = t.operation(&key).unwrap();
        assert_eq!(s.state(op).await, "dispatched");
        let settled = s
            .service
            .settle(t, vec![s.item(op, "0.01")], 700)
            .await
            .unwrap();
        assert!(matches!(
            settled.items[0].outcome,
            SettleOutcome::Applied { .. }
        ));
        assert_eq!(statement_counts(&cap, "billing.admit_txn"), vec![counted(5, 1)]);
        assert_eq!(
            statement_counts(&cap, "billing.dispatch_txn"),
            vec![counted(2, 0)]
        );
        assert_eq!(statement_counts(&cap, "billing.settle_txn"), vec![counted(5, 2)]);
        let pool = &s.fx.h.pool;
        let account = sqlx::query!(
            "SELECT settled, reserved FROM budget_accounts WHERE scope_kind = 'team' AND scope_id = $1",
            s.fx.team.to_string()
        )
        .fetch_all(pool)
        .await
        .unwrap();
        assert_eq!(account.len(), 1);
        assert_eq!(account[0].settled, Decimal::new(1, 2));
        assert_eq!(account[0].reserved, Decimal::ZERO);
        let events = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM spend_events WHERE operation_id = $1"#,
            to_uuid(op.ulid())
        )
        .fetch_one(pool)
        .await
        .unwrap();
        assert_eq!(events, 1);
        let rollup = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM spend_rollups
                WHERE scope_type = 'team' AND scope_id = $1 AND period_type = 'day'
                  AND cost = 0.01"#,
            s.fx.team.to_string()
        )
        .fetch_one(pool)
        .await
        .unwrap();
        assert_eq!(rollup, 1);
        assert_eq!(s.outbox("usage").await, 1);
        // Step 10: the permit is released and the token reservation settled to the actual count.
        s.counters_become(&s.team_scope(), (1, 700, 0)).await;
        s.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn budget_rejection_compensates_redis() {
    bounded(async {
        let s = Stack::open(
            "adm_budget",
            Setup {
                team_policy: Some(policy(
                    Some(monthly("0.01")),
                    Some(rates(Some(100), Some(1_000_000), Some(5))),
                )),
                key_policy: Some(policy(None, Some(rates(Some(100), None, Some(5))))),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let failure = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap_err();
        assert_eq!(
            failure,
            AdmissionFailure::BudgetExceeded {
                scope: s.team_scope()
            }
        );
        assert_eq!(
            failure.to_domain(),
            Some(DomainError::BudgetExceeded {
                scope: s.team_scope()
            })
        );
        assert!(!failure.unavailable(), "402, not 503");
        for scope in [s.key_scope(), s.team_scope()] {
            s.counters_become(&scope, (0, 0, 0)).await;
        }
        assert_eq!(s.operations().await, 0);
        s.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn failed_admission_releases_redis_permits() {
    bounded(async {
        let mut s = Stack::open(
            "adm_end_user_redis",
            Setup {
                team_policy: Some(policy(
                    None,
                    Some(rates(Some(100), Some(1_000_000), Some(5))),
                )),
                end_user_cap: 0,
                end_user_default: Some(policy(
                    Some(Budget {
                        hard_limit: Some(money("0")),
                        soft_limit: None,
                        period: BudgetPeriod::Month,
                    }),
                    Some(rates(Some(100), None, Some(5))),
                )),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        // The cap is hit before any Redis step: nothing was counted anywhere.
        let failure = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(Some("u-1")))
            .await
            .unwrap_err();
        assert_eq!(failure, AdmissionFailure::EndUserCapacityExceeded);
        assert_eq!(
            failure.to_domain(),
            Some(DomainError::EndUserCapacityExceeded)
        );
        assert_eq!(s.counters(&s.team_scope()).await, (0, 0, 0));
        // With room, the end user is created; its hard-0 budget rejects in PG after Redis
        // admitted every scope: the permits are released and the counts rolled back.
        s.update_org(10, true).await;
        let failure = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(Some("u-1")))
            .await
            .unwrap_err();
        let AdmissionFailure::BudgetExceeded { scope } = failure else {
            panic!("{failure:?}");
        };
        assert_eq!(scope.kind, ScopeKind::EndUser);
        s.counters_become(&s.team_scope(), (0, 0, 0)).await;
        s.counters_become(&scope, (0, 0, 0)).await;
        assert_eq!(s.operations().await, 0);
        s.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn persistence_unavailable_never_dispatches() {
    bounded(async {
        let s = Stack::open(
            "adm_pg_down",
            Setup {
                team_policy: Some(policy(None, Some(rates(Some(10_000), None, Some(100))))),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let stop = CancellationToken::new();
        // Every 50 ms, the admission pool's own backends (and nothing else) are terminated.
        let killer = async {
            while !stop.is_cancelled() {
                terminate_own_backends(&s.fx.h.db, &s.app_name)
                    .await
                    .unwrap();
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        };
        let admits = async {
            let mut unavailable = 0;
            let started = Instant::now();
            while started.elapsed() < Duration::from_secs(2) {
                match s
                    .service
                    .admit(&p, AdmissionShape::CALL, s.plan(None))
                    .await
                {
                    Ok(t) => s.service.abandon(t).await,
                    Err(AdmissionFailure::PersistenceUnavailable) => unavailable += 1,
                    Err(other) => panic!("{other:?}"),
                }
            }
            stop.cancel();
            unavailable
        };
        let ((), unavailable) = tokio::join!(killer, admits);
        assert!(unavailable > 0, "no admission met the outage");
        assert_eq!(s.in_state("dispatched").await, 0);
        s.counters_become(&s.team_scope(), (0, 0, 0)).await;
        s.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn redis_flush_does_not_change_financial_truth() {
    bounded(async {
        let s = Stack::open(
            "adm_flush",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let mut t = s.service.admit(&p, AdmissionShape::CALL, plan).await.unwrap();
        s.service.dispatch(&mut t, &[key]).await.unwrap();
        let op = t.operation(&key).unwrap();
        assert!(unlink_case_keys(&s.redis).await.unwrap() > 0);
        s.service
            .settle(t, vec![s.item(op, "0.02")], 900)
            .await
            .unwrap();
        assert_eq!(s.state(op).await, "settled");
        let account = sqlx::query!(
            "SELECT settled, reserved FROM budget_accounts WHERE scope_kind = 'team' AND scope_id = $1",
            s.fx.team.to_string()
        )
        .fetch_one(&s.fx.h.pool)
        .await
        .unwrap();
        assert_eq!((account.settled, account.reserved), (Decimal::new(2, 2), Decimal::ZERO));
        s.counters_become(&s.team_scope(), (0, 0, 0)).await;
        // New requests count from zero.
        let next = s.service.admit(&p, AdmissionShape::CALL, s.plan(None)).await.unwrap();
        assert_eq!(s.rpm(&s.team_scope()).await, 1);
        s.service.abandon(next).await;
        s.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn long_stream_survives_redis_connection_loss() {
    bounded(async {
        let s = Stack::open(
            "adm_long_stream",
            Setup {
                team_policy: Some(policy(None, Some(rates(None, None, Some(5))))),
                permit_ttl: Duration::from_secs(3),
                ..Setup::default()
            },
        )
        .await;
        let (logs, _guard) = capture_logs();
        let p = s.principal().await;
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let mut stream = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        s.service.dispatch(&mut stream, &[key]).await.unwrap();
        // Renewals run every TTL / 3 = 1 s after dispatch.
        let started = tokio::time::Instant::now();
        tokio::time::sleep_until(started + Duration::from_millis(1_500)).await;
        // The connection drops: a new request is refused (concurrency is fail-closed)...
        kill_client(&s.redis, s.client.connection_id().await.unwrap())
            .await
            .unwrap();
        let refused = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap_err();
        assert_eq!(refused, AdmissionFailure::ConcurrencyUnavailable);
        assert!(refused.unavailable());
        wait_up(&s.client).await;
        // ...and a renewal meets a dropped connection: logged, the stream goes on.
        tokio::time::sleep_until(started + Duration::from_millis(2_500)).await;
        kill_client(&s.redis, s.client.connection_id().await.unwrap())
            .await
            .unwrap();
        tokio::time::sleep_until(started + Duration::from_millis(6_000)).await;
        assert!(
            logged(&logs).contains("concurrency_renew_failed"),
            "{}",
            logged(&logs)
        );
        // The permit outlived its TTL from the last renewal before the drop: renewal resumed.
        let permits = s.permits(&s.team_scope()).await;
        assert_eq!(permits.len(), 1, "{permits:?}");
        let now_ms = jiff::Timestamp::now().as_millisecond() as f64;
        assert!(permits[0].1 > now_ms, "{permits:?}");
        let op = stream.operation(&key).unwrap();
        s.service
            .settle(stream, vec![s.item(op, "0.01")], 1_000)
            .await
            .unwrap();
        assert_eq!(s.state(op).await, "settled");
        let deadline = Instant::now() + Duration::from_secs(5);
        while !s.permits(&s.team_scope()).await.is_empty() {
            assert!(Instant::now() < deadline, "permit not released");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        s.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn count_tokens_counts_rpm_only() {
    bounded(async {
        let s = Stack::open(
            "adm_count_tokens",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        s.service
            .gate(&p, AdmissionShape::COUNT_TOKENS)
            .await
            .unwrap();
        let t = s
            .service
            .admit(&p, AdmissionShape::COUNT_TOKENS, s.plan(None))
            .await
            .unwrap();
        assert_eq!(s.counters(&s.team_scope()).await, (1, 0, 0));
        assert_eq!(s.operations().await, 0);
        let settled = s.service.settle(t, Vec::new(), 1_200).await.unwrap();
        assert!(settled.items.is_empty());
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(s.counters(&s.team_scope()).await, (1, 0, 0));
        assert_eq!(s.operations().await, 0);
        s.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn attached_and_fan_out_ops_share_transactions() {
    bounded(async {
        let s = Stack::open(
            "adm_fan_out",
            Setup {
                team_policy: Some(policy(Some(monthly("1000.00")), None)),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let mut plan = s.plan(None);
        let main = plan.ops[0].key;
        let request = main.request_id;
        let attached = |slot: u16, role: AttachedRole, resource: ResourceRef| PlannedOp {
            priced_at: jiff::Timestamp::UNIX_EPOCH,
            role: OperationRole::Attached(role),
            parent: Some(main),
            resource,
            ..s.op(request, 0, slot, "0.0001")
        };
        plan.ops.push(attached(
            1,
            AttachedRole::GuardrailPre,
            ResourceRef::Guardrail(GuardrailId::new(Ulid::new())),
        ));
        plan.ops.push(attached(
            2,
            AttachedRole::RouterEmbedding,
            ResourceRef::ModelGroup(s.group),
        ));
        for part in 1..=2048 {
            plan.ops.push(s.op(request, part, 0, "0.0001"));
        }
        let keys: Vec<OperationKey> = plan.ops.iter().map(|op| op.key).collect();
        let cap = SpanCapture::install();
        let mut t = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        s.service.dispatch(&mut t, &keys).await.unwrap();
        let items: Vec<SettleItem> = keys
            .iter()
            .map(|key| s.item(t.operation(key).unwrap(), "0.0001"))
            .collect();
        let main_op = t.operation(&main).unwrap();
        s.service.settle(t, items, 0).await.unwrap();
        assert_eq!(
            statement_counts(&cap, "billing.admit_txn"),
            vec![counted(5, 1)]
        );
        assert_eq!(
            statement_counts(&cap, "billing.dispatch_txn"),
            vec![counted(2, 0)]
        );
        assert_eq!(
            statement_counts(&cap, "billing.settle_txn"),
            vec![counted(5, 2)]
        );
        let pool = &s.fx.h.pool;
        let events = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM spend_events"#)
            .fetch_one(pool)
            .await
            .unwrap();
        assert_eq!(events, 2_051);
        let children = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM spend_events
                WHERE attached_role IS NOT NULL AND parent_operation_id = $1"#,
            to_uuid(main_op.ulid())
        )
        .fetch_one(pool)
        .await
        .unwrap();
        assert_eq!(children, 2);
        s.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn model_not_allowed_and_blocked_are_rejected_before_redis() {
    bounded(async {
        let s = Stack::open(
            "adm_model_blocked",
            Setup {
                team_policy: Some(team_limits()),
                key_policy: Some(policy(None, Some(rates(Some(100), None, Some(5))))),
                key_models: vec!["no-such-group".to_owned()],
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let failure = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap_err();
        assert_eq!(failure, AdmissionFailure::ModelNotAllowed);
        let blocked = altered(&p, |p| {
            p.facts.key.as_mut().unwrap().allowed_models = AllowedModels::Inherit;
            p.facts.team.blocked = true;
        });
        let failure = s
            .service
            .admit(&blocked, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap_err();
        assert_eq!(failure, AdmissionFailure::Blocked(s.team_scope()));
        assert_eq!(failure.to_domain(), Some(DomainError::Forbidden));
        for scope in [s.key_scope(), s.team_scope()] {
            assert_eq!(s.counters(&scope).await, (0, 0, 0), "{scope}");
        }
        assert_eq!(s.operations().await, 0);
        s.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn rejected_principal_creates_no_end_user() {
    bounded(async {
        let s = Stack::open("adm_rejected_end_user", Setup::default()).await;
        let p = s.principal().await;
        let rejected = [
            (
                altered(&p, |p| p.facts.key.as_mut().unwrap().blocked = true),
                AdmissionFailure::Blocked(s.key_scope()),
            ),
            (
                altered(&p, |p| p.facts.key.as_mut().unwrap().expired = true),
                AdmissionFailure::Expired(s.key_scope()),
            ),
            (
                altered(&p, |p| {
                    p.facts.key.as_mut().unwrap().allowed_models =
                        AllowedModels::Only(BTreeSet::new());
                }),
                AdmissionFailure::ModelNotAllowed,
            ),
        ];
        for (principal, want) in rejected {
            let failure = s
                .service
                .admit(&principal, AdmissionShape::CALL, s.plan(Some("stranger")))
                .await
                .unwrap_err();
            assert_eq!(failure, want);
        }
        assert_eq!(s.end_users().await, (0, 0, 0));
        let t = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(Some("stranger")))
            .await
            .unwrap();
        assert_eq!(s.end_users().await, (1, 1, 0));
        s.service.abandon(t).await;
        s.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn backlog_blocked_is_503_before_pg() {
    bounded(async {
        let s = Stack::open(
            "adm_backlog",
            Setup {
                team_policy: Some(team_limits()),
                backlog_org_threshold: 0,
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        // One uncertain operation of the organization on the deployment crosses threshold 0.
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let mut t = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        s.service.dispatch(&mut t, &[key]).await.unwrap();
        let op = t.operation(&key).unwrap();
        let mut unknown = s.item(op, "0");
        unknown.event = BillingEvent::Settle {
            basis: SettlementBasis::Unknown,
        };
        s.service.settle(t, vec![unknown], 0).await.unwrap();
        assert_eq!(s.state(op).await, "uncertain");
        s.counters_become(&s.team_scope(), (1, 0, 0)).await;
        let deadline = Instant::now() + Duration::from_secs(10);
        let failure = loop {
            match s
                .service
                .admit(&p, AdmissionShape::CALL, s.plan(None))
                .await
            {
                Err(failure) => break failure,
                Ok(t) => {
                    s.service.abandon(t).await;
                    assert!(Instant::now() < deadline, "the backlog never blocked");
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            }
        };
        assert_eq!(
            failure,
            AdmissionFailure::BacklogBlocked(BacklogBlocked::Org)
        );
        assert!(failure.unavailable());
        assert_eq!(failure.to_domain(), None);
        assert_eq!(s.operations().await, 1 + s.in_state("cancelled").await);
        assert_eq!(
            s.counters(&s.team_scope()).await,
            (1, 0, 0),
            "nothing counted"
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while s.outbox("uncertain_backlog").await == 0 {
            assert!(Instant::now() < deadline, "no uncertain_backlog alert");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(s.outbox("uncertain_backlog").await, 1, "one per hour");
        s.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn ticket_drop_cleans_permits() {
    bounded(async {
        let s = Stack::open(
            "adm_ticket_drop",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        let (logs, _guard) = capture_logs();
        let p = s.principal().await;
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let t = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        let op = t.operation(&key).unwrap();
        assert_eq!(s.counters(&s.team_scope()).await, (1, 1_200, 1));
        drop(t);
        assert!(
            logged(&logs).contains("ticket_dropped_without_finish"),
            "{}",
            logged(&logs)
        );
        let started = Instant::now();
        s.counters_become(&s.team_scope(), (0, 0, 0)).await;
        assert!(started.elapsed() < Duration::from_secs(1));
        // No financial change: the reservation stays for recovery.
        assert_eq!(s.state(op).await, "reserved");
        s.close().await;
    })
    .await;
}

/// Task 19 carry: `authorize(Inference)` on the principal is a second layer behind the scope
/// check of `authenticate_key`.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn inference_scope_is_authorized_again() {
    bounded(async {
        let s = Stack::open(
            "adm_inference_scope",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let stripped = altered(&p, |p| {
            if let Caller::Key { scopes, .. } = &mut p.subject.caller {
                scopes.remove(&KeyScope::Inference);
            }
        });
        let gate = s
            .service
            .gate(&stripped, AdmissionShape::CALL)
            .await
            .unwrap_err();
        assert_eq!(gate, AdmissionFailure::Forbidden);
        let admit = s
            .service
            .admit(&stripped, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap_err();
        assert_eq!(admit, AdmissionFailure::Forbidden);
        assert_eq!(admit.to_domain(), Some(DomainError::Forbidden));
        assert_eq!(s.counters(&s.team_scope()).await, (0, 0, 0));
        s.close().await;
    })
    .await;
}

/// E-T20-1 through the pipeline: the cap, auto-creation disabled and a deleted organization
/// reach their own failures; none of them counts anything in Redis.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_end_user_on_the_organization_blocked_list_is_refused_at_admission() {
    bounded(async {
        let mut s = Stack::open(
            "adm_end_user_blocked_list",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        s.block_end_users(&["u-1"]).await;
        let failure = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(Some("u-1")))
            .await
            .unwrap_err();
        let AdmissionFailure::Blocked(scope) = failure else {
            panic!("{failure:?}");
        };
        assert_eq!(scope.kind, ScopeKind::EndUser);
        assert_eq!(s.counters(&s.team_scope()).await, (0, 0, 0));
        assert_eq!(s.operations().await, 0);
        s.service
            .admit(&p, AdmissionShape::CALL, s.plan(Some("u-2")))
            .await
            .unwrap();
        s.block_end_users(&[]).await;
        s.service
            .admit(&p, AdmissionShape::CALL, s.plan(Some("u-1")))
            .await
            .unwrap();
        s.close().await;
    })
    .await;
}

/// A.3.2 `blocked_user_list` [ENT] is core (§8.20.11, §8.17.4 table A): without any license the
/// organization's blocked list still refuses the listed end user at admission.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn without_a_license_an_end_user_on_the_blocked_list_is_still_refused_at_admission() {
    bounded(async {
        let mut s = Stack::open(
            "adm_end_user_blocked_unlicensed",
            Setup {
                team_policy: Some(team_limits()),
                licensed: false,
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        s.block_end_users(&["u-1"]).await;
        let failure = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(Some("u-1")))
            .await
            .unwrap_err();
        let AdmissionFailure::Blocked(scope) = failure else {
            panic!("{failure:?}");
        };
        assert_eq!(scope.kind, ScopeKind::EndUser);
        assert_eq!(s.operations().await, 0);
        s.service
            .admit(&p, AdmissionShape::CALL, s.plan(Some("u-2")))
            .await
            .unwrap();
        s.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn end_user_failures_map_explicitly_through_admission() {
    bounded(async {
        let mut s = Stack::open(
            "adm_end_user_errors",
            Setup {
                team_policy: Some(team_limits()),
                end_user_cap: 0,
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let failure = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(Some("u-1")))
            .await
            .unwrap_err();
        assert_eq!(failure, AdmissionFailure::EndUserCapacityExceeded);
        s.update_org(10, false).await;
        let failure = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(Some("u-2")))
            .await
            .unwrap_err();
        assert_eq!(failure, AdmissionFailure::EndUserAutoCreateDisabled);
        assert_eq!(failure.to_domain(), Some(DomainError::Forbidden));
        s.update_org(10, true).await;
        // The organization is deleted after the snapshot was taken: no end user can be created.
        sqlx::query!(
            "UPDATE organizations SET deleted_at = now() WHERE id = $1",
            to_uuid(s.org().ulid())
        )
        .execute(&s.fx.h.pool)
        .await
        .unwrap();
        let failure = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(Some("u-3")))
            .await
            .unwrap_err();
        assert_eq!(failure, AdmissionFailure::Forbidden);
        assert_eq!(s.counters(&s.team_scope()).await, (0, 0, 0));
        assert_eq!(s.operations().await, 0);
        s.close().await;
    })
    .await;
}

/// D34: with Redis unreachable a `fail_open` limiter counts in this instance and alerts once
/// (WARN `ratelimit_degraded` + one `ops` outbox event per hour); `fail_closed` refuses; a
/// concurrency permit is refused either way.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn redis_outage_fails_closed_or_degrades_with_an_alert() {
    bounded(async {
        let s = Stack::open(
            "adm_redis_outage",
            Setup {
                key_policy: Some(policy(None, Some(rates(Some(2), None, None)))),
                redis: RedisChoice::Unreachable,
                ..Setup::default()
            },
        )
        .await;
        let (logs, _guard) = capture_logs();
        let p = s.principal().await;
        let with_permit = altered(&p, |p| {
            p.facts.team.policy = Some(policy(None, Some(rates(None, None, Some(5)))));
        });
        let closed = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap_err();
        assert_eq!(closed, AdmissionFailure::RateLimiterUnavailable);
        assert!(closed.unavailable());
        assert_eq!(
            s.service.gate(&p, AdmissionShape::CALL).await.unwrap_err(),
            AdmissionFailure::RateLimiterUnavailable
        );
        let open = s.service_with(AdmissionConfig {
            fail_open: true,
            ..s.cfg
        });
        let mut held = Vec::new();
        for _ in 0..2 {
            held.push(
                open.admit(&p, AdmissionShape::CALL, s.plan(None))
                    .await
                    .unwrap(),
            );
        }
        let third = open
            .admit(&p, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap_err();
        assert!(
            matches!(
                &third,
                AdmissionFailure::RateLimited(r) if r.kind == LimitKind::Requests
            ),
            "{third:?}"
        );
        for permit in [&s.service, &open] {
            assert_eq!(
                permit
                    .admit(&with_permit, AdmissionShape::CALL, s.plan(None))
                    .await
                    .unwrap_err(),
                AdmissionFailure::ConcurrencyUnavailable
            );
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while s.outbox("ops").await == 0 {
            assert!(Instant::now() < deadline, "no ops alert");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(s.outbox("ops").await, 1);
        let text = logged(&logs);
        assert_eq!(text.matches("ratelimit_degraded").count(), 1, "{text}");
        for t in held {
            open.abandon(t).await;
        }
        s.close().await;
    })
    .await;
}

/// Task 15/19 carry: the admission re-checks the team inside its first statement, so a request
/// that waited on a cascade's team lock never attaches an operation to the deleted team.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn admission_rechecks_team_liveness() {
    bounded(async {
        let s = Stack::open(
            "adm_team_liveness",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let mut cascade = s.fx.h.pool.begin().await.unwrap();
        sqlx::query!(
            "SELECT id FROM teams WHERE id = $1 FOR UPDATE",
            to_uuid(s.fx.team.ulid())
        )
        .fetch_one(&mut *cascade)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE teams SET deleted_at = now() WHERE id = $1",
            to_uuid(s.fx.team.ulid())
        )
        .execute(&mut *cascade)
        .await
        .unwrap();
        let cap = SpanCapture::install();
        let admit = s.service.admit(&p, AdmissionShape::CALL, s.plan(None));
        let commit = async {
            wait_for_lock_waiters(&s.fx.h.pool, 1).await;
            cascade.commit().await.unwrap();
        };
        let (result, ()) = tokio::join!(admit, commit);
        assert_eq!(
            result.unwrap_err(),
            AdmissionFailure::Blocked(s.team_scope())
        );
        assert_eq!(
            statement_counts(&cap, "billing.admit_txn"),
            vec![counted(2, 0)]
        );
        assert_eq!(s.operations().await, 0);
        s.counters_become(&s.team_scope(), (0, 0, 0)).await;
        s.close().await;
    })
    .await;
}

/// E-T9p-1 ②, R-7: a principal without a key (`key` and `facts.key` absent, an external caller)
/// is still held to its team's limits, at the gate precheck and at admission.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn keyless_principal_is_held_to_team_rate_limit() {
    bounded(async {
        let s = Stack::open("adm_keyless_team_rpm", Setup::default()).await;
        let p = s.principal().await;
        let keyless = altered(&p, |p| {
            p.key = None;
            p.facts.key = None;
            p.key_admission = KeyAdmission::default();
            p.via = AuthMethod::Jwt {
                provider: litellm_domain::ids::IdentityProviderId::new(ulid::Ulid::new()),
            };
            p.subject.caller = Caller::External {
                user: p.user,
                method: p.via,
                scopes: BTreeSet::from([KeyScope::Inference]),
            };
            p.facts.team.policy = Some(policy(None, Some(rates(Some(0), None, None))));
        });
        for shape in [AdmissionShape::CALL, AdmissionShape::COUNT_TOKENS] {
            let gate = s.service.gate(&keyless, shape).await.unwrap_err();
            let AdmissionFailure::RateLimited(r) = &gate else {
                panic!("{gate:?}");
            };
            assert_eq!((&r.scope, r.limit_is_zero), (&s.team_scope(), true));
        }
        let admit = s
            .service
            .admit(&keyless, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap_err();
        let AdmissionFailure::RateLimited(r) = &admit else {
            panic!("{admit:?}");
        };
        assert_eq!(r.scope, s.team_scope());
        assert_eq!(s.counters(&s.team_scope()).await, (0, 0, 0));
        assert_eq!(s.operations().await, 0);
        s.close().await;
    })
    .await;
}

/// E-T18-1: the 429 fields P3 writes (`limit_is_zero`, `retry_after`, `reset_at` = rejection
/// time + `retry_after`, the headers and the v3 message).
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn zero_limit_and_reset_at_are_reported() {
    bounded(async {
        let s = Stack::open("adm_rate_fields", Setup::default()).await;
        let p = s.principal().await;
        let zero = altered(&p, |p| {
            p.facts.key.as_mut().unwrap().policy =
                Some(policy(None, Some(rates(Some(0), None, None))));
        });
        let failure = s
            .service
            .admit(&zero, AdmissionShape::COUNT_TOKENS, s.plan(None))
            .await
            .unwrap_err();
        let AdmissionFailure::RateLimited(r) = &failure else {
            panic!("{failure:?}");
        };
        assert_eq!(
            (&r.scope, r.kind, r.retry_after, r.reset_at, r.limit_is_zero),
            (&s.key_scope(), LimitKind::Requests, None, None, true)
        );
        assert_eq!(failure.code(), "limit_is_zero");
        let one = altered(&p, |p| {
            p.facts.key.as_mut().unwrap().policy =
                Some(policy(None, Some(rates(Some(1), None, None))));
        });
        let t = s
            .service
            .admit(&one, AdmissionShape::COUNT_TOKENS, s.plan(None))
            .await
            .unwrap();
        s.service.settle(t, Vec::new(), 0).await.unwrap();
        let failure = s
            .service
            .admit(&one, AdmissionShape::COUNT_TOKENS, s.plan(None))
            .await
            .unwrap_err();
        let AdmissionFailure::RateLimited(r) = &failure else {
            panic!("{failure:?}");
        };
        let (Some(retry_after), Some(reset_at), false) =
            (r.retry_after, r.reset_at, r.limit_is_zero)
        else {
            panic!("{failure:?}");
        };
        let (headers, message) = (&r.headers, &r.message);
        let now = litellm_ports::clock::Clock::now(&s.fx.clock);
        assert_eq!(
            reset_at,
            now.checked_add(jiff::SignedDuration::from_secs(
                i64::try_from(retry_after.secs).unwrap()
            ))
            .unwrap()
        );
        assert!(retry_after.secs >= 1);
        assert!(
            headers
                .generic
                .contains(&("x-ratelimit-limit-requests".to_owned(), "1".to_owned())),
            "{headers:?}"
        );
        assert!(
            message.starts_with("Rate limit exceeded for api_key"),
            "{message}"
        );
        assert!(
            matches!(failure.to_domain(), Some(DomainError::RateLimited { .. })),
            "{failure:?}"
        );
        s.close().await;
    })
    .await;
}

/// E-T18-1: the group and PTU capacities of the snapshot drive the PTU share (400) and the
/// priority share (D-P1) through `AdmissionService`.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn ptu_and_priority_shares_are_enforced_by_admission() {
    bounded(async {
        let s = Stack::open(
            "adm_shares",
            Setup {
                deployments: vec![(Some(600), Some(1)), (Some(400), Some(2))],
                ptu_share: Some(Decimal::new(25, 2)),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let failure = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan_tokens(None, 200, 100))
            .await
            .unwrap_err();
        let AdmissionFailure::PtuShareExceeded(refused) = failure else {
            panic!("{failure:?}");
        };
        assert_eq!((refused.estimate, refused.allowed), (300, 250));
        // Below the saturation threshold (50 %) one class may use the whole group; above it the
        // default class is held to its 25 % share.
        let mut held = Vec::new();
        for _ in 0..3 {
            held.push(
                s.service
                    .admit(&p, AdmissionShape::CALL, s.plan_tokens(None, 150, 50))
                    .await
                    .unwrap(),
            );
        }
        let failure = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan_tokens(None, 150, 50))
            .await
            .unwrap_err();
        assert!(
            matches!(
                &failure,
                AdmissionFailure::RateLimited(r) if r.kind == LimitKind::PriorityShare
            ),
            "{failure:?}"
        );
        for t in held {
            s.service.abandon(t).await;
        }
        s.close().await;
    })
    .await;
}

/// D-T3 through the service: the request's `max_tokens` clamped to the context capacity (N2),
/// else the group default, else the context capacity, else unboundable.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn output_cap_follows_the_d_t3_chain() {
    bounded(async {
        let s = Stack::open(
            "adm_output_cap",
            Setup {
                admission: "{\"default_max_output_tokens\": 300}",
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let cap = |max_tokens, context| s.service.max_output(&p, s.group, max_tokens, context);
        assert_eq!(cap(None, Some(4_096)), Ok(300));
        assert_eq!(cap(Some(10_000), Some(4_096)), Ok(4_096));
        assert_eq!(cap(Some(1_000), Some(4_096)), Ok(1_000));
        let other = ModelGroupId::new(Ulid::new());
        assert_eq!(
            s.service.max_output(&p, other, None, Some(2_048)),
            Ok(2_048)
        );
        let failure = s.service.max_output(&p, other, None, None).unwrap_err();
        assert!(
            matches!(failure, AdmissionFailure::Unboundable(_)),
            "{failure:?}"
        );
        assert_eq!(failure.to_domain(), Some(DomainError::Unboundable));
        s.close().await;
    })
    .await;
}

/// User ruling 28 of 2026-12-04: a call billed by a unit its deployment has no price for is
/// refused under every scope, with no hard budget at all; a call whose output alone is unbounded
/// is still admitted when no scope has a hard budget.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_missing_required_price_is_refused_without_a_hard_budget() {
    bounded(async {
        let s = Stack::open("adm_price_required", Setup::default()).await;
        let p = s.principal().await;
        let missing = Unboundable {
            unit: "input_requests",
            reason: PRICE_REQUIRED,
        };
        let mut plan = s.plan(None);
        plan.unboundable = Some(missing);
        let failure = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap_err();
        assert_eq!(failure, AdmissionFailure::Unboundable(missing));
        assert_eq!(failure.code(), "cost_unbounded");
        let mut plan = s.plan(None);
        plan.unboundable = Some(Unboundable {
            unit: "output_text",
            reason: "output_cap_not_enforced",
        });
        let admitted = s.service.admit(&p, AdmissionShape::CALL, plan).await;
        assert!(admitted.is_ok(), "no scope has a hard budget");
        drop(admitted);
        s.close().await;
    })
    .await;
}

/// User ruling 2026-12-06: a call billed by a unit with no price (`price_missing`) is refused at
/// admission under every scope: with no budget, with a soft budget only and with a hard budget.
/// Nothing is reserved, so it can never be settled at 0.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_missing_price_is_refused_under_no_soft_or_hard_budget() {
    let soft = Budget {
        hard_limit: None,
        soft_limit: Some(money("10.00")),
        period: BudgetPeriod::Month,
    };
    for (name, team_policy) in [
        ("adm_price_missing_none", None),
        ("adm_price_missing_soft", Some(policy(Some(soft), None))),
        ("adm_price_missing_hard", Some(team_limits())),
    ] {
        bounded(async move {
            let s = Stack::open(
                name,
                Setup {
                    team_policy,
                    ..Setup::default()
                },
            )
            .await;
            let p = s.principal().await;
            let missing = Unboundable {
                unit: "input_text_tokens",
                reason: PRICE_MISSING,
            };
            let mut plan = s.plan(None);
            plan.unboundable = Some(missing);
            let failure = s
                .service
                .admit(&p, AdmissionShape::CALL, plan)
                .await
                .unwrap_err();
            assert_eq!(failure, AdmissionFailure::Unboundable(missing), "{name}");
            assert_eq!(failure.code(), "cost_unbounded", "{name}");
            assert_eq!(s.operations().await, 0, "{name}");
            s.close().await;
        })
        .await;
    }
}

/// User ruling 2026-12-06: a call admitted on a zero reservation for a reason other than a missing
/// price (no hard budget) that then reports a meter with no price, or usage that could not all be
/// read, is never settled at that zero reservation: it becomes uncertain and waits for a manual
/// resolution. A fully priced report on a zero reservation still settles at its cost (here 0).
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_zero_reservation_never_settles_an_unpriced_meter_at_zero() {
    bounded(async {
        let s = Stack::open("adm_zero_reserved_unpriced", Setup::default()).await;
        let p = s.principal().await;
        for (case, unpriced, unreadable, expected) in [
            ("unpriced meter", true, false, "uncertain"),
            ("unreadable usage", false, true, "uncertain"),
            ("fully priced", false, false, "settled"),
        ] {
            let mut plan = s.plan(None);
            plan.unboundable = Some(Unboundable {
                unit: "output_text",
                reason: "output_cap_not_enforced",
            });
            plan.ops[0].bound.amount = Money::ZERO;
            let key = plan.ops[0].key;
            let mut ticket = s
                .service
                .admit(&p, AdmissionShape::CALL, plan)
                .await
                .unwrap();
            s.service.dispatch(&mut ticket, &[key]).await.unwrap();
            let op = ticket.operation(&key).unwrap();
            let mut item = s.item(op, "0");
            if unpriced {
                item.cost
                    .price_missing
                    .insert(litellm_domain::cost::meter::Meter::TEXT_INPUT);
            }
            if unreadable {
                item.settle_at_reservation =
                    Some(litellm_ports::billing::ReservationReason::UnreadableUsage);
            }
            s.service.settle(ticket, vec![item], 0).await.unwrap();
            assert_eq!(s.state(op).await, expected, "{case}");
        }
        s.close().await;
    })
    .await;
}

/// E-T11-1: once the lease keeper reports the lease lost, a reserved attached operation of the
/// request is never dispatched (fail closed, no dispatch transaction).
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn lost_lease_never_dispatches_reserved_attached_op() {
    bounded(async {
        let s = Stack::open(
            "adm_lease_lost",
            Setup {
                team_policy: Some(team_limits()),
                lease_ttl: Duration::from_secs(1),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let mut plan = s.plan(None);
        let main = plan.ops[0].key;
        let guard = PlannedOp {
            priced_at: jiff::Timestamp::UNIX_EPOCH,
            role: OperationRole::Attached(AttachedRole::GuardrailPost),
            parent: Some(main),
            resource: ResourceRef::Guardrail(GuardrailId::new(Ulid::new())),
            ..s.op(main.request_id, 0, 1, "0.001")
        };
        let guard_key = guard.key;
        plan.ops.push(guard);
        let mut t = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        s.service.dispatch(&mut t, &[main]).await.unwrap();
        // Recovery takes the request's operations over (their leases made to look expired).
        s.recover_request(main.request_id).await;
        let deadline = Instant::now() + Duration::from_secs(5);
        while !t.lease_lost() {
            assert!(
                Instant::now() < deadline,
                "the keeper never saw the lost lease"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let cap = SpanCapture::install();
        let failure = s.service.dispatch(&mut t, &[guard_key]).await.unwrap_err();
        assert_eq!(failure, AdmissionFailure::LeaseLost);
        assert!(failure.unavailable());
        assert!(statement_counts(&cap, "billing.dispatch_txn").is_empty());
        let guard_op = t.operation(&guard_key).unwrap();
        assert_eq!(s.state(guard_op).await, "cancelled");
        s.service.abandon(t).await;
        s.close().await;
    })
    .await;
}

/// `(tags)` of every billing operation, oldest first.
async fn op_tags(s: &Stack) -> Vec<Vec<String>> {
    sqlx::query_scalar!("SELECT tags FROM billing_operations ORDER BY created_at, id")
        .fetch_all(&s.fx.h.pool)
        .await
        .unwrap()
}

/// §6.1 tag trust (review M1): a requested tag counts only inside the key's or team's
/// `allowed_tags`, must be a registered tag of the organization, and `!tag` is exempt and never
/// charged; a refused tag writes nothing to Redis or PostgreSQL.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn request_tags_must_be_allowed_and_registered() {
    bounded(async {
        let s = Stack::open(
            "adm_tag_trust",
            Setup {
                team_policy: Some(team_limits()),
                key_allowed_tags: vec!["ok-tag".to_owned()],
                team_allowed_tags: vec!["unregistered".to_owned()],
                tags: vec![("ok-tag".to_owned(), None), ("team-b-tag".to_owned(), None)],
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let with_tags = |tags: &[&str]| {
            let mut plan = s.plan(None);
            plan.tags = tags.iter().map(|t| (*t).to_owned()).collect();
            plan
        };
        for tag in ["team-b-tag", "unregistered"] {
            let failure = s
                .service
                .admit(&p, AdmissionShape::CALL, with_tags(&[tag]))
                .await
                .unwrap_err();
            assert_eq!(
                failure,
                AdmissionFailure::TagNotAllowed {
                    tag: tag.to_owned()
                }
            );
            assert_eq!(failure.code(), "tag_not_allowed");
            assert!(
                matches!(
                    failure.to_domain(),
                    Some(DomainError::InvalidRequest { .. })
                ),
                "{failure:?}"
            );
        }
        assert_eq!(s.counters(&s.team_scope()).await, (0, 0, 0));
        assert_eq!(s.operations().await, 0);
        let allowed = s
            .service
            .admit(&p, AdmissionShape::CALL, with_tags(&["ok-tag"]))
            .await
            .unwrap();
        let exempt = s
            .service
            .admit(&p, AdmissionShape::CALL, with_tags(&["!team-b-tag"]))
            .await
            .unwrap();
        assert_eq!(
            op_tags(&s).await,
            vec![vec!["ok-tag".to_owned()], Vec::<String>::new()]
        );
        s.service.abandon(allowed).await;
        s.service.abandon(exempt).await;
        s.close().await;
    })
    .await;
}

/// Review M1: a key's default tag is attached whatever the request carries, so leaving the tag
/// out cannot bypass the tag's hard budget.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn no_tag_cannot_bypass_the_default_tag_budget() {
    bounded(async {
        let s = Stack::open(
            "adm_default_tag",
            Setup {
                key_default_tags: vec!["proj-x".to_owned()],
                tags: vec![(
                    "proj-x".to_owned(),
                    Some(policy(Some(monthly("0.01")), None)),
                )],
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let failure = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap_err();
        let AdmissionFailure::BudgetExceeded { scope } = &failure else {
            panic!("{failure:?}");
        };
        assert_eq!(scope.kind, ScopeKind::Tag);
        assert_eq!(s.operations().await, 0);
        s.close().await;
    })
    .await;
}

/// Review M2: the key's end-user sources override the team's, so a body `user` cannot pick an
/// identity when the key reads only the header.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn key_end_user_sources_override_the_team() {
    bounded(async {
        let s = Stack::open(
            "adm_key_sources",
            Setup {
                key_sources: Some(vec!["header".to_owned()]),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let body = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(Some("chosen-by-body")))
            .await
            .unwrap();
        assert_eq!(s.end_users().await, (0, 0, 0));
        let mut plan = s.plan(None);
        plan.end_user.header = Some("from-header".to_owned());
        let header = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        assert_eq!(s.end_users().await, (1, 1, 0));
        s.service.abandon(body).await;
        s.service.abandon(header).await;
        s.close().await;
    })
    .await;
}

/// Review M2 / D14: without a team class the key's class decides the share; a `low` key is held
/// to its own small share where the default class would still be admitted.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn low_class_key_cannot_use_the_default_share() {
    bounded(async {
        let s = Stack::open(
            "adm_key_class",
            Setup {
                admission: "{\"priority_reservation\": {\"high\": 0.6, \"low\": 0.1}}",
                deployments: vec![(Some(1_000), None)],
                key_class: Some("low".to_owned()),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let high = altered(&p, |p| p.key_admission.priority_class = Some("high".to_owned()));
        let default = altered(&p, |p| p.key_admission.priority_class = None);
        let mut held = Vec::new();
        // 600 of 1000 tokens by `high`: the group is saturated (threshold 50 %).
        for _ in 0..3 {
            held.push(
                s.service
                    .admit(&high, AdmissionShape::CALL, s.plan_tokens(None, 150, 50))
                    .await
                    .unwrap(),
            );
        }
        // 150 tokens fit the default share (250) but not `low` (100).
        held.push(
            s.service
                .admit(&default, AdmissionShape::CALL, s.plan_tokens(None, 100, 50))
                .await
                .unwrap(),
        );
        let failure = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan_tokens(None, 100, 50))
            .await
            .unwrap_err();
        assert!(
            matches!(&failure, AdmissionFailure::RateLimited(r) if r.kind == LimitKind::PriorityShare),
            "{failure:?}"
        );
        for t in held {
            s.service.abandon(t).await;
        }
        s.close().await;
    })
    .await;
}

/// Review M3: an admission cancelled while PostgreSQL works (a client gone) compensates its
/// Redis counts and gives back its permits at once.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn cancelled_admission_compensates_redis() {
    bounded(async {
        let s = Stack::open(
            "adm_cancelled",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let mut cascade = s.fx.h.pool.begin().await.unwrap();
        sqlx::query!(
            "SELECT id FROM teams WHERE id = $1 FOR UPDATE",
            to_uuid(s.fx.team.ulid())
        )
        .fetch_one(&mut *cascade)
        .await
        .unwrap();
        let admit = s.service.admit(&p, AdmissionShape::CALL, s.plan(None));
        let waited = async {
            wait_for_lock_waiters(&s.fx.h.pool, 1).await;
            assert_eq!(s.counters(&s.team_scope()).await, (1, 1_200, 1));
        };
        let cancelled = tokio::select! {
            _ = admit => false,
            () = waited => true,
        };
        assert!(
            cancelled,
            "the admission finished before it could be cancelled"
        );
        let started = Instant::now();
        s.counters_become(&s.team_scope(), (0, 0, 0)).await;
        assert!(started.elapsed() < Duration::from_secs(1));
        cascade.rollback().await.unwrap();
        s.close().await;
    })
    .await;
}

/// Review M4 (E-T21-8): a permit is renewed from the Redis admission on, so it outlives its TTL
/// before the first dispatch.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn permits_are_renewed_from_admission() {
    bounded(async {
        let s = Stack::open(
            "adm_renew_before_dispatch",
            Setup {
                team_policy: Some(team_limits()),
                permit_ttl: Duration::from_secs(1),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let t = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_secs(2)).await;
        let permits = s.permits(&s.team_scope()).await;
        assert_eq!(permits.len(), 1, "{permits:?}");
        let now_ms = jiff::Timestamp::now().as_millisecond() as f64;
        assert!(permits[0].1 > now_ms, "{permits:?}");
        s.service.abandon(t).await;
        assert_eq!(s.counters(&s.team_scope()).await, (0, 0, 0));
        s.close().await;
    })
    .await;
}

/// Review S6: a ticket dropped after dispatch keeps its counts (the upstream was called), gives
/// back its permits and leaves the dispatched operation to recovery.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn ticket_drop_after_dispatch_releases_permits_only() {
    bounded(async {
        let s = Stack::open(
            "adm_drop_dispatched",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let mut t = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        s.service.dispatch(&mut t, &[key]).await.unwrap();
        let op = t.operation(&key).unwrap();
        drop(t);
        s.counters_become(&s.team_scope(), (1, 1_200, 0)).await;
        assert_eq!(s.state(op).await, "dispatched");
        s.close().await;
    })
    .await;
}

/// D-H1/D-H2: a 429 names the dimension that rejected it — tokens, the UTC day's tokens, or the
/// concurrency limit — with the limit of that dimension in its message.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn rate_limits_name_the_rejecting_dimension() {
    bounded(async {
        let s = Stack::open("adm_rate_dimensions", Setup::default()).await;
        let p = s.principal().await;
        let with_rates = |rate: RateLimits| {
            altered(&p, |p| {
                p.facts.key.as_mut().unwrap().policy = Some(policy(None, Some(rate)));
            })
        };
        let tokens = with_rates(rates(None, Some(100), None));
        let daily = with_rates(RateLimits {
            tpd: Some(100),
            ..RateLimits::default()
        });
        for (principal, kind, needle) in [
            (&tokens, LimitKind::Tokens, "Current limit: 100"),
            (&daily, LimitKind::DailyTokens, "Current limit: 100"),
        ] {
            let failure = s
                .service
                .admit(principal, AdmissionShape::CALL, s.plan(None))
                .await
                .unwrap_err();
            let AdmissionFailure::RateLimited(r) = &failure else {
                panic!("{failure:?}");
            };
            assert_eq!((&r.scope, r.kind), (&s.key_scope(), kind), "{failure:?}");
            assert!(r.message.contains(needle), "{}", r.message);
            assert_eq!(failure.code(), "rate_limited");
        }
        let one_at_a_time = with_rates(rates(None, None, Some(1)));
        let held = s
            .service
            .admit(&one_at_a_time, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap();
        let failure = s
            .service
            .admit(&one_at_a_time, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap_err();
        let AdmissionFailure::RateLimited(r) = &failure else {
            panic!("{failure:?}");
        };
        assert_eq!((&r.scope, r.kind), (&s.key_scope(), LimitKind::Concurrency));
        s.service.abandon(held).await;
        assert_eq!(s.counters(&s.key_scope()).await, (0, 0, 0));
        s.close().await;
    })
    .await;
}

/// The limiter refuses a token cost it cannot count exactly (above `RATE_LIMIT_MAX`, D12): a
/// caller defect, never a 429 or a silent admission.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn token_cost_beyond_the_limiter_range_is_an_invalid_plan() {
    bounded(async {
        let s = Stack::open(
            "adm_token_range",
            Setup {
                key_policy: Some(policy(None, Some(rates(None, Some(1_000), None)))),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let plan = s.plan_tokens(None, RATE_LIMIT_MAX + 1, 0);
        let failure = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap_err();
        assert!(
            matches!(&failure, AdmissionFailure::InvalidPlan(reason) if reason.contains("token cost")),
            "{failure:?}"
        );
        assert_eq!(s.counters(&s.key_scope()).await, (0, 0, 0));
        assert_eq!(s.operations().await, 0);
        s.close().await;
    })
    .await;
}

/// A Redis command error (here a counter key of the wrong type) is not an outage: the request is
/// refused 503 `ratelimit_unavailable` even with `fail_open`, never judged by local counters.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn redis_command_error_refuses_the_request() {
    bounded(async {
        let s = Stack::open(
            "adm_redis_command_error",
            Setup {
                key_policy: Some(policy(None, Some(rates(Some(10), None, None)))),
                ..Setup::default()
            },
        )
        .await;
        let mut conn = s.redis.connection().await.unwrap();
        let () = redis::cmd("SET")
            .arg(s.keys(&s.key_scope()).rpm)
            .arg("not-a-hash")
            .query_async(&mut conn)
            .await
            .unwrap();
        let p = s.principal().await;
        for service in [
            &s.service,
            &s.service_with(AdmissionConfig {
                fail_open: true,
                ..s.cfg
            }),
        ] {
            assert_eq!(
                service
                    .admit(&p, AdmissionShape::CALL, s.plan(None))
                    .await
                    .unwrap_err(),
                AdmissionFailure::RateLimiterUnavailable
            );
        }
        assert_eq!(s.operations().await, 0);
        s.close().await;
    })
    .await;
}

/// D39: an `OnUpstreamPressure` limit asks the deployment's pressure only when a scope enforces
/// on it; without pressure it is not enforced, and an unanswered question (no deployment, or
/// Redis gone with `fail_open`) enforces it.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn upstream_pressure_limits_fail_closed_when_unknown() {
    bounded(async {
        let s = Stack::open(
            "adm_upstream_pressure",
            Setup {
                key_policy: Some(policy(
                    None,
                    Some(RateLimits {
                        rpm: Some(1),
                        enforce: Enforce::OnUpstreamPressure,
                        ..RateLimits::default()
                    }),
                )),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        // No failures recorded for the deployment: no pressure, the rpm of 1 is not enforced.
        let mut held = Vec::new();
        for _ in 0..2 {
            held.push(
                s.service
                    .admit(&p, AdmissionShape::CALL, s.plan(None))
                    .await
                    .unwrap(),
            );
        }
        for t in held.drain(..) {
            s.service.abandon(t).await;
        }
        // No deployment to ask about: enforced.
        let without_deployment = || CallPlan {
            admit_effects: Vec::new(),
            deployment: None,
            ..s.plan(None)
        };
        held.push(
            s.service
                .admit(&p, AdmissionShape::CALL, without_deployment())
                .await
                .unwrap(),
        );
        let failure = s
            .service
            .admit(&p, AdmissionShape::CALL, without_deployment())
            .await
            .unwrap_err();
        assert!(
            matches!(&failure, AdmissionFailure::RateLimited(r) if r.kind == LimitKind::Requests),
            "{failure:?}"
        );
        for t in held.drain(..) {
            s.service.abandon(t).await;
        }
        // Redis gone, `fail_open`: the pressure is unknown, so the local counters enforce it.
        let degraded = s.service_without_redis(&s.repo, true);
        held.push(
            degraded
                .admit(&p, AdmissionShape::CALL, s.plan(None))
                .await
                .unwrap(),
        );
        let failure = degraded
            .admit(&p, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap_err();
        assert!(
            matches!(&failure, AdmissionFailure::RateLimited(r) if r.kind == LimitKind::Requests),
            "{failure:?}"
        );
        for t in held {
            degraded.abandon(t).await;
        }
        s.close().await;
    })
    .await;
}

/// §8.2 step 10: once a request is admitted on Redis, failures of the limiter side afterwards —
/// compensation, token settlement, permit release — are logged and never change the outcome;
/// what they leave behind is bounded by the windows and the permit TTL.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn limiter_failures_after_admission_are_logged_not_returned() {
    bounded(async {
        let s = Stack::open(
            "adm_limiter_after",
            Setup {
                key_policy: Some(policy(None, Some(rates(Some(10), Some(100_000), Some(5))))),
                ..Setup::default()
            },
        )
        .await;
        let (logs, _guard) = capture_logs();
        let p = s.principal().await;
        let gone = s.service_without_redis(&s.repo, false);
        // Never dispatched: the compensation fails, the counts and the permit stay.
        let t = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap();
        gone.abandon(t).await;
        logged_times(&logs, "ratelimit_compensation_failed", 1).await;
        // Dispatched, then abandoned: an ERROR names the ticket; the permit release fails.
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let mut t = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        s.service.dispatch(&mut t, &[key]).await.unwrap();
        let abandoned = t.operation(&key).unwrap();
        gone.abandon(t).await;
        logged_times(&logs, "ticket_abandoned_after_dispatch", 1).await;
        logged_times(&logs, "concurrency_release_failed", 1).await;
        assert_eq!(s.state(abandoned).await, "dispatched");
        // Settled: the ledger outcome stands; the token settlement and the release fail.
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let mut t = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        s.service.dispatch(&mut t, &[key]).await.unwrap();
        let op = t.operation(&key).unwrap();
        let settled = gone.settle(t, vec![s.item(op, "0.01")], 700).await.unwrap();
        assert!(matches!(
            settled.items[0].outcome,
            SettleOutcome::Applied { .. }
        ));
        logged_times(&logs, "ratelimit_settle_failed", 1).await;
        logged_times(&logs, "concurrency_release_failed", 2).await;
        assert_eq!(s.state(op).await, "settled");
        // Every count and permit is still held on Redis.
        assert_eq!(s.counters(&s.key_scope()).await, (3, 3_600, 3));
        s.close().await;
    })
    .await;
}

/// The ticket's accessors and the dispatch contract: nothing to dispatch is a no-op, a key that
/// was not admitted is a caller defect, and a second dispatch of the same request (a later
/// fan-out part) replaces the lease keeper.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn ticket_accessors_and_dispatch_contract() {
    bounded(async {
        let s = Stack::open("adm_ticket_contract", Setup::default()).await;
        let p = s.principal().await;
        let mut plan = s.plan(None);
        let first = plan.ops[0].key;
        plan.ops.push(s.op(first.request_id, 1, 0, BOUND));
        let second = plan.ops[1].key;
        let mut t = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        assert_eq!(
            t.operations().iter().map(|op| op.key).collect::<Vec<_>>(),
            vec![first, second]
        );
        assert!(format!("{t:?}").starts_with("Ticket"), "{t:?}");
        assert_eq!(t.lease(), None);
        s.service.dispatch(&mut t, &[]).await.unwrap();
        assert_eq!(t.lease(), None);
        let stranger = OperationKey {
            part_index: 7,
            ..first
        };
        assert!(matches!(
            s.service.dispatch(&mut t, &[stranger]).await.unwrap_err(),
            AdmissionFailure::InvalidPlan(_)
        ));
        s.service.dispatch(&mut t, &[first]).await.unwrap();
        let lease = t.lease().unwrap();
        s.service.dispatch(&mut t, &[second]).await.unwrap();
        assert!(t.lease().unwrap().generation >= lease.generation);
        assert!(!t.lease_lost());
        let items = [first, second]
            .iter()
            .map(|key| s.item(t.operation(key).unwrap(), "0.01"))
            .collect();
        s.service.settle(t, items, 0).await.unwrap();
        assert_eq!(s.in_state("settled").await, 2);
        s.close().await;
    })
    .await;
}

/// A snapshot not confirmed within `config_sync.deadline` admits nothing (503 `not_ready`).
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stale_snapshot_is_not_ready() {
    bounded(async {
        let s = Stack::open("adm_stale_snapshot", Setup::default()).await;
        let p = s.principal().await;
        s.fx.clock
            .advance(jiff::SignedDuration::try_from(DEADLINE + Duration::from_secs(60)).unwrap());
        assert_eq!(
            s.service
                .admit(&p, AdmissionShape::CALL, s.plan(None))
                .await
                .unwrap_err(),
            AdmissionFailure::NotReady
        );
        assert_eq!(
            s.service.gate(&p, AdmissionShape::CALL).await.unwrap_err(),
            AdmissionFailure::NotReady
        );
        assert_eq!(s.operations().await, 0);
        s.close().await;
    })
    .await;
}

/// Maintenance mode refuses every admission with `Maintenance` before an operation exists, while
/// the lightweight gate stays open and a ticket admitted before the switch still settles.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn maintenance_refuses_admission_and_still_settles_work_in_flight() {
    bounded(async {
        let s = Stack::open("adm_maintenance", Setup::default()).await;
        let p = s.principal().await;
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let mut t = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        s.service.dispatch(&mut t, &[key]).await.unwrap();
        let op = t.operation(&key).unwrap();
        assert_eq!(s.operations().await, 1);

        let paused = s.service_with(AdmissionConfig {
            maintenance: true,
            ..s.cfg
        });
        assert_eq!(
            paused
                .admit(&p, AdmissionShape::CALL, s.plan(None))
                .await
                .unwrap_err(),
            AdmissionFailure::Maintenance
        );
        paused.gate(&p, AdmissionShape::CALL).await.unwrap();
        assert_eq!(
            s.operations().await,
            1,
            "a refused admission wrote an operation"
        );

        let settled = paused.settle(t, vec![s.item(op, "0.01")], 0).await.unwrap();
        assert!(matches!(
            settled.items[0].outcome,
            SettleOutcome::Applied { .. }
        ));
        assert_eq!(s.state(op).await, "settled");
        s.close().await;
    })
    .await;
}

/// D6: a later attempt of a request (no attempt 0 in its batch) is admitted under its root's
/// period anchor, so a retry never moves the budget period.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn retry_attempt_takes_the_root_period_anchor() {
    bounded(async {
        let s = Stack::open(
            "adm_retry_anchor",
            Setup {
                team_policy: Some(policy(Some(monthly("10.00")), None)),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let first = s.plan(None);
        let root = first.ops[0].key;
        let t = s
            .service
            .admit(&p, AdmissionShape::CALL, first)
            .await
            .unwrap();
        s.service.abandon(t).await;
        let mut retry = s.op(root.request_id, 0, 0, BOUND);
        retry.key.attempt_index = 1;
        let t = s
            .service
            .admit(
                &p,
                AdmissionShape::CALL,
                CallPlan {
                    admit_effects: Vec::new(),
                    ops: vec![retry],
                    ..s.plan(None)
                },
            )
            .await
            .unwrap();
        let anchors = sqlx::query!(
            r#"SELECT count(*) AS "ops!", count(DISTINCT period_anchor) AS "anchors!",
                      max(attempt_index) AS "last_attempt!"
                 FROM billing_operations WHERE request_id = $1"#,
            to_uuid(root.request_id.ulid())
        )
        .fetch_one(&s.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            (anchors.ops, anchors.anchors, anchors.last_attempt),
            (2, 1, 1)
        );
        s.service.abandon(t).await;
        s.close().await;
    })
    .await;
}

/// E-T21-8: a permit that disappeared from Redis before its renewal (expired or flushed) is
/// reported by the renewal, which keeps running; it never cancels the call.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn renewal_reports_a_vanished_permit() {
    bounded(async {
        let s = Stack::open(
            "adm_permit_vanished",
            Setup {
                key_policy: Some(policy(None, Some(rates(None, None, Some(2))))),
                permit_ttl: Duration::from_millis(900),
                ..Setup::default()
            },
        )
        .await;
        let (logs, _guard) = capture_logs();
        let p = s.principal().await;
        let t = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap();
        let mut conn = s.redis.connection().await.unwrap();
        let removed: u64 = redis::cmd("DEL")
            .arg(s.keys(&s.key_scope()).conc)
            .query_async(&mut conn)
            .await
            .unwrap();
        assert_eq!(removed, 1);
        logged_times(&logs, "concurrency_permit_expired", 1).await;
        s.service.abandon(t).await;
        s.close().await;
    })
    .await;
}

/// A ticket dropped where no runtime can run its cleanup (a defect of the caller) is logged as
/// an ERROR with its token; its counts and permit are then bounded by the window and the TTL.
#[test]
#[serial_test::serial(pg_heavy)]
fn ticket_dropped_outside_a_runtime_is_logged() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let (s, t) = rt.block_on(bounded(async {
        let s = Stack::open(
            "adm_drop_no_runtime",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let t = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap();
        (s, t)
    }));
    let (logs, guard) = capture_logs();
    drop(t);
    drop(guard);
    let text = logged(&logs);
    assert!(text.contains("ticket_dropped_without_finish"), "{text}");
    assert!(text.contains("ticket_cleanup_without_runtime"), "{text}");
    rt.block_on(bounded(async {
        assert_eq!(s.counters(&s.team_scope()).await, (1, 1_200, 1));
        s.close().await;
    }));
}

/// D34: the degraded alert's `ops` outbox write runs off the request path; when PostgreSQL is
/// unreachable it is logged and the gate's answer does not change.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn degraded_alert_write_failure_is_logged() {
    bounded(async {
        let s = Stack::open(
            "adm_degraded_alert_fail",
            Setup {
                key_policy: Some(policy(None, Some(rates(Some(10), None, None)))),
                ..Setup::default()
            },
        )
        .await;
        let (logs, _guard) = capture_logs();
        let p = s.principal().await;
        // A ledger whose pools give up acquiring after one second, so the failed write shows
        // within the case.
        let quick = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(s.fx.h.db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(1),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: s.app_name.clone(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let repo = PgBillingRepo::new(
            &quick,
            BillingConfig {
                lease_ttl: Duration::from_secs(600),
                accrual_lookback_days: 7,
            },
            Arc::new(UlidGen),
        );
        let degraded = s.service_without_redis(&repo, true);
        let (closed, _) = s.fx.h.db.close_to_new_connections().await.unwrap();
        degraded.gate(&p, AdmissionShape::CALL).await.unwrap();
        logged_times(&logs, "ops_alert_failed", 1).await;
        closed.reopen().await.unwrap();
        assert_eq!(s.outbox("ops").await, 0);
        quick.close().await.unwrap();
        s.close().await;
    })
    .await;
}

/// Polls until `scope` holds `want` permits (they are released in the background).
async fn permits_become(s: &Stack, scope: &LimitScope, want: usize) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while s.permits(scope).await.len() != want {
        assert!(
            Instant::now() < deadline,
            "{scope}: permits never became {want}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// E-FR-1 ②: a rotated successor shares its lineage's key-level budget accounts and rate-limit
/// counters, so rotation never resets them: after the predecessor spent most of the key's hard
/// budget, the successor's call that would exceed it is refused (402) and its admitted calls
/// count on the lineage's `rl:{key:<root>}`.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn rotation_keeps_the_key_budget_and_counters_of_its_lineage() {
    bounded(async {
        let s = Stack::open(
            "adm_key_lineage",
            Setup {
                team_policy: Some(team_limits()),
                key_policy: Some(policy(
                    Some(monthly("0.08")),
                    Some(rates(Some(100), None, None)),
                )),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let mut t = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        s.service.dispatch(&mut t, &[key]).await.unwrap();
        let op = t.operation(&key).unwrap();
        s.service
            .settle(t, vec![s.item(op, "0.05")], 700)
            .await
            .unwrap();

        let next =
            s.fx.keys
                .rotate(&s.fx.member, s.key.key, "rot-1", &body("rot-1"))
                .await
                .unwrap();
        let successor = s.running.auth(&next.secret).await.unwrap();
        assert_eq!(successor.key, Some(next.key));
        assert_eq!(successor.facts.key.as_ref().unwrap().scope, s.key_scope());
        let failure = s
            .service
            .admit(&successor, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap_err();
        assert_eq!(
            failure,
            AdmissionFailure::BudgetExceeded {
                scope: s.key_scope()
            }
        );
        let mut small = s.plan(None);
        small.ops[0].bound.amount = money("0.01");
        let t = s
            .service
            .admit(&successor, AdmissionShape::CALL, small)
            .await
            .unwrap();
        assert_eq!(s.rpm(&s.key_scope()).await, 2);
        let own = LimitScope::owner(ScopeKind::Key, next.key.to_string());
        assert_eq!(s.rpm(&own).await, 0);
        s.service.abandon(t).await;
        s.close().await;
    })
    .await;
}

/// E-FR-1 ④ (design §4.2 5a + 5b): the pre-call attachment was dispatched, the main call is an
/// exact-cache hit (still reserved) and the post-call attachment never ran. The settlement fences
/// each operation on its own generation, settles both and cancels the unrun attachment in the
/// same transaction (still 5/2), so no reservation is left to refuse the next call (no false 402).
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn cache_hit_settles_beside_dispatched_attachments_and_releases_the_rest() {
    bounded(async {
        let s = Stack::open(
            "adm_mixed_batch",
            Setup {
                team_policy: Some(policy(
                    Some(monthly("0.08")),
                    Some(rates(Some(100), Some(1_000_000), Some(5))),
                )),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let mut plan = s.plan(None);
        let main = plan.ops[0].key;
        let attached = |slot: u16, role: AttachedRole, bound: &str| PlannedOp {
 priced_at: jiff::Timestamp::UNIX_EPOCH,
            role: OperationRole::Attached(role),
            parent: Some(main),
            resource: ResourceRef::Guardrail(GuardrailId::new(Ulid::new())),
            ..s.op(main.request_id, 0, slot, bound)
        };
        let pre = attached(1, AttachedRole::GuardrailPre, "0.001");
        let post = attached(2, AttachedRole::GuardrailPost, "0.02");
        let (pre_key, post_key) = (pre.key, post.key);
        plan.ops.extend([pre, post]);
        let mut t = s.service.admit(&p, AdmissionShape::CALL, plan).await.unwrap();
        s.service.dispatch(&mut t, &[pre_key]).await.unwrap();
        let (main_op, pre_op, post_op) = (
            t.operation(&main).unwrap(),
            t.operation(&pre_key).unwrap(),
            t.operation(&post_key).unwrap(),
        );
        let mut hit = s.item(main_op, "0");
        hit.event = BillingEvent::CacheHitSettle;
        let cap = SpanCapture::install();
        let settled = s
            .service
            .settle(t, vec![hit, s.item(pre_op, "0.0001")], 0)
            .await
            .unwrap();
        assert_eq!(settled.items.len(), 3);
        assert_eq!(statement_counts(&cap, "billing.settle_txn"), vec![counted(5, 2)]);
        assert_eq!(s.state(main_op).await, "settled");
        assert_eq!(s.state(pre_op).await, "settled");
        assert_eq!(s.state(post_op).await, "cancelled");
        let team = sqlx::query!(
            "SELECT settled, reserved FROM budget_accounts WHERE scope_kind = 'team' AND scope_id = $1",
            s.fx.team.to_string()
        )
        .fetch_one(&s.fx.h.pool)
        .await
        .unwrap();
        assert_eq!((team.settled, team.reserved), (Decimal::new(1, 4), Decimal::ZERO));
        let mut next = s.plan(None);
        next.ops[0].bound.amount = money("0.07");
        let t = s
            .service
            .admit(&p, AdmissionShape::CALL, next)
            .await
            .unwrap();
        s.service.abandon(t).await;
        s.close().await;
    })
    .await;
}

/// E-FR-1 ⑤: a settlement PostgreSQL does not confirm hands the ticket and the items back; the
/// permit stays held and the lease keeper keeps running until the retry commits.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unconfirmed_settlement_keeps_the_ticket_for_a_retry() {
    bounded(async {
        let s = Stack::open(
            "adm_settle_retry",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        // A ledger whose pools give up acquiring after one second.
        let quick = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(s.fx.h.db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(1),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: s.app_name.clone(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let repo = PgBillingRepo::new(
            &quick,
            BillingConfig {
                lease_ttl: Duration::from_secs(600),
                accrual_lookback_days: 7,
            },
            Arc::new(UlidGen),
        );
        let service = service_over(
            &repo,
            &s.limiter,
            &s.end_users,
            &s.backlog,
            &s.running,
            &s.fx,
            &s.gate,
            s.cfg,
        );
        let p = s.principal().await;
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let mut t = service.admit(&p, AdmissionShape::CALL, plan).await.unwrap();
        service.dispatch(&mut t, &[key]).await.unwrap();
        let op = t.operation(&key).unwrap();
        let (closed, _) = s.fx.h.db.close_to_new_connections().await.unwrap();
        let retry = match service.settle(t, vec![s.item(op, "0.01")], 700).await {
            Err(SettleError::Retry(retry)) => retry,
            other => panic!("{other:?}"),
        };
        closed.reopen().await.unwrap();
        assert!(
            matches!(retry.error, BillingError::Persistence(_)),
            "{:?}",
            retry.error
        );
        assert!(!retry.ticket.lease_lost());
        assert_eq!(s.permits(&s.team_scope()).await.len(), 1);
        assert_eq!(s.state(op).await, "dispatched");
        let SettleRetry { ticket, items, .. } = *retry;
        let settled = service.settle(ticket, items, 700).await.unwrap();
        assert!(matches!(
            settled.items[0].outcome,
            SettleOutcome::Applied { .. }
        ));
        assert_eq!(s.state(op).await, "settled");
        permits_become(&s, &s.team_scope(), 0).await;
        quick.close().await.unwrap();
        s.close().await;
    })
    .await;
}

/// E-FR-1 ⑤: once recovery took the dispatched operation over (uncertain), the settlement
/// carries authoritative evidence through `submit_evidence`; an outcome without evidence stays
/// uncertain for a manual resolution and is reported as such.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn settlement_after_a_lost_lease_goes_through_evidence() {
    bounded(async {
        let s = Stack::open(
            "adm_settle_lease_lost",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let mut ops = Vec::new();
        let mut tickets = Vec::new();
        for _ in 0..2 {
            let plan = s.plan(None);
            let key = plan.ops[0].key;
            let mut t = s
                .service
                .admit(&p, AdmissionShape::CALL, plan)
                .await
                .unwrap();
            s.service.dispatch(&mut t, &[key]).await.unwrap();
            ops.push(t.operation(&key).unwrap());
            s.recover_request(key.request_id).await;
            tickets.push(t);
        }
        for op in &ops {
            assert_eq!(s.state(*op).await, "uncertain");
        }
        let unknown_ticket = tickets.pop().unwrap();
        let evidence_ticket = tickets.pop().unwrap();
        let settled = s
            .service
            .settle(evidence_ticket, vec![s.item(ops[0], "0.02")], 700)
            .await
            .unwrap();
        assert_eq!(settled.items.len(), 1);
        assert_eq!(settled.items[0].op, ops[0]);
        assert!(matches!(
            settled.items[0].outcome,
            SettleOutcome::Applied { amount, .. } if amount == money("0.02")
        ));
        assert_eq!(s.state(ops[0]).await, "settled");

        let mut unknown = s.item(ops[1], "0");
        unknown.event = BillingEvent::Settle {
            basis: SettlementBasis::Unknown,
        };
        match s.service.settle(unknown_ticket, vec![unknown], 0).await {
            Err(SettleError::Uncertain { settled, uncertain }) => {
                assert!(settled.items.is_empty());
                assert_eq!(uncertain, vec![ops[1]]);
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(s.state(ops[1]).await, "uncertain");
        permits_become(&s, &s.team_scope(), 0).await;
        s.close().await;
    })
    .await;
}

fn terminal_response(s: &Stack) -> ResponseRecord {
    let now = jiff::Timestamp::now();
    ResponseRecord {
        id: ResponseId::from_ulid(Ulid::new()),
        team: s.fx.team,
        user: Some(s.fx.owner),
        service_account: None,
        key: s.key.key,
        model_group: s.group,
        origin_deployment: Some(s.deployment),
        previous_response: None,
        depth: 0,
        protocol: ResponseProtocol::Responses,
        background: false,
        status: ResponseState::Completed,
        input_snapshot: Vec::new(),
        output_items: Vec::new(),
        envelope: SealedBytes::new(vec![7, 7, 7]),
        usage: None,
        created_at: now,
        expires_at: now + jiff::SignedDuration::from_hours(24),
    }
}

async fn response_status(s: &Stack, id: &ResponseId) -> Option<String> {
    sqlx::query_scalar!("SELECT status FROM responses WHERE id = $1", id.to_string())
        .fetch_optional(&s.fx.h.pool)
        .await
        .unwrap()
}

async fn response_saved(s: &Stack, op: OperationId) -> bool {
    sqlx::query_scalar!(
        "SELECT response_saved FROM billing_operations WHERE id = $1",
        to_uuid(op.ulid())
    )
    .fetch_one(&s.fx.h.pool)
    .await
    .unwrap()
}

/// Plan Task 6: a request whose lease was lost settles its operations one by one, and the
/// attached effects follow in a single transaction after the last of them: the response is saved
/// once, with the settlement evidence, and the operation carries the saved flag.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn lease_lost_settlement_applies_effects_once_after_items() {
    bounded(async {
        let s = Stack::open(
            "adm_effects_lease_lost",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        let cap = SpanCapture::install();
        let p = s.principal().await;
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let mut t = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        s.service.dispatch(&mut t, &[key]).await.unwrap();
        let op = t.operation(&key).unwrap();
        s.recover_request(key.request_id).await;
        assert_eq!(s.state(op).await, "uncertain");

        let saved = terminal_response(&s);
        t.attach(SettleEffect::SaveResponse {
            op,
            record: Box::new(saved.clone()),
        });
        s.service
            .settle(t, vec![s.item(op, "0.02")], 700)
            .await
            .unwrap();
        assert_eq!(s.state(op).await, "settled");
        assert_eq!(
            response_status(&s, &saved.id).await.as_deref(),
            Some("completed")
        );
        assert!(response_saved(&s, op).await);
        assert_eq!(cap.closed("billing.effects_txn").len(), 1);
        permits_become(&s, &s.team_scope(), 0).await;
        s.close().await;
    })
    .await;
}

/// Plan Task 6 (design §8.15): the confirmed terminal response is saved even though its operation
/// stays uncertain for lack of evidence; the budget is not released and the operation is not
/// settled.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn lease_lost_with_uncertain_item_persists_terminal_without_settling() {
    bounded(async {
        let s = Stack::open(
            "adm_effects_uncertain",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let mut t = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        s.service.dispatch(&mut t, &[key]).await.unwrap();
        let op = t.operation(&key).unwrap();
        s.recover_request(key.request_id).await;

        let saved = terminal_response(&s);
        t.attach(SettleEffect::SaveResponse {
            op,
            record: Box::new(saved.clone()),
        });
        let mut unknown = s.item(op, "0");
        unknown.event = BillingEvent::Settle {
            basis: SettlementBasis::Unknown,
        };
        match s.service.settle(t, vec![unknown], 0).await {
            Err(SettleError::Uncertain { settled, uncertain }) => {
                assert!(settled.items.is_empty());
                assert_eq!(uncertain, vec![op]);
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(s.state(op).await, "uncertain");
        assert_eq!(response_status(&s, &saved.id).await.as_deref(), Some("completed"));
        assert!(response_saved(&s, op).await);
        let held = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM budget_reservations WHERE operation_id = $1 AND state = 'held'"#,
            to_uuid(op.ulid())
        )
        .fetch_one(&s.fx.h.pool)
        .await
        .unwrap();
        assert!(held > 0, "the reservation of an uncertain operation is kept");
        permits_become(&s, &s.team_scope(), 0).await;
        s.close().await;
    })
    .await;
}

/// Plan Task 6: a settlement PostgreSQL did not confirm hands the ticket back with the effects
/// still attached: the response is not saved by the failed attempt and is saved by the retry.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn settle_retry_keeps_attached_effects() {
    bounded(async {
        let s = Stack::open(
            "adm_effects_retry",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        let quick = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(s.fx.h.db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(1),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: s.app_name.clone(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let repo = PgBillingRepo::new(
            &quick,
            BillingConfig {
                lease_ttl: Duration::from_secs(600),
                accrual_lookback_days: 7,
            },
            Arc::new(UlidGen),
        );
        let service = service_over(
            &repo,
            &s.limiter,
            &s.end_users,
            &s.backlog,
            &s.running,
            &s.fx,
            &s.gate,
            s.cfg,
        );
        let p = s.principal().await;
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let mut t = service.admit(&p, AdmissionShape::CALL, plan).await.unwrap();
        service.dispatch(&mut t, &[key]).await.unwrap();
        let op = t.operation(&key).unwrap();
        let saved = terminal_response(&s);
        t.attach(SettleEffect::SaveResponse {
            op,
            record: Box::new(saved.clone()),
        });
        let (closed, _) = s.fx.h.db.close_to_new_connections().await.unwrap();
        let retry = match service.settle(t, vec![s.item(op, "0.01")], 700).await {
            Err(SettleError::Retry(retry)) => retry,
            other => panic!("{other:?}"),
        };
        closed.reopen().await.unwrap();
        assert_eq!(response_status(&s, &saved.id).await, None);
        assert!(!response_saved(&s, op).await);
        let SettleRetry { ticket, items, .. } = *retry;
        service.settle(ticket, items, 700).await.unwrap();
        assert_eq!(s.state(op).await, "settled");
        assert_eq!(
            response_status(&s, &saved.id).await.as_deref(),
            Some("completed")
        );
        assert!(response_saved(&s, op).await);
        permits_become(&s, &s.team_scope(), 0).await;
        quick.close().await.unwrap();
        s.close().await;
    })
    .await;
}

/// An admission effect refusal reaches the caller as the failure of its own name and the Redis
/// counts of the request are compensated like any refused admission.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn refused_parent_is_a_named_failure_and_compensates_the_limiter() {
    bounded(async {
        let s = Stack::open(
            "adm_effects_refused",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let viewer = litellm_domain::responses::Viewer {
            org: s.fx.org,
            team: s.fx.team,
            user: Some(s.fx.owner),
            service_account: None,
            grants: Vec::new(),
        };
        let mut plan = s.plan(None);
        plan.admit_effects = vec![AdmitEffect::LockParentResponse {
            id: ResponseId::from_ulid(Ulid::new()),
            viewer,
        }];
        let failure = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap_err();
        assert_eq!(failure, AdmissionFailure::PreviousResponseNotFound);
        assert_eq!(s.operations().await, 0);
        s.counters_become(&s.team_scope(), (0, 0, 0)).await;

        let mut unbillable = s.plan(None);
        unbillable.admit_effects = vec![AdmitEffect::InsertQueuedResponse(Box::new(
            queued_response(&s),
        ))];
        let failure = s
            .service
            .admit(&p, AdmissionShape::COUNT_TOKENS, unbillable)
            .await
            .unwrap_err();
        assert!(
            matches!(failure, AdmissionFailure::InvalidPlan(_)),
            "{failure:?}"
        );
        s.close().await;
    })
    .await;
}

fn queued_response(s: &Stack) -> NewResponseRow {
    let now = jiff::Timestamp::now();
    NewResponseRow {
        id: ResponseId::from_ulid(Ulid::new()),
        team: s.fx.team,
        user: Some(s.fx.owner),
        service_account: None,
        key: s.key.key,
        model_group: s.group,
        previous_response: None,
        depth: 0,
        protocol: ResponseProtocol::Responses,
        input_snapshot: Vec::new(),
        envelope: litellm_ports::responses::SealedBytes::new(b"queued".to_vec()),
        created_at: now,
        expires_at: now + jiff::SignedDuration::from_hours(24),
    }
}

/// E-FR-2 (review R1): the key limit is the lineage's, stored on the root row. With a pending
/// successor, a limit edit through the successor, then a block and unblock of the predecessor
/// (which bump only its row `version`), an admission through the predecessor presents the
/// edited limit at the lineage's `limit_version`: the shared account keeps the edited copy and
/// refuses what it cannot hold.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn state_changes_never_revert_a_lineage_limit_edit() {
    bounded(async {
        let s = Stack::open(
            "adm_lineage_limit",
            Setup {
                team_policy: Some(team_limits()),
                key_policy: Some(policy(Some(monthly("10.00")), None)),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let mut t = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        s.service.dispatch(&mut t, &[key]).await.unwrap();
        let op = t.operation(&key).unwrap();
        s.service
            .settle(t, vec![s.item(op, "0.01")], 700)
            .await
            .unwrap();

        let (lock, lease) = s.fx.lease().await;
        let successor = s.fx.pending(&lease, s.key.key).await;
        lock.close().await;
        let edited =
            s.fx.h
                .tenancy
                .set_limit_policy(
                    &s.fx.h.root,
                    LimitTarget::Key(successor),
                    Some(policy(Some(monthly("0.03")), None)),
                    1,
                )
                .await;
        assert_eq!(edited, Ok(2));
        s.fx.keys.block(&s.fx.admin, s.key.key).await.unwrap();
        s.fx.keys.unblock(&s.fx.admin, s.key.key).await.unwrap();

        let predecessor = s
            .running
            .auth_until(&s.key.secret, Duration::from_secs(5), |r| {
                r.as_ref()
                    .is_ok_and(|p| p.facts.key.as_ref().unwrap().policy_version == 2)
            })
            .await
            .unwrap();
        assert_eq!(
            predecessor.facts.key.as_ref().unwrap().policy,
            Some(policy(Some(monthly("0.03")), None))
        );
        let failure = s
            .service
            .admit(&predecessor, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap_err();
        assert_eq!(
            failure,
            AdmissionFailure::BudgetExceeded {
                scope: s.key_scope()
            }
        );
        let copy = sqlx::query!(
            "SELECT hard_limit, policy_version FROM budget_accounts
              WHERE scope_kind = 'key' AND scope_id = $1 AND resource_kind IS NULL",
            s.key.key.to_string()
        )
        .fetch_one(&s.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            (copy.hard_limit, copy.policy_version),
            (Some(Decimal::new(3, 2)), 2)
        );
        s.close().await;
    })
    .await;
}

impl Stack {
    /// Replaces the caller's team policy and PTU share (after the groups it names exist) and
    /// waits until the snapshot has the change.
    pub(crate) async fn set_team(
        &mut self,
        policy: &litellm_domain::limits::LimitPolicy,
        ptu_share: Option<Decimal>,
    ) {
        let allowed_tags: &[String] = &[];
        sqlx::query!(
            "UPDATE teams SET limit_policy = $2, ptu_share = $3, allowed_tags = $4,
                              version = version + 1
              WHERE id = $1",
            to_uuid(self.fx.team.ulid()),
            serde_json::to_value(policy).unwrap(),
            ptu_share,
            allowed_tags
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
        self.publish().await;
    }

    /// Declares `deployment` a provisioned-throughput deployment of 90 000 tpm and publishes it.
    pub(crate) async fn make_ptu(&mut self, deployment: DeploymentId) {
        sqlx::query!(
            "UPDATE deployments SET rpm = 600, tpm = 90000, ptu_count = 2, \
             cost_per_ptu_per_hour = 1.25 WHERE id = $1",
            to_uuid(deployment.ulid())
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
        self.publish().await;
    }

    pub(in crate::app) async fn publish(&mut self) {
        let mut tx = self.fx.h.pool.begin().await.unwrap();
        bump(&mut tx, &ConfigScope::Global).await.unwrap();
        tx.commit().await.unwrap();
        self.running.caught_up(&self.fx).await;
    }
}

/// An abandon the ledger cannot confirm is logged and leaves the reservation to recovery, but the
/// request's limiter counts and permit are still given back.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn abandon_with_the_ledger_down_still_gives_the_limiter_back() {
    bounded(async {
        let s = Stack::open(
            "adm_abandon_ledger_down",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        let (logs, _guard) = capture_logs();
        let quick = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(s.fx.h.db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(1),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: s.app_name.clone(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let repo = PgBillingRepo::new(
            &quick,
            BillingConfig {
                lease_ttl: Duration::from_secs(600),
                accrual_lookback_days: 7,
            },
            Arc::new(UlidGen),
        );
        let service = service_over(
            &repo,
            &s.limiter,
            &s.end_users,
            &s.backlog,
            &s.running,
            &s.fx,
            &s.gate,
            s.cfg,
        );
        let p = s.principal().await;
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let t = service.admit(&p, AdmissionShape::CALL, plan).await.unwrap();
        let op = t.operation(&key).unwrap();
        assert_eq!(s.permits(&s.team_scope()).await.len(), 1);

        let (closed, _) = s.fx.h.db.close_to_new_connections().await.unwrap();
        service.abandon(t).await;
        closed.reopen().await.unwrap();

        logged_times(&logs, "admission_abort_failed", 1).await;
        permits_become(&s, &s.team_scope(), 0).await;
        assert_eq!(s.state(op).await, "reserved");
        quick.close().await.unwrap();
        s.close().await;
    })
    .await;
}

/// A settlement the ledger refuses as a caller defect is not retried: the error carries the
/// refusal, the ticket is finished (its permit is released) and the operation is unchanged.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn refused_settlement_finishes_the_ticket_without_a_retry() {
    bounded(async {
        let s = Stack::open(
            "adm_settle_refused",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let mut t = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        s.service.dispatch(&mut t, &[key]).await.unwrap();
        let op = t.operation(&key).unwrap();

        let mut proven_zero = s.item(op, "0.01");
        proven_zero.event = BillingEvent::Settle {
            basis: SettlementBasis::ProvenZero,
        };
        match s.service.settle(t, vec![proven_zero], 0).await {
            Err(SettleError::Failed(BillingError::InvalidBatch(_))) => {}
            other => panic!("{other:?}"),
        }
        assert_eq!(s.state(op).await, "dispatched");
        permits_become(&s, &s.team_scope(), 0).await;
        s.close().await;
    })
    .await;
}

#[derive(Default)]
struct CountingObserver {
    succeeded: std::sync::atomic::AtomicU32,
    failed: std::sync::atomic::AtomicU32,
}

impl litellm_ports::alerting::SettlementObserver for CountingObserver {
    fn succeeded(&self) {
        self.succeeded
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }

    fn failed(&self) {
        self.failed
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// The settlement observer sees an unconfirmed write as a failure and the retry that commits as a
/// success, so the sidecar can count consecutive failures (design §8.22.2, D37).
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn settlement_observer_sees_failures_and_the_success_that_ends_them() {
    bounded(async {
        let s = Stack::open(
            "adm_settle_observer",
            Setup {
                team_policy: Some(team_limits()),
                ..Setup::default()
            },
        )
        .await;
        let quick = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(s.fx.h.db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(1),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: s.app_name.clone(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let repo = PgBillingRepo::new(
            &quick,
            BillingConfig {
                lease_ttl: Duration::from_secs(600),
                accrual_lookback_days: 7,
            },
            Arc::new(UlidGen),
        );
        let observer = Arc::new(CountingObserver::default());
        let service = service_over(
            &repo,
            &s.limiter,
            &s.end_users,
            &s.backlog,
            &s.running,
            &s.fx,
            &s.gate,
            s.cfg,
        )
        .with_settlement_observer(observer.clone());
        let p = s.principal().await;
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let mut t = service.admit(&p, AdmissionShape::CALL, plan).await.unwrap();
        service.dispatch(&mut t, &[key]).await.unwrap();
        let op = t.operation(&key).unwrap();
        let (closed, _) = s.fx.h.db.close_to_new_connections().await.unwrap();
        let retry = match service.settle(t, vec![s.item(op, "0.01")], 700).await {
            Err(SettleError::Retry(retry)) => retry,
            other => panic!("{other:?}"),
        };
        closed.reopen().await.unwrap();
        let counts = |o: &CountingObserver| {
            (
                o.failed.load(std::sync::atomic::Ordering::SeqCst),
                o.succeeded.load(std::sync::atomic::Ordering::SeqCst),
            )
        };
        assert_eq!(counts(&observer), (1, 0));
        let SettleRetry { ticket, items, .. } = *retry;
        service.settle(ticket, items, 700).await.unwrap();
        assert_eq!(counts(&observer), (1, 1));
        quick.close().await.unwrap();
        s.close().await;
    })
    .await;
}
