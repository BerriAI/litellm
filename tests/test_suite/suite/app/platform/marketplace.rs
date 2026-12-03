//! The Claude Code marketplace catalog and the skill hub switch (design §8.23.16, §8.23.17) on
//! real PostgreSQL: which plugins a reader sees, how the allowed lists of its key, project and team
//! narrow them, what a grant adds, how `auth_required` refuses, and that an unreadable setting or
//! an unknown reader serves nothing.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::ConnectInfo;
use axum::http::{Request, StatusCode, header};
use litellm_api_http::claude_code::{self, MarketplaceApi};
use litellm_api_http::client_ip::TrustedProxies;
use litellm_api_http::mcp::public::{IpLimiter, PublicRateLimit};
use litellm_api_http::session::{CookieConfig, PublicEdge};
use litellm_app::auth::{ApiCredentials, AuthError, Credentials, Principal, RequestContext};
use litellm_app::identity::api_auth::{ApiAuthentication, McpAuthenticated};
use litellm_app::integrations::Actor;

use litellm_app::platform::claude_code_marketplace::{
    HubSettingsSwitch, KeySource, Marketplace, MarketplaceError, MarketplaceFlows, SkillHubError,
    SkillHubSwitch,
};
use litellm_domain::ids::{ApiKeyId, ClaudeCodePluginId, EventId, OrgId, TeamId};
use litellm_infra_postgres::claude_code_plugins::PgClaudeCodePluginRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::settings::PgSettingsRepo;
use litellm_ports::platform::{
    ClaudeCodePlugin, ClaudeCodePluginRepo, ClaudeCodePluginSpec, MarketplaceReader,
};
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::recording_server::RecordingServer;
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use serde_json::json;
use sqlx::PgPool;
use tower::ServiceExt;
use ulid::Ulid;

use crate::support::{bounded, capture_traces};

struct Env {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    mine: FixtureIds,
    theirs: FixtureIds,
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
        application_name: "litellm-test-marketplace".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let mine = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let theirs = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    Env {
        _db: db,
        pool,
        pools,
        mine,
        theirs,
    }
}

impl Env {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    fn catalog(&self) -> Marketplace<PgClaudeCodePluginRepo, PgSettingsRepo> {
        Marketplace::new(
            PgClaudeCodePluginRepo::new(&self.pools),
            PgSettingsRepo::new(&self.pools),
        )
    }

    fn reader(&self, ids: &FixtureIds) -> MarketplaceReader {
        MarketplaceReader {
            org: OrgId::new(ids.org),
            team: TeamId::new(ids.team),
            project: None,
            key: Some(ApiKeyId::new(ids.key)),
        }
    }

    async fn plugin(&self, owner: Option<Ulid>, name: &str, enabled: bool) -> ClaudeCodePlugin {
        self.plugin_with(
            owner,
            name,
            json!({"source": {"source": "github", "repo": "o/r"}}),
            enabled,
        )
        .await
    }

    async fn plugin_from(
        &self,
        owner: Option<Ulid>,
        name: &str,
        manifest: serde_json::Value,
    ) -> ClaudeCodePlugin {
        self.plugin_with(owner, name, manifest, true).await
    }

    async fn plugin_with(
        &self,
        owner: Option<Ulid>,
        name: &str,
        manifest: serde_json::Value,
        enabled: bool,
    ) -> ClaudeCodePlugin {
        let audit = AuditEntry {
            id: EventId::new(Ulid::new()),
            actor_kind: AuditActorKind::System,
            actor_id: "test".to_owned(),
        };
        PgClaudeCodePluginRepo::new(&self.pools)
            .create(
                &audit,
                ClaudeCodePluginId::new(Ulid::new()),
                owner.map(OrgId::new),
                name,
                &ClaudeCodePluginSpec {
                    plugin_version: Some("1.0.0".to_owned()),
                    description: None,
                    manifest,
                    enabled,
                },
            )
            .await
            .unwrap()
    }

    async fn setting(&self, namespace: &str, owner: Option<Ulid>, value: serde_json::Value) {
        sqlx::query!(
            "INSERT INTO settings (namespace, owner_org, value) VALUES ($1, $2, $3)",
            namespace,
            owner.map(to_uuid),
            value
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }
}

fn names(plugins: Vec<ClaudeCodePlugin>) -> Vec<String> {
    let mut names: Vec<String> = plugins.into_iter().map(|plugin| plugin.name).collect();
    names.sort();
    names
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_anonymous_reader_sees_only_enabled_global_plugins() {
    bounded(async {
        let env = env("marketplace_anonymous").await;
        env.plugin(None, "global-on", true).await;
        env.plugin(None, "global-off", false).await;
        env.plugin(Some(env.mine.org), "private-on", true).await;
        let seen = env.catalog().anonymous().await.unwrap();
        assert_eq!(names(seen), vec!["global-on"]);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_keyed_reader_sees_its_organizations_plugins_and_never_another_organizations() {
    bounded(async {
        let env = env("marketplace_tenancy").await;
        env.plugin(None, "global-on", true).await;
        env.plugin(Some(env.mine.org), "mine-on", true).await;
        env.plugin(Some(env.mine.org), "mine-off", false).await;
        env.plugin(Some(env.theirs.org), "theirs-on", true).await;
        let catalog = env.catalog();
        let mine = catalog
            .keyed(env.reader(&env.mine), KeySource::Header)
            .await
            .unwrap();
        assert_eq!(names(mine), vec!["global-on", "mine-on"]);
        let theirs = catalog
            .keyed(env.reader(&env.theirs), KeySource::Header)
            .await
            .unwrap();
        assert_eq!(names(theirs), vec!["global-on", "theirs-on"]);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_key_outside_its_teams_allowed_list_sees_nothing() {
    bounded(async {
        let env = env("marketplace_allowed_lists").await;
        env.plugin(None, "global-on", true).await;
        env.plugin(Some(env.mine.org), "mine-on", true).await;
        let catalog = env.catalog();
        let reader = env.reader(&env.mine);
        let team = to_uuid(env.mine.team);
        let key = to_uuid(env.mine.key);
        let set_team = |list: Vec<String>| {
            let pool = env.pool.clone();
            async move {
                sqlx::query!(
                    "UPDATE teams SET allowed_plugins = $2 WHERE id = $1",
                    team,
                    &list
                )
                .execute(&pool)
                .await
                .unwrap();
            }
        };
        let set_key = |list: Vec<String>| {
            let pool = env.pool.clone();
            async move {
                sqlx::query!(
                    "UPDATE api_keys SET allowed_plugins = $2 WHERE id = $1",
                    key,
                    &list
                )
                .execute(&pool)
                .await
                .unwrap();
            }
        };
        let seen = async |catalog: &Marketplace<PgClaudeCodePluginRepo, PgSettingsRepo>| {
            catalog.keyed(reader, KeySource::Header).await
        };
        // an empty list does not restrict
        assert_eq!(
            names(seen(&catalog).await.unwrap()),
            vec!["global-on", "mine-on"]
        );
        // a team list that names neither plugin leaves nothing
        set_team(vec!["somewhere-else".to_owned()]).await;
        assert!(seen(&catalog).await.unwrap().is_empty());
        // a team list that names one plugin leaves that one
        set_team(vec!["global-on".to_owned()]).await;
        assert_eq!(names(seen(&catalog).await.unwrap()), vec!["global-on"]);
        // the key's own list intersects with the team's
        set_key(vec!["mine-on".to_owned()]).await;
        assert!(seen(&catalog).await.unwrap().is_empty());
        set_team(vec!["global-on".to_owned(), "mine-on".to_owned()]).await;
        assert_eq!(names(seen(&catalog).await.unwrap()), vec!["mine-on"]);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_disabled_plugin_needs_a_grant_for_the_reader_and_nobody_elses_grant_counts() {
    bounded(async {
        let env = env("marketplace_grants").await;
        let off = env.plugin(None, "global-off", false).await;
        let catalog = env.catalog();
        let seen = |ids: &FixtureIds| catalog.keyed(env.reader(ids), KeySource::Header);
        assert!(seen(&env.mine).await.unwrap().is_empty());
        sqlx::query!(
            "INSERT INTO grants (id, claude_code_plugin_id, org_id, created_by_user_id)
             VALUES ($1, $2, $3, $4)",
            to_uuid(Ulid::new()),
            to_uuid(off.id.ulid()),
            to_uuid(env.theirs.org),
            to_uuid(env.theirs.user)
        )
        .execute(&env.pool)
        .await
        .unwrap();
        assert!(seen(&env.mine).await.unwrap().is_empty());
        assert_eq!(names(seen(&env.theirs).await.unwrap()), vec!["global-off"]);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_reader_the_gateway_cannot_find_is_served_nothing() {
    bounded(async {
        let env = env("marketplace_unknown_reader").await;
        env.plugin(None, "global-on", true).await;
        let mut stranger = env.reader(&env.mine);
        stranger.team = TeamId::new(env.theirs.team);
        assert!(
            env.catalog()
                .keyed(stranger, KeySource::Header)
                .await
                .unwrap()
                .is_empty()
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn auth_required_refuses_an_anonymous_reader_and_a_key_in_the_url() {
    bounded(async {
        let env = env("marketplace_auth_required").await;
        env.plugin(None, "global-on", true).await;
        env.setting(
            "claude-code-marketplace",
            None,
            json!({"auth_required": true}),
        )
        .await;
        let catalog = env.catalog();
        assert_eq!(
            catalog.anonymous().await.map(|_| ()),
            Err(MarketplaceError::AuthRequired)
        );
        assert_eq!(
            catalog
                .keyed(env.reader(&env.mine), KeySource::Query)
                .await
                .map(|_| ()),
            Err(MarketplaceError::AuthRequired)
        );
        let by_header = catalog
            .keyed(env.reader(&env.mine), KeySource::Header)
            .await
            .unwrap();
        assert_eq!(names(by_header), vec!["global-on"]);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_organizations_auth_required_binds_its_own_keys_only() {
    bounded(async {
        let env = env("marketplace_org_auth_required").await;
        env.plugin(None, "global-on", true).await;
        env.setting(
            "claude-code-marketplace",
            Some(env.mine.org),
            json!({"auth_required": true}),
        )
        .await;
        let catalog = env.catalog();
        assert!(catalog.anonymous().await.is_ok());
        assert_eq!(
            catalog
                .keyed(env.reader(&env.mine), KeySource::Query)
                .await
                .map(|_| ()),
            Err(MarketplaceError::AuthRequired)
        );
        assert!(
            catalog
                .keyed(env.reader(&env.theirs), KeySource::Query)
                .await
                .is_ok()
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_unreadable_setting_serves_nothing() {
    bounded(async {
        let env = env("marketplace_bad_setting").await;
        env.plugin(None, "global-on", true).await;
        env.setting(
            "claude-code-marketplace",
            None,
            json!({"auth_required": "yes"}),
        )
        .await;
        let catalog = env.catalog();
        assert_eq!(
            catalog.anonymous().await.map(|_| ()),
            Err(MarketplaceError::Unavailable)
        );
        assert_eq!(
            catalog
                .keyed(env.reader(&env.mine), KeySource::Header)
                .await
                .map(|_| ()),
            Err(MarketplaceError::Unavailable)
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_skill_hub_is_off_until_the_hub_settings_publish_the_catalog() {
    bounded(async {
        let env = env("marketplace_hub_switch").await;
        let switch = HubSettingsSwitch::new(PgSettingsRepo::new(&env.pools));
        assert_eq!(switch.enabled().await, Ok(false));
        env.setting(
            "hub",
            None,
            json!({"public_catalog": false, "introduction": null, "useful_links": []}),
        )
        .await;
        assert_eq!(switch.enabled().await, Ok(false));
        sqlx::query!(
            "UPDATE settings SET value = $1 WHERE namespace = 'hub'",
            json!({
                "public_catalog": true, "introduction": null, "useful_links": []
            })
        )
        .execute(&env.pool)
        .await
        .unwrap();
        assert_eq!(switch.enabled().await, Ok(true));
        sqlx::query!(
            "UPDATE settings SET value = $1 WHERE namespace = 'hub'",
            json!({"public_catalog": 3})
        )
        .execute(&env.pool)
        .await
        .unwrap();
        assert_eq!(switch.enabled().await, Err(SkillHubError::Unavailable));
        env.close().await;
    })
    .await;
}

impl Env {
    /// An access group owned by `owner` (global when `None`) that holds `plugin`, granted to the
    /// organization `grantee`.
    async fn group_grant(
        &self,
        owner: Option<Ulid>,
        plugin: &ClaudeCodePlugin,
        grantee: &FixtureIds,
    ) {
        let group = Ulid::new();
        sqlx::query!(
            "INSERT INTO access_groups (id, owner_org, name) VALUES ($1, $2, $3)",
            to_uuid(group),
            owner.map(to_uuid),
            format!("group-{group}")
        )
        .execute(&self.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO access_group_members (id, access_group_id, claude_code_plugin_id)
             VALUES ($1, $2, $3)",
            to_uuid(Ulid::new()),
            to_uuid(group),
            to_uuid(plugin.id.ulid())
        )
        .execute(&self.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO grants (id, access_group_id, org_id, created_by_user_id)
             VALUES ($1, $2, $3, $4)",
            to_uuid(Ulid::new()),
            to_uuid(group),
            to_uuid(grantee.org),
            to_uuid(grantee.user)
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_disabled_plugin_in_a_granted_access_group_is_visible_and_another_organizations_group_is_not()
 {
    bounded(async {
        let env = env("marketplace_group_grants").await;
        let off = env.plugin(None, "global-off", false).await;
        let catalog = env.catalog();
        let seen = |ids: &FixtureIds| catalog.keyed(env.reader(ids), KeySource::Header);
        assert!(seen(&env.mine).await.unwrap().is_empty());
        // a global group granted to my organization shows the plugin to me and not to them
        env.group_grant(None, &off, &env.mine).await;
        assert_eq!(names(seen(&env.mine).await.unwrap()), vec!["global-off"]);
        assert!(seen(&env.theirs).await.unwrap().is_empty());
        // a group owned by the other organization never reaches me, even when it names me
        let env_two = env.theirs.org;
        let second_off = env.plugin(None, "second-off", false).await;
        env.group_grant(Some(env_two), &second_off, &env.mine).await;
        assert_eq!(names(seen(&env.mine).await.unwrap()), vec!["global-off"]);
        env.group_grant(Some(env_two), &second_off, &env.theirs)
            .await;
        assert_eq!(names(seen(&env.theirs).await.unwrap()), vec!["second-off"]);
        env.close().await;
    })
    .await;
}

/// Rejects every credential: a key in the URL of these requests never authenticates, so the
/// replies and logs under test are those of the refusal path.
struct NoKeyIsKnown;

impl ApiAuthentication for NoKeyIsKnown {
    async fn authenticate_inference(
        &self,
        _creds: Option<&Credentials>,
        _ctx: &RequestContext,
    ) -> Result<Arc<Principal>, AuthError> {
        Err(AuthError::Unauthenticated)
    }

    async fn authenticate_admin(
        &self,
        _creds: Option<&Credentials>,
        _ctx: &RequestContext,
    ) -> Result<Actor, AuthError> {
        Err(AuthError::Unauthenticated)
    }

    async fn authenticate_mcp(
        &self,
        _: &ApiCredentials,
        _: &RequestContext,
    ) -> Result<McpAuthenticated, AuthError> {
        Err(AuthError::Unauthenticated)
    }
}

impl Env {
    fn router(&self) -> Router {
        claude_code::router(MarketplaceApi {
            auth: Arc::new(NoKeyIsKnown),
            service: Arc::new(self.catalog()),
            trusted_proxies: TrustedProxies {
                cidrs: Vec::new(),
                xff_hops: 1,
            },
            identity_header_names: Vec::new(),
            webhook_header_names: Vec::new(),
            limiter: Arc::new(IpLimiter::new(
                PublicRateLimit {
                    requests: 1000,
                    window: Duration::from_secs(60),
                },
                16,
            )),
            edge: PublicEdge {
                trusted_proxies: TrustedProxies {
                    cidrs: Vec::new(),
                    xff_hops: 1,
                },
                cookies: CookieConfig {
                    secure: false,
                    domain: None,
                },
            },
        })
    }

    async fn get(&self, uri: &str) -> (StatusCode, String, String) {
        let mut request = Request::builder().method("GET").uri(uri);
        request = request.header(header::USER_AGENT, "marketplace-test");
        let mut request = request.body(Body::empty()).unwrap();
        request
            .extensions_mut()
            .insert(ConnectInfo(SocketAddr::from(([127, 0, 0, 1], 40_000))));
        let response = self.router().oneshot(request).await.unwrap();
        let status = response.status();
        let headers = format!("{:?}", response.headers());
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        (
            status,
            headers,
            String::from_utf8_lossy(&bytes).into_owned(),
        )
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn key_in_the_query_string_is_redacted_from_logs_and_metric_labels() {
    bounded(async {
        let (logs, _guard) = capture_traces();
        let env = env("marketplace_query_key").await;
        env.plugin(None, "global-on", true).await;
        let secret = "sk-query-key-0123456789abcdef0123456789abcdef";

        let (refused, headers, body) = env
            .get(&format!("/claude-code/marketplace.json?key={secret}"))
            .await;
        assert_eq!(refused, StatusCode::UNAUTHORIZED, "{body}");
        let (anonymous, anonymous_headers, anonymous_body) =
            env.get("/claude-code/marketplace.json?key=").await;
        assert_eq!(anonymous, StatusCode::OK, "{anonymous_body}");

        let seen = logs.text();
        for (place, text) in [
            ("the logs and spans", seen.as_str()),
            ("the refusal headers", headers.as_str()),
            ("the refusal body", body.as_str()),
            ("the listing headers", anonymous_headers.as_str()),
            ("the listing body", anonymous_body.as_str()),
        ] {
            assert!(!text.contains(secret), "the key is in {place}: {text}");
            assert!(
                !text.contains("key="),
                "the query string is in {place}: {text}"
            );
        }
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn gateway_never_fetches_plugin_sources() {
    bounded(async {
        let sources = RecordingServer::start().await.unwrap();
        let base = sources.base_url();
        let env = env("marketplace_no_fetch").await;
        for (name, source) in [
            (
                "from-url",
                json!({"source": "url", "url": format!("{base}/plugin.git")}),
            ),
            (
                "from-subdir",
                json!({"source": "git-subdir", "url": format!("{base}/mono.git"), "path": "p"}),
            ),
        ] {
            env.plugin_from(None, name, json!({ "source": source }))
                .await;
            env.plugin_from(
                Some(env.mine.org),
                &format!("mine-{name}"),
                json!({ "source": source }),
            )
            .await;
        }

        let (status, _, listing) = env.get("/claude-code/marketplace.json").await;
        assert_eq!(status, StatusCode::OK, "{listing}");
        for name in ["from-url", "from-subdir"] {
            assert!(listing.contains(name), "{name} is listed: {listing}");
        }
        assert!(
            listing.contains(&base),
            "the source reference is passed on as stored: {listing}"
        );
        let keyed = env
            .catalog()
            .keyed(env.reader(&env.mine), KeySource::Header)
            .await
            .unwrap();
        assert_eq!(keyed.len(), 4);

        assert_eq!(
            sources.requests().len(),
            0,
            "the gateway fetched a plugin source"
        );
        env.close().await;
    })
    .await;
}
