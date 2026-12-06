//! Search tool management and the caller's view of the tools (plan P9 Task 32, design §8.23.9) on
//! real PostgreSQL.

use std::collections::BTreeSet;
use std::time::Duration;

use litellm_app::UlidGen;
use litellm_app::inference::search::{
    CreateSearchTool, Grantee, SearchToolError, SearchToolService, SearchToolSettings,
    StoredSearchTool,
};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{CredentialId, OrgId, SearchToolId, TeamId, UserId};
use litellm_domain::platform::search::{FallbacksInvalid, ParamsInvalid, SearchToolAllowance};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::search_tools::PgSearchToolRepo;
use litellm_ports::platform::AgentScope;
use litellm_ports::tenancy::Actor;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};
use sqlx::PgPool;
use ulid::Ulid;

use crate::support::bounded;

type Svc = SearchToolService<PgSearchToolRepo, UlidGen>;

struct Env {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    svc: Svc,
    a: FixtureIds,
    b: FixtureIds,
    platform: Actor,
    admin_a: Actor,
    admin_b: Actor,
}

fn actor(user: Ulid, grant: RoleGrant) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session {
                user: UserId::new(user),
            },
            grants: vec![grant],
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
        application_name: "litellm-test-search-tools".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let a = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let b = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let providers = ["brave", "perplexity"].map(str::to_owned);
    let svc = SearchToolService::new(
        PgSearchToolRepo::new(&pools),
        UlidGen,
        BTreeSet::from(providers),
    );
    let platform = actor(
        a.user,
        RoleGrant {
            role: Role::PlatformAdmin,
            scope: RoleScope::Platform,
        },
    );
    let admin_a = actor(
        a.user,
        RoleGrant {
            role: Role::OrgAdmin,
            scope: RoleScope::Org(OrgId::new(a.org)),
        },
    );
    let admin_b = actor(
        b.user,
        RoleGrant {
            role: Role::OrgAdmin,
            scope: RoleScope::Org(OrgId::new(b.org)),
        },
    );
    Env {
        _db: db,
        pool,
        pools,
        svc,
        a,
        b,
        platform,
        admin_a,
        admin_b,
    }
}

fn params_of(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

fn open() -> SearchToolAllowance {
    SearchToolAllowance::from_layers(Vec::<Vec<String>>::new(), false)
}

fn request(owner: Option<OrgId>, name: &str, provider: &str) -> CreateSearchTool {
    CreateSearchTool {
        owner_org: owner,
        name: name.to_owned(),
        provider: provider.to_owned(),
        credential: None,
        params: Map::new(),
        info: Map::new(),
        fallbacks: Vec::new(),
    }
}

impl Env {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    fn org_a(&self) -> OrgId {
        OrgId::new(self.a.org)
    }

    fn org_b(&self) -> OrgId {
        OrgId::new(self.b.org)
    }

    fn scope_a(&self) -> AgentScope {
        AgentScope {
            org: self.org_a(),
            team: Some(TeamId::new(self.a.team)),
            project: None,
        }
    }

    fn scope_b(&self) -> AgentScope {
        AgentScope {
            org: self.org_b(),
            team: Some(TeamId::new(self.b.team)),
            project: None,
        }
    }

    async fn global(&self, name: &str) -> StoredSearchTool {
        self.svc
            .create(&self.platform, request(None, name, "brave"))
            .await
            .unwrap()
    }

    async fn private_a(&self, name: &str) -> StoredSearchTool {
        self.svc
            .create(
                &self.admin_a,
                request(Some(self.org_a()), name, "perplexity"),
            )
            .await
            .unwrap()
    }

    async fn credential(
        &self,
        owner: Option<OrgId>,
        user: Option<Ulid>,
        kind: &str,
        allowed_provider: Option<&str>,
    ) -> CredentialId {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO credentials (id, owner_org, owner_user_id, name, credential_kind,
                                      allowed_provider, ciphertext, wrapped_dek, kek_id)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, 'kek')",
            to_uuid(id),
            owner.map(|org| to_uuid(org.ulid())),
            user.map(to_uuid),
            format!("cred-{id}"),
            kind,
            allowed_provider,
            b"c".as_slice(),
            b"w".as_slice()
        )
        .execute(&self.pool)
        .await
        .unwrap();
        CredentialId::new(id)
    }

    async fn tool_rows(&self) -> i64 {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM search_tools"#)
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }

    async fn revision(&self, org: Option<OrgId>) -> i64 {
        sqlx::query_scalar!(
            "SELECT revision FROM config_revision WHERE org_id IS NOT DISTINCT FROM $1",
            org.map(|org| to_uuid(org.ulid()))
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }
}

#[tokio::test]
async fn only_a_platform_admin_registers_a_global_tool_and_an_org_admin_only_its_own() {
    bounded(async {
        let env = env("search_register_rights").await;
        let denied = env
            .svc
            .create(&env.admin_a, request(None, "web", "brave"))
            .await;
        assert_eq!(denied.unwrap_err(), SearchToolError::Forbidden);
        let foreign = env
            .svc
            .create(&env.admin_a, request(Some(env.org_b()), "web", "brave"))
            .await;
        assert_eq!(foreign.unwrap_err(), SearchToolError::Forbidden);
        let own = env.private_a("web").await;
        assert_eq!(own.owner_org, Some(env.org_a()));
        let global = env.global("web").await;
        assert_eq!(global.owner_org, None);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_unserved_provider_and_secret_settings_are_refused_and_store_nothing() {
    bounded(async {
        let env = env("search_refusals").await;
        let unknown = env
            .svc
            .create(&env.platform, request(None, "web", "bing-but-not-served"))
            .await;
        assert_eq!(unknown.unwrap_err(), SearchToolError::UnknownProvider);
        let mut secret = request(None, "web", "brave");
        secret.params = params_of(json!({"api_key": "sk-live"}));
        let refused = env.svc.create(&env.platform, secret).await.unwrap_err();
        assert!(matches!(
            refused,
            SearchToolError::InvalidParams(ParamsInvalid::SecretKey(_))
        ));
        let bad_name = env
            .svc
            .create(&env.platform, request(None, "a/b", "brave"))
            .await;
        assert_eq!(bad_name.unwrap_err(), SearchToolError::InvalidName);
        assert_eq!(env.tool_rows().await, 0);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_credential_must_belong_to_the_tools_owner_and_allow_its_provider() {
    bounded(async {
        let env = env("search_credentials").await;
        let org_a_key = env
            .credential(Some(env.org_a()), None, "api_key", Some("perplexity"))
            .await;
        let org_b_key = env
            .credential(Some(env.org_b()), None, "api_key", None)
            .await;
        let platform_key = env.credential(None, None, "api_key", None).await;
        let personal = env
            .credential(Some(env.org_a()), Some(env.a.user), "api_key", None)
            .await;
        let wrong_kind = env.credential(Some(env.org_a()), None, "aws", None).await;
        let brave_only = env
            .credential(Some(env.org_a()), None, "api_key", Some("brave"))
            .await;

        let with = |owner: Option<OrgId>, provider: &str, credential: CredentialId| {
            let mut request = request(owner, "tool", provider);
            request.credential = Some(credential);
            request
        };
        let refused = |result: Result<StoredSearchTool, SearchToolError>| {
            assert_eq!(result.unwrap_err(), SearchToolError::CredentialNotUsable);
        };
        refused(
            env.svc
                .create(
                    &env.admin_a,
                    with(Some(env.org_a()), "perplexity", org_b_key),
                )
                .await,
        );
        refused(
            env.svc
                .create(
                    &env.admin_a,
                    with(Some(env.org_a()), "perplexity", platform_key),
                )
                .await,
        );
        refused(
            env.svc
                .create(&env.platform, with(None, "brave", org_a_key))
                .await,
        );
        refused(
            env.svc
                .create(
                    &env.admin_a,
                    with(Some(env.org_a()), "perplexity", personal),
                )
                .await,
        );
        refused(
            env.svc
                .create(
                    &env.admin_a,
                    with(Some(env.org_a()), "perplexity", wrong_kind),
                )
                .await,
        );
        refused(
            env.svc
                .create(
                    &env.admin_a,
                    with(Some(env.org_a()), "perplexity", brave_only),
                )
                .await,
        );
        assert_eq!(env.tool_rows().await, 0);

        let ok = env
            .svc
            .create(
                &env.admin_a,
                with(Some(env.org_a()), "perplexity", org_a_key),
            )
            .await
            .unwrap();
        assert_eq!(ok.credential, Some(org_a_key));
        let ok_global = env
            .svc
            .create(&env.platform, with(None, "brave", platform_key))
            .await
            .unwrap();
        assert_eq!(ok_global.credential, Some(platform_key));

        let moved = env
            .svc
            .update(
                &env.admin_a,
                ok.id,
                ok.version,
                SearchToolSettings {
                    provider: "perplexity".to_owned(),
                    credential: Some(org_b_key),
                    params: Map::new(),
                    info: Map::new(),
                    fallbacks: Vec::new(),
                },
            )
            .await;
        assert_eq!(moved.unwrap_err(), SearchToolError::CredentialNotUsable);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_name_is_unique_per_owner_and_an_org_may_reuse_a_global_name() {
    bounded(async {
        let env = env("search_names").await;
        env.global("web").await;
        env.private_a("web").await;
        let again = env
            .svc
            .create(
                &env.admin_a,
                request(Some(env.org_a()), "web", "perplexity"),
            )
            .await;
        assert_eq!(again.unwrap_err(), SearchToolError::Duplicate);
        let global_again = env
            .svc
            .create(&env.platform, request(None, "web", "brave"))
            .await;
        assert_eq!(global_again.unwrap_err(), SearchToolError::Duplicate);
        env.svc
            .create(&env.admin_b, request(Some(env.org_b()), "web", "brave"))
            .await
            .unwrap();
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_org_private_tool_shadows_a_granted_global_tool_of_the_same_name() {
    bounded(async {
        let env = env("search_shadowing").await;
        let global = env.global("web").await;
        let private = env.private_a("web").await;
        let before = env
            .svc
            .resolve_for_caller(env.scope_a(), &open(), "web")
            .await
            .unwrap();
        assert_eq!(before.id, private.id, "no grant: only the private tool");
        env.svc
            .grant(&env.platform, global.id, Grantee::Org(env.org_a()))
            .await
            .unwrap();
        let granted = env
            .svc
            .resolve_for_caller(env.scope_a(), &open(), "web")
            .await
            .unwrap();
        assert_eq!(
            granted.id, private.id,
            "the private tool wins over the grant"
        );
        let listed = env
            .svc
            .list_for_caller(env.scope_a(), &open())
            .await
            .unwrap();
        assert_eq!(
            listed.iter().map(|tool| tool.id).collect::<Vec<_>>(),
            vec![private.id],
            "a shadowed name is listed once"
        );
        env.svc.delete(&env.admin_a, private.id).await.unwrap();
        let falls_back = env
            .svc
            .resolve_for_caller(env.scope_a(), &open(), "web")
            .await
            .unwrap();
        assert_eq!(falls_back.id, global.id);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_tool_of_another_org_or_an_ungranted_global_tool_is_not_found() {
    bounded(async {
        let env = env("search_tenancy").await;
        let private = env.private_a("web").await;
        let global = env.global("shared").await;
        assert_eq!(
            env.svc.get(&env.admin_b, private.id).await.unwrap_err(),
            SearchToolError::NotFound
        );
        assert_eq!(
            env.svc
                .resolve_for_caller(env.scope_b(), &open(), "web")
                .await
                .unwrap_err(),
            SearchToolError::NotFound
        );
        assert_eq!(
            env.svc
                .update(
                    &env.admin_b,
                    private.id,
                    private.version,
                    SearchToolSettings {
                        provider: "brave".to_owned(),
                        credential: None,
                        params: Map::new(),
                        info: Map::new(),
                        fallbacks: Vec::new(),
                    },
                )
                .await
                .unwrap_err(),
            SearchToolError::NotFound
        );
        assert_eq!(
            env.svc.delete(&env.admin_b, private.id).await.unwrap_err(),
            SearchToolError::NotFound
        );
        assert_eq!(
            env.svc
                .grant(&env.platform, private.id, Grantee::Org(env.org_b()))
                .await
                .unwrap_err(),
            SearchToolError::NotFound,
            "a private tool is never granted to another organization"
        );
        assert_eq!(
            env.svc.get(&env.admin_b, global.id).await.unwrap_err(),
            SearchToolError::NotFound,
            "an ungranted global tool is hidden from an org admin"
        );
        env.svc
            .grant(&env.platform, global.id, Grantee::Org(env.org_b()))
            .await
            .unwrap();
        assert_eq!(
            env.svc.get(&env.admin_b, global.id).await.unwrap().id,
            global.id
        );
        assert_eq!(
            env.svc
                .update(
                    &env.admin_b,
                    global.id,
                    global.version,
                    SearchToolSettings {
                        provider: "brave".to_owned(),
                        credential: None,
                        params: Map::new(),
                        info: Map::new(),
                        fallbacks: Vec::new(),
                    },
                )
                .await
                .unwrap_err(),
            SearchToolError::Forbidden,
            "a granted global tool is readable, not writable"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_org_admin_list_and_read_agree_on_granted_global_tools() {
    bounded(async {
        let env = env("search_list_get_agree").await;
        let private = env.private_a("web").await;
        let granted = env.global("shared").await;
        let ungranted = env.global("hidden").await;
        env.svc
            .grant(&env.platform, granted.id, Grantee::Org(env.org_a()))
            .await
            .unwrap();
        for (who, reader, expected) in [
            ("admin_a", &env.admin_a, vec![private.id, granted.id]),
            ("admin_b", &env.admin_b, Vec::new()),
            (
                "platform",
                &env.platform,
                vec![private.id, granted.id, ungranted.id],
            ),
        ] {
            let mut listed: Vec<_> = env
                .svc
                .list(reader)
                .await
                .unwrap()
                .into_iter()
                .map(|tool| tool.id)
                .collect();
            listed.sort();
            let mut expected = expected;
            expected.sort();
            assert_eq!(listed, expected, "{who}");
            for id in [private.id, granted.id, ungranted.id] {
                let read = env.svc.get(reader, id).await;
                assert_eq!(read.is_ok(), listed.contains(&id), "{who}: {id}");
                if !listed.contains(&id) {
                    assert_eq!(read.unwrap_err(), SearchToolError::NotFound, "{who}: {id}");
                }
            }
        }
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_callers_allowance_decides_which_tools_resolve_and_list() {
    bounded(async {
        let env = env("search_allowance").await;
        let web = env.private_a("web").await;
        env.private_a("news").await;
        let only_web = SearchToolAllowance::from_layers([vec!["web".to_owned()]], false);
        let resolved = env
            .svc
            .resolve_for_caller(env.scope_a(), &only_web, "web")
            .await
            .unwrap();
        assert_eq!(resolved.id, web.id);
        assert_eq!(
            env.svc
                .resolve_for_caller(env.scope_a(), &only_web, "news")
                .await
                .unwrap_err(),
            SearchToolError::NotFound
        );
        let listed = env
            .svc
            .list_for_caller(env.scope_a(), &only_web)
            .await
            .unwrap();
        assert_eq!(listed.len(), 1);
        let nothing = env
            .svc
            .list_for_caller(env.scope_a(), &SearchToolAllowance::deny_all())
            .await
            .unwrap();
        assert!(nothing.is_empty());
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn writes_bump_the_config_revision_of_their_scope_and_delete_drops_the_grants() {
    bounded(async {
        let env = env("search_revisions").await;
        let (global_before, a_before, b_before) = (
            env.revision(None).await,
            env.revision(Some(env.org_a())).await,
            env.revision(Some(env.org_b())).await,
        );
        let private = env.private_a("web").await;
        assert!(env.revision(Some(env.org_a())).await > a_before);
        assert_eq!(env.revision(Some(env.org_b())).await, b_before);
        assert_eq!(env.revision(None).await, global_before);

        let global = env.global("shared").await;
        assert!(env.revision(None).await > global_before);
        let b_mid = env.revision(Some(env.org_b())).await;
        let grant = env
            .svc
            .grant(&env.platform, global.id, Grantee::Org(env.org_b()))
            .await
            .unwrap();
        assert!(
            env.revision(Some(env.org_b())).await > b_mid,
            "a grant reaches the grantee"
        );
        assert_eq!(
            env.svc
                .grants(&env.platform, global.id)
                .await
                .unwrap()
                .len(),
            1
        );
        let a_mid = env.revision(Some(env.org_a())).await;
        env.svc
            .update(
                &env.admin_a,
                private.id,
                private.version,
                SearchToolSettings {
                    provider: "perplexity".to_owned(),
                    credential: None,
                    params: params_of(json!({"country": "us"})),
                    info: Map::new(),
                    fallbacks: Vec::new(),
                },
            )
            .await
            .unwrap();
        assert!(env.revision(Some(env.org_a())).await > a_mid);

        let b_before_delete = env.revision(Some(env.org_b())).await;
        env.svc.delete(&env.platform, global.id).await.unwrap();
        assert!(
            env.revision(Some(env.org_b())).await > b_before_delete,
            "deleting a granted tool reaches its grantees"
        );
        let leftover = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM grants WHERE search_tool_id = $1"#,
            to_uuid(global.id.ulid())
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert_eq!(leftover, 0);
        assert_eq!(
            env.svc.get(&env.platform, global.id).await.unwrap_err(),
            SearchToolError::NotFound
        );
        assert_eq!(
            env.svc
                .revoke_grant(&env.platform, private.id, grant)
                .await
                .unwrap_err(),
            SearchToolError::NotFound
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_update_needs_the_version_it_was_read_at() {
    bounded(async {
        let env = env("search_versions").await;
        let tool = env.private_a("web").await;
        let settings = SearchToolSettings {
            provider: "perplexity".to_owned(),
            credential: None,
            params: Map::new(),
            info: Map::new(),
            fallbacks: Vec::new(),
        };
        let next = env
            .svc
            .update(&env.admin_a, tool.id, tool.version, settings.clone())
            .await
            .unwrap();
        assert_eq!(next, tool.version + 1);
        let stale = env
            .svc
            .update(&env.admin_a, tool.id, tool.version, settings)
            .await;
        assert_eq!(stale.unwrap_err(), SearchToolError::VersionConflict);
        let missing = env
            .svc
            .get(&env.admin_a, SearchToolId::new(Ulid::new()))
            .await;
        assert_eq!(missing.unwrap_err(), SearchToolError::NotFound);
        env.close().await;
    })
    .await;
}

fn with_fallbacks(mut request: CreateSearchTool, fallbacks: &[&str]) -> CreateSearchTool {
    request.fallbacks = fallbacks.iter().map(|name| (*name).to_owned()).collect();
    request
}

fn settings_with_fallbacks(fallbacks: &[&str]) -> SearchToolSettings {
    SearchToolSettings {
        provider: "perplexity".to_owned(),
        credential: None,
        params: Map::new(),
        info: Map::new(),
        fallbacks: fallbacks.iter().map(|name| (*name).to_owned()).collect(),
    }
}

#[tokio::test]
async fn fallbacks_of_the_same_owner_are_kept_in_order_on_create_and_update() {
    bounded(async {
        let env = env("search_fallbacks_kept").await;
        env.private_a("first").await;
        env.private_a("second").await;
        let tool = env
            .svc
            .create(
                &env.admin_a,
                with_fallbacks(
                    request(Some(env.org_a()), "main", "perplexity"),
                    &["second", "first"],
                ),
            )
            .await
            .unwrap();
        assert_eq!(tool.fallbacks, ["second", "first"]);
        let next = env
            .svc
            .update(
                &env.admin_a,
                tool.id,
                tool.version,
                settings_with_fallbacks(&["first"]),
            )
            .await
            .unwrap();
        let read = env.svc.get(&env.admin_a, tool.id).await.unwrap();
        assert_eq!(read.fallbacks, ["first"]);
        assert_eq!(read.version, next);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn fallbacks_naming_an_unknown_tool_or_another_orgs_tool_are_refused_and_nothing_is_written()
{
    bounded(async {
        let env = env("search_fallbacks_unknown").await;
        env.svc
            .create(
                &env.admin_b,
                request(Some(env.org_b()), "theirs", "perplexity"),
            )
            .await
            .unwrap();
        env.global("shared").await;
        for fallbacks in [["missing"], ["theirs"], ["shared"]] {
            let refused = env
                .svc
                .create(
                    &env.admin_a,
                    with_fallbacks(request(Some(env.org_a()), "main", "perplexity"), &fallbacks),
                )
                .await;
            assert_eq!(
                refused.unwrap_err(),
                SearchToolError::InvalidFallbacks(FallbacksInvalid::Unknown),
                "{fallbacks:?}"
            );
        }
        let listed = env.svc.list(&env.admin_a).await.unwrap();
        assert!(listed.iter().all(|tool| tool.name != "main"), "{listed:?}");
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_self_reference_a_repeated_name_or_a_list_over_the_limit_is_refused_and_never_trimmed() {
    bounded(async {
        let env = env("search_fallbacks_list").await;
        for name in ["f1", "f2", "f3", "f4"] {
            env.private_a(name).await;
        }
        let create = |fallbacks: &[&str]| {
            with_fallbacks(request(Some(env.org_a()), "main", "perplexity"), fallbacks)
        };
        let cases = [
            (create(&["main"]), FallbacksInvalid::SelfReference),
            (create(&["f1", "f1"]), FallbacksInvalid::Duplicate),
            (
                create(&["f1", "f2", "f3", "f4"]),
                FallbacksInvalid::TooMany(3),
            ),
            (create(&["not a name"]), FallbacksInvalid::InvalidName),
        ];
        for (request, expected) in cases {
            let refused = env.svc.create(&env.admin_a, request).await;
            assert_eq!(
                refused.unwrap_err(),
                SearchToolError::InvalidFallbacks(expected)
            );
        }
        let tool = env.private_a("main").await;
        let refused = env
            .svc
            .update(
                &env.admin_a,
                tool.id,
                tool.version,
                settings_with_fallbacks(&["main"]),
            )
            .await;
        assert_eq!(
            refused.unwrap_err(),
            SearchToolError::InvalidFallbacks(FallbacksInvalid::SelfReference)
        );
        let limited = SearchToolService::new(
            PgSearchToolRepo::new(&env.pools),
            UlidGen,
            BTreeSet::from(["perplexity".to_owned()]),
        )
        .with_max_fallbacks(1);
        let refused = limited
            .update(
                &env.admin_a,
                tool.id,
                tool.version,
                settings_with_fallbacks(&["f1", "f2"]),
            )
            .await;
        assert_eq!(
            refused.unwrap_err(),
            SearchToolError::InvalidFallbacks(FallbacksInvalid::TooMany(1))
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_update_that_closes_a_cycle_through_other_tools_is_refused() {
    bounded(async {
        let env = env("search_fallbacks_cycle").await;
        let a = env.private_a("a").await;
        env.svc
            .create(
                &env.admin_a,
                with_fallbacks(request(Some(env.org_a()), "b", "perplexity"), &["a"]),
            )
            .await
            .unwrap();
        env.svc
            .create(
                &env.admin_a,
                with_fallbacks(request(Some(env.org_a()), "c", "perplexity"), &["b"]),
            )
            .await
            .unwrap();
        let refused = env
            .svc
            .update(
                &env.admin_a,
                a.id,
                a.version,
                settings_with_fallbacks(&["c"]),
            )
            .await;
        assert_eq!(
            refused.unwrap_err(),
            SearchToolError::InvalidFallbacks(FallbacksInvalid::Cycle)
        );
        let unchanged = env.svc.get(&env.admin_a, a.id).await.unwrap();
        assert!(unchanged.fallbacks.is_empty());
        assert_eq!(unchanged.version, a.version);
        env.close().await;
    })
    .await;
}

fn team_actor(user: Ulid, role: Role, team: Ulid) -> Actor {
    actor(
        user,
        RoleGrant {
            role,
            scope: RoleScope::Team(TeamId::new(team)),
        },
    )
}

/// Ruling 86: a team member lists the tools its team can see (its organization's own, and the
/// global ones granted to its organization or its team), never those of another team or
/// organization, and only with the fields needed to call one. Writes stay refused, a viewer reads
/// nothing.
#[tokio::test]
async fn a_member_lists_only_its_teams_tools_with_callable_fields_and_writes_nothing() {
    bounded(async {
        let env = env("search_member_list").await;
        let own = env.private_a("web").await;
        let to_org = env.global("org-wide").await;
        let to_team = env.global("team-only").await;
        let to_other_team = env.global("other-team").await;
        let to_other_org = env.global("other-org").await;
        let ungranted = env.global("ungranted").await;
        let elsewhere = env
            .svc
            .create(&env.admin_b, request(Some(env.org_b()), "b-web", "brave"))
            .await
            .unwrap();
        let sibling = Ulid::new();
        sqlx::query!(
            "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, 't')",
            to_uuid(sibling),
            to_uuid(env.a.org)
        )
        .execute(&env.pool)
        .await
        .unwrap();
        for (tool, grantee) in [
            (&to_org, Grantee::Org(env.org_a())),
            (&to_team, Grantee::Team(TeamId::new(env.a.team))),
            (&to_other_team, Grantee::Team(TeamId::new(sibling))),
            (&to_other_org, Grantee::Org(env.org_b())),
        ] {
            env.svc
                .grant(&env.platform, tool.id, grantee)
                .await
                .unwrap();
        }
        let names = |tools: &[litellm_app::inference::search::CallableSearchTool]| {
            let mut names: Vec<String> = tools.iter().map(|tool| tool.name.clone()).collect();
            names.sort();
            names
        };
        let member = team_actor(env.a.user, Role::Member, env.a.team);
        let listed = env.svc.list_callable(&member).await.unwrap();
        assert_eq!(names(&listed), ["org-wide", "team-only", "web"]);
        let mine = listed.iter().find(|tool| tool.id == own.id).unwrap();
        assert_eq!(
            (mine.owner_org, mine.provider.as_str()),
            (Some(env.org_a()), "perplexity")
        );
        let team_admin = team_actor(env.a.user, Role::TeamAdmin, env.a.team);
        assert_eq!(
            names(&env.svc.list_callable(&team_admin).await.unwrap()),
            ["org-wide", "team-only", "web"]
        );
        let sibling_member = team_actor(env.a.user, Role::Member, sibling);
        assert_eq!(
            names(&env.svc.list_callable(&sibling_member).await.unwrap()),
            ["org-wide", "other-team", "web"],
            "another team of the same organization never sees team-only"
        );
        let member_b = team_actor(env.b.user, Role::Member, env.b.team);
        assert_eq!(
            names(&env.svc.list_callable(&member_b).await.unwrap()),
            ["b-web", "other-org"]
        );
        assert_eq!(
            names(&env.svc.list_callable(&env.admin_a).await.unwrap()),
            ["org-wide", "web"],
            "an org admin sees its organization's scope"
        );
        assert_eq!(env.svc.list_callable(&env.platform).await.unwrap().len(), 7);
        let viewer = team_actor(env.a.user, Role::Viewer, env.a.team);
        assert_eq!(
            env.svc.list_callable(&viewer).await.unwrap_err(),
            SearchToolError::Forbidden
        );
        for caller in [&member, &team_admin] {
            assert_eq!(
                env.svc
                    .create(caller, request(Some(env.org_a()), "mine", "brave"))
                    .await
                    .unwrap_err(),
                SearchToolError::Forbidden
            );
            assert!(env.svc.delete(caller, own.id).await.is_err());
            assert!(
                env.svc
                    .update(
                        caller,
                        own.id,
                        own.version,
                        SearchToolSettings {
                            provider: "brave".to_owned(),
                            credential: None,
                            params: Map::new(),
                            info: Map::new(),
                            fallbacks: Vec::new(),
                        },
                    )
                    .await
                    .is_err()
            );
        }
        for hidden in [ungranted.id, elsewhere.id] {
            assert!(listed.iter().all(|tool| tool.id != hidden));
        }
        env.close().await;
    })
    .await;
}
