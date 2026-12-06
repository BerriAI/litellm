//! Sandbox profile and tool management (plan P9 Task 20, design §8.23.6) on real PostgreSQL: who
//! may register, derive, see and grant, the price override revisions a price change publishes, and
//! what a tool may store.

use std::collections::BTreeSet;
use std::time::Duration;

use litellm_app::UlidGen;
use litellm_app::sandbox::session::DEFAULT_SESSION_TTL;
use litellm_app::sandbox::{
    CreateTool, DeriveProfile, Grantee, RegisterProfile, SandboxError, SandboxProfileService,
};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{OrgId, SandboxProfileId, UserId};
use litellm_domain::sandbox::harness::Harness;
use litellm_domain::sandbox::profile::{
    Backend, DeriveError, DeriveRequest, EgressPolicy, ImageDigest, ProfileInvalid, SandboxPrice,
    SandboxProfile,
};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::sandbox_profiles::PgSandboxProfileRepo;
use litellm_ports::tenancy::Actor;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::{Map, Value, json};
use sqlx::PgPool;
use ulid::Ulid;

use crate::support::bounded;

type Svc = SandboxProfileService<PgSandboxProfileRepo, UlidGen>;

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
        application_name: "litellm-test-sandbox-profiles".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let a = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let b = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let svc = SandboxProfileService::new(
        PgSandboxProfileRepo::new(&pools),
        UlidGen,
        DEFAULT_SESSION_TTL,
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

    async fn newest_revision(&self) -> (i64, Value) {
        let row = sqlx::query!(
            "SELECT revision, content FROM price_override_versions ORDER BY revision DESC LIMIT 1"
        )
        .fetch_one(&self.pool)
        .await
        .unwrap();
        (row.revision, row.content)
    }

    async fn global(&self, name: &str) -> SandboxProfileId {
        self.svc
            .register(
                &self.platform,
                RegisterProfile {
                    owner_org: None,
                    name: name.to_owned(),
                    profile: base(),
                },
            )
            .await
            .unwrap()
            .id
    }

    async fn grant_to_a(&self, profile: SandboxProfileId) {
        self.svc
            .grant(&self.platform, profile, Grantee::Org(self.org_a()))
            .await
            .unwrap();
    }

    async fn derive(
        &self,
        profile: SandboxProfileId,
        name: &str,
        request: DeriveRequest,
    ) -> Result<SandboxProfileId, SandboxError> {
        self.svc
            .derive(
                &self.admin_a,
                DeriveProfile {
                    owner_org: self.org_a(),
                    parent: profile,
                    name: name.to_owned(),
                    request,
                },
            )
            .await
            .map(|stored| stored.id)
    }
}

fn dec(text: &str) -> Decimal {
    Decimal::from_str_exact(text).unwrap()
}

fn base() -> SandboxProfile {
    SandboxProfile {
        backend: Backend::Kubernetes,
        image: Some(ImageDigest::parse(&format!("sha256:{}", "ab".repeat(32))).unwrap()),
        cpu: Some(dec("4")),
        memory_mib: Some(8192),
        disk_mib: Some(20_480),
        pids: Some(512),
        max_session_seconds: 7200,
        max_turn_seconds: 600,
        egress: EgressPolicy::DenyAllExceptGateway,
        allowed_harnesses: BTreeSet::from([Harness::ClaudeCode, Harness::Codex]),
        price: SandboxPrice {
            per_second: dec("0.001"),
            per_session: dec("0.5"),
        },
    }
}

/// A derive request that keeps every setting of the parent `base()` and restates its price.
fn keep() -> DeriveRequest {
    DeriveRequest {
        image: None,
        cpu: None,
        memory_mib: None,
        disk_mib: None,
        pids: None,
        max_session_seconds: None,
        max_turn_seconds: None,
        egress: None,
        allowed_harnesses: None,
        price: base().price,
    }
}

fn entry_in(content: &Value, id: SandboxProfileId) -> Option<Value> {
    content["model_price_overrides"]
        .get(format!("sandbox_profile/{id}"))
        .cloned()
}

#[tokio::test]
async fn sandbox_profile_max_session_seconds_above_the_session_ttl_is_refused() {
    bounded(async {
        let env = env("sandbox_profile_session_ttl").await;
        let parent = env.global("roomy").await;
        env.grant_to_a(parent).await;
        let short = SandboxProfileService::new(
            PgSandboxProfileRepo::new(&env.pools),
            UlidGen,
            Duration::from_secs(7199),
        );
        let refused = SandboxError::InvalidProfile(ProfileInvalid::SessionLongerThanTtl {
            ttl_secs: 7199,
        });
        let request = |name: &str, profile: SandboxProfile| RegisterProfile {
            owner_org: None,
            name: name.to_owned(),
            profile,
        };

        assert_eq!(
            short
                .register(&env.platform, request("long", base()))
                .await
                .unwrap_err(),
            refused
        );
        let derived = short
            .derive(
                &env.admin_a,
                DeriveProfile {
                    owner_org: env.org_a(),
                    parent,
                    name: "kept".to_owned(),
                    request: keep(),
                },
            )
            .await;
        assert_eq!(derived.unwrap_err(), refused);
        let mut fits = base();
        fits.max_session_seconds = 7199;
        let stored = short
            .register(&env.platform, request("fits", fits))
            .await
            .unwrap();
        let updated = short
            .update(&env.platform, stored.id, stored.version, base())
            .await;
        assert_eq!(updated.unwrap_err(), refused);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn org_admin_cannot_register_an_image() {
    bounded(async {
        let env = env("sandbox_register_rights").await;
        let request = RegisterProfile {
            owner_org: Some(env.org_a()),
            name: "mine".to_owned(),
            profile: base(),
        };
        let denied = env.svc.register(&env.admin_a, request.clone()).await;
        assert_eq!(denied.unwrap_err(), SandboxError::Forbidden);
        let global = RegisterProfile {
            owner_org: None,
            ..request.clone()
        };
        assert_eq!(
            env.svc.register(&env.admin_a, global).await.unwrap_err(),
            SandboxError::Forbidden
        );
        let registered = env.svc.register(&env.platform, request).await.unwrap();
        assert_eq!(registered.owner_org, Some(env.org_a()));

        let mut other_image = base();
        other_image.image =
            Some(ImageDigest::parse(&format!("sha256:{}", "cd".repeat(32))).unwrap());
        let swapped = env
            .svc
            .update(
                &env.admin_a,
                registered.id,
                registered.version,
                other_image.clone(),
            )
            .await;
        assert_eq!(swapped.unwrap_err(), SandboxError::Forbidden);
        env.svc
            .update(
                &env.platform,
                registered.id,
                registered.version,
                other_image,
            )
            .await
            .unwrap();
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn global_profile_is_usable_by_an_org_only_with_a_grant() {
    bounded(async {
        let env = env("sandbox_grant_visibility").await;
        let id = env.global("shared").await;
        assert_eq!(
            env.svc.get(&env.admin_a, id).await.unwrap_err(),
            SandboxError::NotFound
        );
        assert!(env.svc.list(&env.admin_a).await.unwrap().is_empty());
        assert_eq!(
            env.derive(id, "mine", keep()).await.unwrap_err(),
            SandboxError::NotFound
        );
        assert_eq!(
            env.svc
                .grant(&env.admin_a, id, Grantee::Org(env.org_a()))
                .await
                .unwrap_err(),
            SandboxError::NotFound
        );

        let grant = env
            .svc
            .grant(&env.platform, id, Grantee::Org(env.org_a()))
            .await
            .unwrap();
        assert_eq!(env.svc.get(&env.admin_a, id).await.unwrap().id, id);
        assert_eq!(env.svc.list(&env.admin_a).await.unwrap().len(), 1);
        assert_eq!(
            env.svc.get(&env.admin_b, id).await.unwrap_err(),
            SandboxError::NotFound
        );
        assert!(env.svc.list(&env.admin_b).await.unwrap().is_empty());
        let seen = env.svc.grants(&env.admin_a, id).await.unwrap();
        assert_eq!(seen.len(), 1);
        env.svc
            .grant(&env.platform, id, Grantee::Org(env.org_b()))
            .await
            .unwrap();
        assert_eq!(env.svc.grants(&env.admin_a, id).await.unwrap().len(), 1);
        assert_eq!(env.svc.grants(&env.platform, id).await.unwrap().len(), 2);

        assert_eq!(
            env.svc
                .revoke_grant(&env.admin_a, id, grant)
                .await
                .unwrap_err(),
            SandboxError::Forbidden
        );
        env.svc
            .revoke_grant(&env.platform, id, grant)
            .await
            .unwrap();
        assert_eq!(
            env.svc.get(&env.admin_a, id).await.unwrap_err(),
            SandboxError::NotFound
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn another_orgs_profile_is_absent_from_the_list_and_404_on_get() {
    bounded(async {
        let env = env("sandbox_profile_other_org").await;
        let parent = env.global("shared").await;
        env.grant_to_a(parent).await;
        let mine = env.derive(parent, "mine", keep()).await.unwrap();
        let listed = |profiles: Vec<litellm_ports::platform::StoredSandboxProfile>| {
            profiles
                .into_iter()
                .map(|profile| profile.id)
                .collect::<BTreeSet<_>>()
        };
        assert_eq!(
            listed(env.svc.list(&env.admin_a).await.unwrap()),
            BTreeSet::from([parent, mine])
        );
        assert!(
            env.svc.list(&env.admin_b).await.unwrap().is_empty(),
            "org B lists neither org A's profile nor a global profile not granted to it"
        );
        for id in [parent, mine] {
            assert_eq!(
                env.svc.get(&env.admin_b, id).await.unwrap_err(),
                SandboxError::NotFound
            );
        }
        assert_eq!(
            listed(env.svc.list(&env.platform).await.unwrap()),
            BTreeSet::from([parent, mine])
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_org_admin_who_is_also_a_team_admin_elsewhere_lists_the_profiles_it_can_get() {
    bounded(async {
        let env = env("sandbox_profile_mixed_scope").await;
        let parent = env.global("shared").await;
        env.grant_to_a(parent).await;
        let mine = env.derive(parent, "mine", keep()).await.unwrap();
        let mixed = Actor {
            subject: Subject {
                caller: Caller::Session {
                    user: UserId::new(env.a.user),
                },
                grants: vec![
                    RoleGrant {
                        role: Role::OrgAdmin,
                        scope: RoleScope::Org(env.org_a()),
                    },
                    RoleGrant {
                        role: Role::TeamAdmin,
                        scope: RoleScope::Team(litellm_domain::ids::TeamId::new(env.b.team)),
                    },
                ],
            },
            audit_id: "mixed".to_owned(),
        };
        let listed: BTreeSet<_> = env
            .svc
            .list(&mixed)
            .await
            .unwrap()
            .into_iter()
            .map(|profile| profile.id)
            .collect();
        assert_eq!(listed, BTreeSet::from([parent, mine]), "ruling 139: the union reach");
        for id in [parent, mine] {
            assert_eq!(env.svc.get(&mixed, id).await.unwrap().id, id);
        }
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_derived_profile_tightens_and_keeps_tightening_when_the_parent_changes() {
    bounded(async {
        let env = env("sandbox_derive_service").await;
        let parent = env.global("parent").await;
        env.grant_to_a(parent).await;
        let loose = env
            .derive(
                parent,
                "loose",
                DeriveRequest {
                    cpu: Some(dec("8")),
                    ..keep()
                },
            )
            .await;
        assert_eq!(
            loose.unwrap_err(),
            SandboxError::NotTightening(DeriveError::Exceeds("cpu"))
        );
        let child = env
            .derive(
                parent,
                "child",
                DeriveRequest {
                    cpu: Some(dec("2")),
                    allowed_harnesses: Some(BTreeSet::from([Harness::Codex])),
                    ..keep()
                },
            )
            .await
            .unwrap();
        let stored = env.svc.get(&env.admin_a, child).await.unwrap();
        assert_eq!(stored.parent, Some(parent));
        assert_eq!(stored.owner_org, Some(env.org_a()));
        assert_eq!(stored.profile.image, base().image);
        assert_eq!(
            env.derive(parent, "child", keep()).await.unwrap_err(),
            SandboxError::Duplicate
        );

        let current = env.svc.get(&env.platform, parent).await.unwrap();
        let mut lowered = current.profile.clone();
        lowered.cpu = Some(dec("1"));
        let refused = env
            .svc
            .update(&env.platform, parent, current.version, lowered)
            .await;
        assert_eq!(
            refused.unwrap_err(),
            SandboxError::NotTightening(DeriveError::Exceeds("cpu"))
        );
        let mut dropped = current.profile.clone();
        dropped.allowed_harnesses = BTreeSet::from([Harness::ClaudeCode]);
        let refused = env
            .svc
            .update(&env.platform, parent, current.version, dropped)
            .await;
        assert_eq!(
            refused.unwrap_err(),
            SandboxError::NotTightening(DeriveError::HarnessNotSubset)
        );
        let mut roomier = current.profile.clone();
        roomier.cpu = Some(dec("2"));
        env.svc
            .update(&env.platform, parent, current.version, roomier)
            .await
            .unwrap();

        let child_now = env.svc.get(&env.admin_a, child).await.unwrap();
        let mut grown = child_now.profile.clone();
        grown.memory_mib = Some(16_384);
        let refused = env
            .svc
            .update(&env.admin_a, child, child_now.version, grown)
            .await;
        assert_eq!(
            refused.unwrap_err(),
            SandboxError::NotTightening(DeriveError::Exceeds("memory_mib"))
        );
        let stale = env
            .svc
            .update(
                &env.admin_a,
                child,
                child_now.version + 7,
                child_now.profile,
            )
            .await;
        assert_eq!(stale.unwrap_err(), SandboxError::VersionConflict);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn price_change_publishes_a_new_override_revision_in_the_same_transaction() {
    bounded(async {
        let env = env("sandbox_price_revision").await;
        let (before, _) = env.newest_revision().await;
        let id = env.global("priced").await;
        let (created, content) = env.newest_revision().await;
        assert_eq!(created, before + 1);
        let entry = entry_in(&content, id).unwrap();
        assert_eq!(
            entry["sandbox_cost_per_second"]
                .to_string()
                .parse::<Decimal>()
                .unwrap(),
            dec("0.001")
        );
        assert_eq!(
            entry["sandbox_cost_per_session"]
                .to_string()
                .parse::<Decimal>()
                .unwrap(),
            dec("0.5")
        );

        let current = env.svc.get(&env.platform, id).await.unwrap();
        let mut same_price = current.profile.clone();
        same_price.cpu = Some(dec("3"));
        env.svc
            .update(&env.platform, id, current.version, same_price)
            .await
            .unwrap();
        assert_eq!(env.newest_revision().await.0, created);

        let current = env.svc.get(&env.platform, id).await.unwrap();
        let mut dearer = current.profile.clone();
        dearer.price.per_second = dec("0.004");
        let stale = env
            .svc
            .update(&env.platform, id, current.version + 1, dearer.clone())
            .await;
        assert_eq!(stale.unwrap_err(), SandboxError::VersionConflict);
        assert_eq!(env.newest_revision().await.0, created);
        env.svc
            .update(&env.platform, id, current.version, dearer)
            .await
            .unwrap();
        let (updated, content) = env.newest_revision().await;
        assert_eq!(updated, created + 1);
        let entry = entry_in(&content, id).unwrap();
        assert_eq!(
            entry["sandbox_cost_per_second"]
                .to_string()
                .parse::<Decimal>()
                .unwrap(),
            dec("0.004")
        );

        let rejected = env
            .svc
            .register(
                &env.platform,
                RegisterProfile {
                    owner_org: None,
                    name: "priced".to_owned(),
                    profile: base(),
                },
            )
            .await;
        assert_eq!(rejected.unwrap_err(), SandboxError::Duplicate);
        assert_eq!(env.newest_revision().await.0, updated);

        env.svc.delete(&env.platform, id).await.unwrap();
        let (deleted, content) = env.newest_revision().await;
        assert_eq!(deleted, updated + 1);
        assert_eq!(entry_in(&content, id), None);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn admitted_session_keeps_the_price_it_was_admitted_with() {
    bounded(async {
        let env = env("sandbox_admitted_price").await;
        let id = env.global("metered").await;
        let admitted = env.svc.admit_price(id).await.unwrap();
        assert_eq!(admitted.price, base().price);

        let current = env.svc.get(&env.platform, id).await.unwrap();
        let mut dearer = current.profile.clone();
        dearer.price = SandboxPrice {
            per_second: dec("0.009"),
            per_session: dec("2"),
        };
        env.svc
            .update(&env.platform, id, current.version, dearer.clone())
            .await
            .unwrap();

        let kept = env.svc.price_at(admitted.revision, id).await.unwrap();
        assert_eq!(kept, admitted);
        let fresh = env.svc.admit_price(id).await.unwrap();
        assert_eq!(fresh.price, dearer.price);
        assert!(fresh.revision > admitted.revision);

        env.svc.delete(&env.platform, id).await.unwrap();
        assert_eq!(
            env.svc.price_at(admitted.revision, id).await.unwrap(),
            admitted
        );
        assert_eq!(env.svc.price_at(fresh.revision, id).await.unwrap(), fresh);
        assert!(env.svc.admit_price(id).await.is_err());
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_explicit_zero_price_is_published_at_zero_so_usage_is_metered() {
    bounded(async {
        let env = env("sandbox_explicit_zero").await;
        let mut free = base();
        free.price = SandboxPrice {
            per_second: Decimal::ZERO,
            per_session: Decimal::ZERO,
        };
        let id = env
            .svc
            .register(
                &env.platform,
                RegisterProfile {
                    owner_org: None,
                    name: "free".to_owned(),
                    profile: free,
                },
            )
            .await
            .unwrap()
            .id;
        let admitted = env.svc.admit_price(id).await.unwrap();
        assert_eq!(admitted.price.per_second, Decimal::ZERO);
        assert_eq!(admitted.price.per_session, Decimal::ZERO);
        env.close().await;
    })
    .await;
}

/// Ruling 121: a profile row without a price cannot be stored, so no profile is ever read as a 0
/// it never stated; the database refuses a NULL price on insert and on update.
#[tokio::test]
async fn a_profile_row_without_a_price_is_refused_by_the_database() {
    bounded(async {
        let env = env("sandbox_price_not_null").await;
        let id = env.global("priced").await;
        let cleared = sqlx::query!(
            "UPDATE sandbox_profiles SET price_per_second = NULL, price_per_session = NULL WHERE id = $1",
            to_uuid(id.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap_err();
        assert_eq!(
            cleared
                .as_database_error()
                .and_then(|error| error.code())
                .as_deref(),
            Some("23502"),
            "a NULL price is a not-null violation: {cleared}"
        );
        let unpriced = sqlx::query!(
            "INSERT INTO sandbox_profiles (id, name, backend, max_session_seconds, max_turn_seconds)
             VALUES ($1, 'unpriced', 'docker', 60, 30)",
            to_uuid(Ulid::new())
        )
        .execute(&env.pool)
        .await
        .unwrap_err();
        assert_eq!(
            unpriced
                .as_database_error()
                .and_then(|error| error.code())
                .as_deref(),
            Some("23502"),
            "a row that states no price is a not-null violation: {unpriced}"
        );
        assert_eq!(env.svc.admit_price(id).await.unwrap().price, base().price);
        env.close().await;
    })
    .await;
}

fn tool_request(owner: Option<OrgId>, name: &str, profile: SandboxProfileId) -> CreateTool {
    CreateTool {
        owner_org: owner,
        name: name.to_owned(),
        backend: Backend::Kubernetes,
        profile,
        config: Map::new(),
        enabled: true,
    }
}

#[tokio::test]
async fn sandbox_tool_backend_credentials_are_never_returned_by_the_api() {
    bounded(async {
        let env = env("sandbox_tool_credentials").await;
        let profile = env.global("tools").await;
        let mut hostile = tool_request(None, "interp", profile);
        hostile.config = json!({"template": "code-interpreter-v1", "api_key": "sk-live-canary"})
            .as_object()
            .unwrap()
            .clone();
        let refused = env.svc.create_tool(&env.platform, hostile).await;
        assert!(matches!(
            refused.unwrap_err(),
            SandboxError::InvalidToolConfig(_)
        ));
        assert!(env.svc.list_tools(&env.platform).await.unwrap().is_empty());

        let mut good = tool_request(None, "interp", profile);
        good.config = json!({"template": "code-interpreter-v1", "timeout_seconds": 900})
            .as_object()
            .unwrap()
            .clone();
        let tool = env.svc.create_tool(&env.platform, good).await.unwrap();
        let shown = env.svc.get_tool(&env.platform, tool.id).await.unwrap();
        assert_eq!(
            Value::Object(shown.config.clone()),
            json!({"template": "code-interpreter-v1", "timeout_seconds": 900})
        );
        let hostile_update = json!({"headers": {"authorization": "Bearer sk-live-canary"}});
        let refused = env
            .svc
            .update_tool(
                &env.platform,
                tool.id,
                shown.version,
                hostile_update.as_object().unwrap().clone(),
                true,
            )
            .await;
        assert!(matches!(
            refused.unwrap_err(),
            SandboxError::InvalidToolConfig(_)
        ));
        let stored: Value = sqlx::query_scalar!(
            "SELECT config FROM sandbox_tools WHERE id = $1",
            to_uuid(tool.id.ulid())
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert!(!stored.to_string().contains("canary"));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn tools_follow_the_profile_they_run_on() {
    bounded(async {
        let env = env("sandbox_tool_rules").await;
        let profile = env.global("runner").await;

        let mut wrong_backend = tool_request(None, "t", profile);
        wrong_backend.backend = Backend::E2b;
        assert_eq!(
            env.svc
                .create_tool(&env.platform, wrong_backend)
                .await
                .unwrap_err(),
            SandboxError::ToolBackendMismatch
        );
        assert_eq!(
            env.svc
                .create_tool(&env.admin_a, tool_request(None, "t", profile))
                .await
                .unwrap_err(),
            SandboxError::Forbidden
        );
        assert_eq!(
            env.svc
                .create_tool(&env.admin_a, tool_request(Some(env.org_a()), "t", profile))
                .await
                .unwrap_err(),
            SandboxError::NotFound
        );
        env.grant_to_a(profile).await;
        let private = env
            .svc
            .create_tool(&env.admin_a, tool_request(Some(env.org_a()), "t", profile))
            .await
            .unwrap();
        assert_eq!(
            env.svc
                .get_tool(&env.admin_b, private.id)
                .await
                .unwrap_err(),
            SandboxError::NotFound
        );
        assert_eq!(
            env.svc
                .create_tool(&env.admin_a, tool_request(Some(env.org_a()), "t", profile))
                .await
                .unwrap_err(),
            SandboxError::Duplicate
        );

        let global_tool = env
            .svc
            .create_tool(&env.platform, tool_request(None, "global", profile))
            .await
            .unwrap();
        let seen_by_a: BTreeSet<_> = env
            .svc
            .list_tools(&env.admin_a)
            .await
            .unwrap()
            .into_iter()
            .map(|tool| tool.id)
            .collect();
        assert_eq!(seen_by_a, BTreeSet::from([private.id, global_tool.id]));
        assert!(env.svc.list_tools(&env.admin_b).await.unwrap().is_empty());
        assert_eq!(
            env.svc
                .delete_tool(&env.admin_a, global_tool.id)
                .await
                .unwrap_err(),
            SandboxError::Forbidden
        );

        assert_eq!(
            env.svc.delete(&env.platform, profile).await.unwrap_err(),
            SandboxError::InUse
        );
        let current = env.svc.get(&env.platform, profile).await.unwrap();
        let mut other_backend = current.profile.clone();
        other_backend.backend = Backend::Docker;
        assert_eq!(
            env.svc
                .update(&env.platform, profile, current.version, other_backend)
                .await
                .unwrap_err(),
            SandboxError::InUse
        );
        env.svc.delete_tool(&env.admin_a, private.id).await.unwrap();
        env.svc
            .delete_tool(&env.platform, global_tool.id)
            .await
            .unwrap();
        env.svc.delete(&env.platform, profile).await.unwrap();
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_profile_with_derived_profiles_cannot_be_deleted_and_its_grants_go_with_it() {
    bounded(async {
        let env = env("sandbox_delete_rules").await;
        let parent = env.global("parent").await;
        env.grant_to_a(parent).await;
        let child = env.derive(parent, "child", keep()).await.unwrap();
        assert_eq!(
            env.svc.delete(&env.platform, parent).await.unwrap_err(),
            SandboxError::InUse
        );
        assert_eq!(
            env.svc.delete(&env.admin_b, child).await.unwrap_err(),
            SandboxError::NotFound
        );
        env.svc.delete(&env.admin_a, child).await.unwrap();
        env.svc.delete(&env.platform, parent).await.unwrap();
        let grants = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM grants WHERE sandbox_profile_id = $1"#,
            to_uuid(parent.ulid())
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert_eq!(grants, 0);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_profile_with_a_live_session_cannot_be_deleted_until_it_ended() {
    bounded(async {
        let env = env("sandbox_delete_live_session").await;
        let profile = env.global("busy").await;
        let session = to_uuid(Ulid::new());
        for (status, deletable) in [("running", false), ("terminated", true)] {
            sqlx::query!(
                "INSERT INTO harness_sessions (id, org_id, team_id, owner_principal, harness, profile_id, status, expires_at, max_session_seconds)
                 VALUES ($1, $2, $3, 'principal', 'codex', $4, 'running', now() + interval '1 hour', 3600)
                 ON CONFLICT (id) DO UPDATE SET status = $5",
                session,
                to_uuid(env.a.org),
                to_uuid(env.a.team),
                to_uuid(profile.ulid()),
                status
            )
            .execute(&env.pool)
            .await
            .unwrap();
            let outcome = env.svc.delete(&env.platform, profile).await;
            assert_eq!(outcome.is_ok(), deletable, "{status}");
            if !deletable {
                assert_eq!(outcome.unwrap_err(), SandboxError::InUse);
            }
        }
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_new_parent_image_reaches_every_derived_profile_and_a_child_cannot_pick_its_own() {
    bounded(async {
        let env = env("sandbox_image_rotation").await;
        let parent = env.global("base").await;
        env.grant_to_a(parent).await;
        let child = env.derive(parent, "child", keep()).await.unwrap();
        let grandchild = env.derive(child, "grandchild", keep()).await.unwrap();

        let child_now = env.svc.get(&env.platform, child).await.unwrap();
        let mut own_image = child_now.profile.clone();
        own_image.image = Some(ImageDigest::parse(&format!("sha256:{}", "ee".repeat(32))).unwrap());
        let refused = env
            .svc
            .update(&env.platform, child, child_now.version, own_image)
            .await;
        assert_eq!(
            refused.unwrap_err(),
            SandboxError::NotTightening(DeriveError::ImageChanged)
        );

        let rotated = ImageDigest::parse(&format!("sha256:{}", "cd".repeat(32))).unwrap();
        let current = env.svc.get(&env.platform, parent).await.unwrap();
        let mut next = current.profile.clone();
        next.image = Some(rotated.clone());
        env.svc
            .update(&env.platform, parent, current.version, next)
            .await
            .unwrap();
        for id in [child, grandchild] {
            let stored = env.svc.get(&env.platform, id).await.unwrap();
            assert_eq!(stored.profile.image, Some(rotated.clone()));
        }
        env.close().await;
    })
    .await;
}
