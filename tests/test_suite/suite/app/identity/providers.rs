//! Provider administration and the identity directory (plan Task 16; design §8.21.2, §8.21.3,
//! §8.21.6, §8.21.12, §8.21.14; D5, D34, L-4).

use std::sync::Arc;
use std::time::{Duration, Instant};

use jiff::{SignedDuration, Timestamp};
use litellm_app::config::{ReloadConfig, Reloader};
use litellm_app::identity::directory::IdentityDirectory;
use litellm_app::identity::providers::{
    CredentialRefError, IdentityError, JwtKeyMappingDraft, MappingDraft, MappingTargetSpec,
    ProviderAdmin,
};
use litellm_app::license::{
    Gate, GateCounters, GatedConfigSource, LicenseEvaluator, LicenseHandle, LicenseService,
};
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::authz::{Role, RoleScope};
use litellm_domain::identity::login::OrgAuthPolicy;
use litellm_domain::identity::mapping::{MappingError, MappingMatch, RoleSync};
use litellm_domain::identity::provider::{ConfigError, ProviderKind};
use litellm_domain::ids::{
    ApiKeyId, CredentialId, IdentityProviderId, LicenseId, OrgId, TeamId, UserId,
};
use litellm_domain::license::feature::FeatureId;
use litellm_infra_identity::saml::BergshamraSamlVerifier;
use litellm_infra_license::Ed25519Verifier;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::identity::PgIdentityRepo;
use litellm_infra_postgres::ids::{to_uuid, ts_from_micros};
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::revision::read_all;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_license_signer::{sign_license, sign_srl};
use litellm_ports::identity::{JwtKeyMappingPatch, ProviderDraft, ProviderMode, ProviderPatch};
use litellm_ports::tenancy::Actor;
use litellm_test_suite::license_keys::TestKeys;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sqlx::PgPool;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use crate::app::tenancy::{at, session};
use crate::support::bounded;
use crate::support::saml_idp::{IDP_ENTITY, IdpKey, expired_key, metadata_xml, rsa_key, soon_key};

const DAY: SignedDuration = SignedDuration::from_hours(24);
const POLL_DEADLINE: Duration = Duration::from_secs(20);

pub(in crate::app) type Admin = ProviderAdmin<PgIdentityRepo, PgLicenseRepo, UlidGen>;

pub(in crate::app) struct Env {
    db: TestDb,
    pub(in crate::app) pool: PgPool,
    pools: PgPools,
    keys: TestKeys,
    handle: LicenseHandle,
    evaluator: LicenseEvaluator<PgLicenseRepo, Ed25519Verifier>,
    service: LicenseService<PgLicenseRepo, Ed25519Verifier, UlidGen>,
    repo: PgIdentityRepo,
    pub(in crate::app) admin: Admin,
    pub(in crate::app) root: Actor,
    pub(in crate::app) a: FixtureIds,
    b: FixtureIds,
}

pub(in crate::app) async fn setup(case: &str) -> Env {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-identity-providers".to_owned(),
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
    let a = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let b = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let keys = TestKeys::load().unwrap();
    let license_repo = PgLicenseRepo::new(&pools, Arc::new(UlidGen));
    let (handle, writer) = LicenseHandle::new();
    let verifier = || Ed25519Verifier::new(keys.trusted().unwrap());
    let evaluator = LicenseEvaluator::new(license_repo.clone(), verifier(), writer);
    let counters = Arc::new(GateCounters::default());
    let service = LicenseService::new(
        license_repo.clone(),
        verifier(),
        handle.clone(),
        Arc::clone(&counters),
        UlidGen,
    );
    let gate = Gate::new(handle.clone(), license_repo, UlidGen, counters);
    let repo = PgIdentityRepo::new(&pools);
    let admin = ProviderAdmin::new(
        repo.clone(),
        gate,
        handle.clone(),
        UlidGen,
        Arc::new(BergshamraSamlVerifier::new()),
    );
    Env {
        db,
        pool,
        pools,
        keys,
        handle,
        evaluator,
        service,
        repo,
        admin,
        root: session(root_user, at(Role::PlatformAdmin, RoleScope::Platform)),
        a,
        b,
    }
}

impl Env {
    pub(in crate::app) async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    pub(in crate::app) fn org_a(&self) -> OrgId {
        OrgId::new(self.a.org)
    }

    fn org_b(&self) -> OrgId {
        OrgId::new(self.b.org)
    }

    fn org_admin_a(&self) -> Actor {
        session(
            UserId::new(self.a.user),
            at(Role::OrgAdmin, RoleScope::Org(self.org_a())),
        )
    }

    fn viewer(&self) -> Actor {
        session(
            UserId::new(Ulid::new()),
            at(Role::PlatformViewer, RoleScope::Platform),
        )
    }

    async fn pg_now(&self) -> Timestamp {
        let us = sqlx::query_scalar!(
            r#"SELECT (extract(epoch from transaction_timestamp()) * 1000000)::bigint AS "us!""#
        )
        .fetch_one(&self.pool)
        .await
        .unwrap();
        ts_from_micros(us).unwrap()
    }

    /// Imports a license granting `features` and publishes its evaluation.
    pub(in crate::app) async fn grant(&self, features: &[&str]) -> LicenseId {
        let now = self.pg_now().await;
        let id = LicenseId::new(Ulid::new());
        let key = self.keys.key("lic-test-a").unwrap();
        let payload = serde_json::to_vec(&json!({
            "license_id": id.to_string(),
            "licensee": {"name": "Example Licensee", "contact": "ops@example.invalid"},
            "issued_at": (now - DAY).to_string(),
            "not_before": (now - DAY * 200).to_string(),
            "expires_at": (now + DAY * 100).to_string(),
            "grace_days": 14,
            "features": features,
            "limits": {},
        }))
        .unwrap();
        let envelope = sign_license(&payload, &key.signer(), &key.trusted_key()).unwrap();
        self.service
            .import(&self.root, &[envelope], &Ulid::new().to_string())
            .await
            .unwrap();
        self.evaluator.evaluate_once().await.unwrap();
        id
    }

    /// Revokes `id` with a revocation list and publishes the new evaluation.
    pub(in crate::app) async fn revoke(&self, id: LicenseId) {
        let key = self.keys.key("srl-test-a").unwrap();
        let payload = serde_json::to_vec(&json!({
            "srl_id": "srl-1",
            "sequence": 1,
            "issued_at": "2026-01-01T00:00:00Z",
            "revoked": [{"license_id": id.to_string(), "revoked_at": "2026-01-01T00:00:00Z", "reason": "test"}],
        }))
        .unwrap();
        let envelope = sign_srl(&payload, &key.signer(), &key.trusted_key()).unwrap();
        self.service
            .import(&self.root, &[envelope], &Ulid::new().to_string())
            .await
            .unwrap();
        self.evaluator.evaluate_once().await.unwrap();
        assert!(self.handle.load().features.iter().next().is_none());
    }

    async fn credential(&self, owner: Option<OrgId>, kind: &str) -> CredentialId {
        let id = CredentialId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO credentials (id, owner_org, name, credential_kind, ciphertext, wrapped_dek, kek_id)
             VALUES ($1, $2, $3, $4, '\\x00', '\\x00', 'kek-test')",
            to_uuid(id.ulid()),
            owner.map(|o| to_uuid(o.ulid())),
            format!("cred-{id}"),
            kind
        )
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    async fn global_revision(&self) -> u64 {
        let mut conn = self.pool.acquire().await.unwrap();
        read_all(&mut conn).await.unwrap().global
    }

    async fn org_revision(&self, org: OrgId) -> u64 {
        let mut conn = self.pool.acquire().await.unwrap();
        read_all(&mut conn).await.unwrap().orgs[&org]
    }

    async fn count(&self, table: &str) -> i64 {
        let n = match table {
            "providers" => {
                sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM identity_providers"#)
                    .fetch_one(&self.pool)
                    .await
            }
            "audit" => sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM audit_log WHERE action LIKE 'identity_provider.%'"#
            )
            .fetch_one(&self.pool)
            .await,
            other => panic!("unknown table {other}"),
        };
        n.unwrap()
    }

    async fn member_of(&self, user: Ulid, org: Ulid, team: Ulid, role: &str) {
        sqlx::query!(
            "INSERT INTO memberships (id, user_id, org_id, team_id, role) VALUES ($1, $2, $3, $4, $5)",
            to_uuid(Ulid::new()),
            to_uuid(user),
            to_uuid(org),
            to_uuid(team),
            role
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }
}

fn oidc_config() -> Value {
    json!({
        "template": "generic", "issuer": "https://idp.example.test", "client_id": "cid",
        "scopes": ["openid", "email"], "email_trust": "verified_claim",
    })
}

fn saml_config_pinning(keys: &[&IdpKey]) -> Value {
    json!({
        "idp_metadata_xml": metadata_xml(keys), "idp_entity_id": IDP_ENTITY,
        "sp_entity_id": "https://sp.example.test",
    })
}

fn saml_config() -> Value {
    saml_config_pinning(&[rsa_key()])
}

fn jwt_config(audience: &str) -> Value {
    json!({
        "issuer": "https://jwt.example.test", "audience": audience,
        "jwks_uri": "https://jwt.example.test/jwks",
    })
}

pub(in crate::app) fn draft(
    owner: Option<OrgId>,
    name: &str,
    kind: ProviderKind,
    config: Value,
) -> ProviderDraft {
    ProviderDraft {
        owner_org: owner,
        name: name.to_owned(),
        kind,
        enabled: true,
        mode: ProviderMode::Active,
        config,
        credential_id: None,
        aux_credential_id: None,
        max_role: Role::OrgAdmin,
        role_sync: RoleSync::Sync,
        jit_enabled: false,
    }
}

pub(in crate::app) fn oidc(owner: Option<OrgId>, name: &str) -> ProviderDraft {
    draft(owner, name, ProviderKind::Oidc, oidc_config())
}

pub(in crate::app) fn saml(owner: Option<OrgId>, name: &str) -> ProviderDraft {
    draft(owner, name, ProviderKind::Saml, saml_config())
}

pub(in crate::app) fn jwt(owner: Option<OrgId>, name: &str, audience: &str) -> ProviderDraft {
    draft(owner, name, ProviderKind::Jwt, jwt_config(audience))
}

fn group(target: MappingTargetSpec, confirm: bool) -> MappingDraft {
    MappingDraft {
        match_: MappingMatch::Group("eng".to_owned()),
        target,
        confirm_platform_role: confirm,
    }
}

pub(in crate::app) fn idem() -> String {
    Ulid::new().to_string()
}

pub(in crate::app) async fn create(env: &Env, draft: ProviderDraft) -> IdentityProviderId {
    env.admin.create(&env.root, draft, &idem()).await.unwrap()
}

#[tokio::test]
async fn org_saml_requires_saml_sso_and_org_idp() {
    bounded(async {
        let community = setup("identity_providers_community").await;
        community
            .admin
            .create(&community.root, oidc(None, "core-oidc"), &idem())
            .await
            .unwrap();
        let denied = community
            .admin
            .create(
                &community.root,
                saml(Some(community.org_a()), "org-saml"),
                &idem(),
            )
            .await;
        assert_eq!(
            denied,
            Err(IdentityError::LicenseRequired {
                feature: FeatureId::SamlSso
            })
        );
        community.close().await;

        let saml_only = setup("identity_providers_saml_only").await;
        saml_only.grant(&["saml_sso"]).await;
        let denied = saml_only
            .admin
            .create(
                &saml_only.root,
                saml(Some(saml_only.org_a()), "org-saml"),
                &idem(),
            )
            .await;
        assert_eq!(
            denied,
            Err(IdentityError::LicenseRequired {
                feature: FeatureId::OrgIdp
            })
        );
        assert_eq!(saml_only.count("providers").await, 0);
        saml_only.close().await;

        let both = setup("identity_providers_saml_org_idp").await;
        both.grant(&["saml_sso", "org_idp"]).await;
        both.admin
            .create(&both.root, saml(Some(both.org_a()), "org-saml"), &idem())
            .await
            .unwrap();
        assert_eq!(both.count("providers").await, 1);
        both.close().await;
    })
    .await;
}

#[tokio::test]
async fn unlicensed_admin_can_disable_and_delete() {
    bounded(async {
        let env = setup("identity_providers_l4").await;
        let license = env.grant(&["saml_sso", "org_idp"]).await;
        let provider = create(&env, saml(Some(env.org_a()), "org-saml")).await;
        let mapping = env
            .admin
            .create_mapping(
                &env.root,
                provider,
                group(MappingTargetSpec::Org(env.org_a(), Role::OrgAdmin), false),
                &idem(),
            )
            .await
            .unwrap();
        env.revoke(license).await;

        let disable = ProviderPatch {
            enabled: Some(false),
            ..ProviderPatch::default()
        };
        assert_eq!(
            env.admin.update(&env.root, provider, 1, disable).await,
            Ok(2)
        );
        let enable = ProviderPatch {
            enabled: Some(true),
            ..ProviderPatch::default()
        };
        assert_eq!(
            env.admin.update(&env.root, provider, 2, enable).await,
            Err(IdentityError::LicenseRequired {
                feature: FeatureId::SamlSso
            })
        );
        let added = env
            .admin
            .create_mapping(
                &env.root,
                provider,
                group(MappingTargetSpec::Org(env.org_a(), Role::OrgAdmin), false),
                &idem(),
            )
            .await;
        assert_eq!(
            added,
            Err(IdentityError::LicenseRequired {
                feature: FeatureId::SamlSso
            })
        );

        env.admin
            .delete_mapping(&env.root, provider, mapping)
            .await
            .unwrap();
        env.admin.delete(&env.root, provider).await.unwrap();
        assert!(env.admin.list(&env.root, None).await.unwrap().is_empty());
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn credential_must_match_owner_and_kind() {
    bounded(async {
        let env = setup("identity_providers_credentials").await;
        env.grant(&["org_idp"]).await;
        let (a, b) = (env.org_a(), env.org_b());
        let global_secret = env.credential(None, "identity_secret").await;
        let a_secret = env.credential(Some(a), "identity_secret").await;
        let a_tls = env.credential(Some(a), "tls_client").await;
        let b_secret = env.credential(Some(b), "identity_secret").await;
        let with = |owner: Option<OrgId>, id: CredentialId| ProviderDraft {
            credential_id: Some(id),
            ..oidc(owner, &format!("p-{}", Ulid::new()))
        };
        let refused = |slot: &'static str, why: fn(&'static str) -> CredentialRefError| {
            Err::<IdentityProviderId, _>(IdentityError::Credential(why(slot)))
        };
        let owner_mismatch = |slot| CredentialRefError::OwnerMismatch { slot };
        let kind_mismatch = |slot| CredentialRefError::KindMismatch { slot };

        for (owner, id, want) in [
            (
                Some(a),
                global_secret,
                refused("credential_id", owner_mismatch),
            ),
            (Some(a), b_secret, refused("credential_id", owner_mismatch)),
            (Some(a), a_tls, refused("credential_id", kind_mismatch)),
            (None, a_secret, refused("credential_id", owner_mismatch)),
        ] {
            assert_eq!(
                env.admin.create(&env.root, with(owner, id), &idem()).await,
                want
            );
        }
        let aux = ProviderDraft {
            aux_credential_id: Some(a_secret),
            ..oidc(Some(a), "aux")
        };
        assert_eq!(
            env.admin.create(&env.root, aux, &idem()).await,
            refused("aux_credential_id", kind_mismatch)
        );
        let unknown = with(Some(a), CredentialId::new(Ulid::new()));
        assert_eq!(
            env.admin.create(&env.root, unknown, &idem()).await,
            Err(IdentityError::Credential(CredentialRefError::Missing {
                slot: "credential_id"
            }))
        );
        assert_eq!(env.count("providers").await, 0);

        let org_provider = env
            .admin
            .create(&env.root, with(Some(a), a_secret), &idem())
            .await
            .unwrap();
        env.admin
            .create(&env.root, with(None, global_secret), &idem())
            .await
            .unwrap();
        let swap_to_tls = ProviderPatch {
            credential_id: Some(Some(a_tls)),
            ..ProviderPatch::default()
        };
        assert_eq!(
            env.admin
                .update(&env.root, org_provider, 1, swap_to_tls)
                .await,
            Err(IdentityError::Credential(
                CredentialRefError::KindMismatch {
                    slot: "credential_id"
                }
            ))
        );
        let cleared = ProviderPatch {
            credential_id: Some(None),
            ..ProviderPatch::default()
        };
        assert_eq!(
            env.admin.update(&env.root, org_provider, 1, cleared).await,
            Ok(2)
        );
        assert_eq!(
            env.admin
                .get(&env.root, org_provider)
                .await
                .unwrap()
                .credential_id,
            None
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn directory_reloads_on_revision() {
    bounded(async {
        let env = setup("identity_providers_directory").await;
        env.grant(&["jwt_auth"]).await;
        let first = create(&env, oidc(None, "first")).await;
        let follower = IdentityDirectory::load(env.repo.clone()).await.unwrap();
        assert!(follower.provider(first).is_some());

        let source = PgSnapshotSource::new(
            &env.pools,
            SecretValue::new(env.db.url()),
            format!("litellm-test-identity-listen-{}", Ulid::new()),
        );
        let catalog = PgCatalogStore::new(&env.pools, Arc::new(UlidGen));
        let (mut reloader, snapshot) = Reloader::new(
            source,
            catalog,
            SystemClock,
            ReloadConfig {
                check_interval: Duration::from_secs(3600),
                deadline: Duration::from_secs(120),
            },
        );
        reloader.start().await.unwrap();
        let shutdown = CancellationToken::new();
        let reload = tokio::spawn(reloader.run(shutdown.clone()));
        let run = tokio::spawn({
            let follower = follower.clone();
            let shutdown = shutdown.clone();
            async move { follower.run(snapshot, shutdown).await }
        });

        let second = create(&env, jwt(None, "second", "api")).await;
        let deadline = Instant::now() + POLL_DEADLINE;
        while follower.provider(second).is_none() {
            assert!(
                Instant::now() < deadline,
                "the follower did not see the new provider"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            follower
                .jwt_provider_for("https://jwt.example.test", "api")
                .is_some()
        );
        assert!(
            follower
                .jwt_provider_for("https://jwt.example.test", "other")
                .is_none()
        );

        let disable = ProviderPatch {
            enabled: Some(false),
            ..ProviderPatch::default()
        };
        env.admin
            .update(&env.root, second, 1, disable)
            .await
            .unwrap();
        while follower.provider(second).is_some() {
            assert!(
                Instant::now() < deadline,
                "the follower kept a disabled provider"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(follower.provider(first).is_some());

        shutdown.cancel();
        reload.await.unwrap();
        run.await.unwrap();
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn platform_role_mapping_requires_platform_admin_confirmation() {
    bounded(async {
        let env = setup("identity_providers_platform_role").await;
        env.grant(&["org_idp"]).await;
        let platform_provider = env
            .admin
            .create(
                &env.root,
                ProviderDraft {
                    max_role: Role::PlatformAdmin,
                    ..oidc(None, "platform")
                },
                &idem(),
            )
            .await
            .unwrap();
        let org_provider = create(&env, oidc(Some(env.org_a()), "org")).await;
        let org_admin = env.org_admin_a();
        let platform_viewer = MappingTargetSpec::Platform(Role::PlatformViewer);

        let unconfirmed = env
            .admin
            .create_mapping(&org_admin, org_provider, group(platform_viewer, false), &idem())
            .await;
        assert_eq!(
            unconfirmed,
            Err(IdentityError::Mapping(MappingError::OrgProviderPlatformRole))
        );
        let confirmed = env
            .admin
            .create_mapping(&org_admin, org_provider, group(platform_viewer, true), &idem())
            .await;
        assert_eq!(confirmed, Err(IdentityError::Forbidden));
        let on_platform = env
            .admin
            .create_mapping(&org_admin, platform_provider, group(platform_viewer, true), &idem())
            .await;
        assert_eq!(on_platform, Err(IdentityError::Forbidden));

        let without_confirm = env
            .admin
            .create_mapping(&env.root, platform_provider, group(platform_viewer, false), &idem())
            .await;
        assert_eq!(
            without_confirm,
            Err(IdentityError::Mapping(
                MappingError::PlatformRoleNeedsConfirmation
            ))
        );
        let mapping = env
            .admin
            .create_mapping(&env.root, platform_provider, group(platform_viewer, true), &idem())
            .await
            .unwrap();

        let stored = env.admin.list_mappings(&env.root, platform_provider).await.unwrap();
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].id, mapping);
        assert!(stored[0].confirm_platform_role);
        let details = sqlx::query_scalar!(
            "SELECT details FROM audit_log WHERE action = 'idp_role_mapping.create' AND target_id = $1",
            mapping.to_string()
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert_eq!(details["confirm_platform_role"], json!(true));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn create_mapping_with_team_of_other_org_rejected() {
    bounded(async {
        let env = setup("identity_providers_foreign_team").await;
        env.grant(&["org_idp"]).await;
        let provider = create(&env, oidc(Some(env.org_a()), "org")).await;
        let org_admin = env.org_admin_a();
        let foreign = MappingTargetSpec::Team(TeamId::new(env.b.team), Role::Member);

        let rejected = env
            .admin
            .create_mapping(&org_admin, provider, group(foreign, false), &idem())
            .await;
        assert_eq!(
            rejected,
            Err(IdentityError::Mapping(MappingError::OrgProviderOtherOrg))
        );
        let unknown = MappingTargetSpec::Team(TeamId::new(Ulid::new()), Role::Member);
        assert!(matches!(
            env.admin
                .create_mapping(&org_admin, provider, group(unknown, false), &idem())
                .await,
            Err(IdentityError::Validation(_))
        ));

        let own = MappingTargetSpec::Team(TeamId::new(env.a.team), Role::Member);
        env.admin
            .create_mapping(&org_admin, provider, group(own, false), &idem())
            .await
            .unwrap();
        assert_eq!(
            env.admin
                .list_mappings(&org_admin, provider)
                .await
                .unwrap()
                .len(),
            1
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn invalid_config_is_refused_before_any_write_and_never_echoed() {
    bounded(async {
        let env = setup("identity_providers_inline_secret").await;
        let mut config = oidc_config();
        config["client_secret"] = json!("hunter2-not-for-logs");
        let before = env.global_revision().await;

        let refused = env
            .admin
            .create(
                &env.root,
                draft(None, "leaky", ProviderKind::Oidc, config),
                &idem(),
            )
            .await;

        assert_eq!(
            refused,
            Err(IdentityError::Config(ConfigError::InlineSecret {
                key: "client_secret"
            }))
        );
        assert!(!format!("{refused:?}").contains("hunter2"));
        assert_eq!(env.count("providers").await, 0);
        assert_eq!(env.count("audit").await, 0);
        assert_eq!(env.global_revision().await, before);

        let provider = create(&env, oidc(None, "fine")).await;
        let bad_patch = ProviderPatch {
            config: Some(json!({"issuer": "http://not-https.example.test"})),
            ..ProviderPatch::default()
        };
        assert!(matches!(
            env.admin.update(&env.root, provider, 1, bad_patch).await,
            Err(IdentityError::Config(_))
        ));
        assert_eq!(env.admin.get(&env.root, provider).await.unwrap().version, 1);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn provider_max_role_is_capped_and_other_orgs_are_off_limits() {
    bounded(async {
        let env = setup("identity_providers_ceiling").await;
        env.grant(&["org_idp"]).await;
        let org_admin = env.org_admin_a();
        let with_role = |role: Role| ProviderDraft {
            max_role: role,
            ..oidc(Some(env.org_a()), &format!("p-{}", Ulid::new()))
        };

        assert_eq!(
            env.admin
                .create(&org_admin, with_role(Role::PlatformAdmin), &idem())
                .await,
            Err(IdentityError::Mapping(MappingError::OrgMaxAboveOrgAdmin))
        );
        assert_eq!(
            env.admin
                .create(&org_admin, with_role(Role::BillingAdmin), &idem())
                .await,
            Err(IdentityError::Mapping(
                MappingError::BillingAdminNotMappable
            ))
        );
        assert_eq!(
            env.admin
                .create(&org_admin, oidc(None, "platform"), &idem())
                .await,
            Err(IdentityError::Forbidden)
        );
        assert_eq!(
            env.admin
                .create(&org_admin, oidc(Some(env.org_b()), "other"), &idem())
                .await,
            Err(IdentityError::Forbidden)
        );
        let own = env
            .admin
            .create(&org_admin, with_role(Role::OrgAdmin), &idem())
            .await
            .unwrap();

        let foreign = create(&env, oidc(Some(env.org_b()), "b-owned")).await;
        assert_eq!(
            env.admin.get(&org_admin, foreign).await,
            Err(IdentityError::Forbidden)
        );
        assert_eq!(
            env.admin
                .get(&org_admin, IdentityProviderId::new(Ulid::new()))
                .await,
            Err(IdentityError::Forbidden)
        );
        assert_eq!(
            env.admin
                .get(&env.root, IdentityProviderId::new(Ulid::new()))
                .await,
            Err(IdentityError::NotFound)
        );
        let seen: Vec<_> = env
            .admin
            .list(&org_admin, None)
            .await
            .unwrap()
            .into_iter()
            .map(|p| p.id)
            .collect();
        assert_eq!(seen, vec![own]);
        assert_eq!(env.admin.list(&env.viewer(), None).await.unwrap().len(), 2);
        assert_eq!(
            env.admin.delete(&env.viewer(), own).await,
            Err(IdentityError::Forbidden)
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn org_admin_jwt_key_mapping_requires_an_org_only_key_owner() {
    bounded(async {
        let env = setup("identity_providers_jwt_key_owner").await;
        env.grant(&["jwt_auth", "jwt_key_mapping", "org_idp"]).await;
        let org_admin = env.org_admin_a();
        let provider = env
            .admin
            .create(
                &org_admin,
                jwt(Some(env.org_a()), "org-jwt", "api"),
                &idem(),
            )
            .await
            .unwrap();
        let key = JwtKeyMappingDraft {
            claim_name: "team".to_owned(),
            claim_value: "eng".to_owned(),
            key_id: ApiKeyId::new(env.a.key),
        };
        assert_eq!(
            env.admin
                .create_jwt_key_mapping(&org_admin, provider, key.clone(), &idem())
                .await,
            Err(IdentityError::Forbidden)
        );

        env.member_of(env.a.user, env.a.org, env.a.team, "member")
            .await;
        let mapping = env
            .admin
            .create_jwt_key_mapping(&org_admin, provider, key.clone(), &idem())
            .await
            .unwrap();
        assert_eq!(
            env.admin
                .list_jwt_key_mappings(&org_admin, provider)
                .await
                .unwrap()
                .len(),
            1
        );

        env.member_of(env.a.user, env.b.org, env.b.team, "viewer")
            .await;
        let second = JwtKeyMappingDraft {
            claim_value: "ops".to_owned(),
            ..key.clone()
        };
        assert_eq!(
            env.admin
                .create_jwt_key_mapping(&org_admin, provider, second.clone(), &idem())
                .await,
            Err(IdentityError::Forbidden)
        );
        assert_eq!(
            env.admin
                .list_jwt_key_mappings(&org_admin, provider)
                .await
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            env.admin.delete_jwt_key_mapping(&org_admin, mapping).await,
            Err(IdentityError::Forbidden)
        );
        env.admin
            .create_jwt_key_mapping(&env.root, provider, second, &idem())
            .await
            .unwrap();
        let moved = JwtKeyMappingPatch {
            claim_value: Some("platform".to_owned()),
            ..JwtKeyMappingPatch::default()
        };
        assert_eq!(
            env.admin
                .update_jwt_key_mapping(&env.root, mapping, 1, moved)
                .await,
            Ok(2)
        );
        let org_scoped_foreign_key = JwtKeyMappingDraft {
            key_id: ApiKeyId::new(env.b.key),
            ..key
        };
        assert!(matches!(
            env.admin
                .create_jwt_key_mapping(&env.root, provider, org_scoped_foreign_key, &idem())
                .await,
            Err(IdentityError::Validation(_))
        ));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn jwt_key_mapping_is_gated_by_its_own_feature() {
    bounded(async {
        let env = setup("identity_providers_jwt_key_gate").await;
        env.grant(&["jwt_auth"]).await;
        let provider = create(&env, jwt(None, "platform-jwt", "api")).await;
        let key = JwtKeyMappingDraft {
            claim_name: "team".to_owned(),
            claim_value: "eng".to_owned(),
            key_id: ApiKeyId::new(env.a.key),
        };
        assert_eq!(
            env.admin
                .create_jwt_key_mapping(&env.root, provider, key, &idem())
                .await,
            Err(IdentityError::LicenseRequired {
                feature: FeatureId::JwtKeyMapping
            })
        );
        let not_jwt = create(&env, oidc(None, "not-jwt")).await;
        let key = JwtKeyMappingDraft {
            claim_name: "team".to_owned(),
            claim_value: "eng".to_owned(),
            key_id: ApiKeyId::new(env.a.key),
        };
        assert!(matches!(
            env.admin
                .create_jwt_key_mapping(&env.root, not_jwt, key, &idem())
                .await,
            Err(IdentityError::Validation(_))
        ));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn auth_settings_patch_merges_validates_and_bumps_global() {
    bounded(async {
        let env = setup("identity_providers_auth_settings").await;
        let (defaults, version) = env.admin.auth_settings(&env.viewer()).await.unwrap();
        assert_eq!(version, 1);
        let before = env.global_revision().await;

        let patch = json!({
            "session": {"idle_s": 600, "absolute_s": 7200},
            "ip_allowlist": ["10.0.0.0/8"],
        });
        assert_eq!(env.admin.patch_auth_settings(&env.root, 1, &patch, None).await, Ok(2));
        let (merged, version) = env.admin.auth_settings(&env.root).await.unwrap();
        assert_eq!(version, 2);
        assert_eq!(merged.session.idle_s, 600);
        assert_eq!(merged.login_throttle, defaults.login_throttle);
        assert_eq!(merged.ip_allowlist, Some(vec!["10.0.0.0/8".parse().unwrap()]));
        assert_eq!(env.global_revision().await, before + 1);

        let cleared = json!({"ip_allowlist": null, "session": null});
        assert_eq!(env.admin.patch_auth_settings(&env.root, 2, &cleared, None).await, Ok(3));
        let (reset, _) = env.admin.auth_settings(&env.root).await.unwrap();
        assert_eq!(reset.ip_allowlist, None);
        assert_eq!(reset.session, defaults.session);

        for (patch, field) in [
            (json!({"login_throttle": {"max_failures": 0}}), "max_failures"),
            (json!({"session": {"idle_s": 10}}), "idle_s"),
            (json!({"password_policy": {"min_len": 4}}), "min_len"),
            (json!({"ip_allowlist": ["::ffff:10.0.0.0/104"]}), "ip_allowlist"),
            (json!({"admin_only_routes": ["/v1/chat*"]}), "admin_only_routes"),
        ] {
            let result = env.admin.patch_auth_settings(&env.root, 3, &patch, None).await;
            assert!(
                matches!(&result, Err(IdentityError::Config(ConfigError::Invalid { field: f, .. })) if *f == field),
                "{patch}: {result:?}"
            );
        }
        assert!(matches!(
            env.admin.patch_auth_settings(&env.root, 3, &json!({"unknown": 1}), None).await,
            Err(IdentityError::Config(ConfigError::Malformed { .. }))
        ));
        assert_eq!(
            env.admin.patch_auth_settings(&env.root, 1, &json!({}), None).await,
            Err(IdentityError::VersionConflict)
        );
        assert_eq!(
            env.admin.patch_auth_settings(&env.org_admin_a(), 3, &json!({}), None).await,
            Err(IdentityError::Forbidden)
        );
        assert_eq!(
            env.admin.patch_auth_settings(&env.viewer(), 3, &json!({}), None).await,
            Err(IdentityError::Forbidden)
        );
        assert_eq!(env.admin.auth_settings(&env.org_admin_a()).await, Err(IdentityError::Forbidden));
        assert_eq!(env.global_revision().await, before + 2);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn auth_policy_put_checks_allowed_providers_and_bumps_the_org() {
    bounded(async {
        let env = setup("identity_providers_auth_policy").await;
        env.grant(&["org_idp"]).await;
        let org_admin = env.org_admin_a();
        let platform = create(&env, oidc(None, "platform")).await;
        let own = create(&env, oidc(Some(env.org_a()), "own")).await;
        let foreign = create(&env, oidc(Some(env.org_b()), "foreign")).await;
        let policy = |allowed: Vec<IdentityProviderId>| OrgAuthPolicy {
            sso_enforced: true,
            allowed_providers: allowed,
        };
        let before = env.org_revision(env.org_a()).await;

        env.admin
            .put_auth_policy(&org_admin, env.org_a(), policy(vec![platform, own]))
            .await
            .unwrap();
        assert_eq!(
            env.admin
                .auth_policy(&org_admin, env.org_a())
                .await
                .unwrap(),
            policy(vec![platform, own])
        );
        assert_eq!(env.org_revision(env.org_a()).await, before + 1);

        for allowed in [foreign, IdentityProviderId::new(Ulid::new())] {
            assert!(matches!(
                env.admin
                    .put_auth_policy(&org_admin, env.org_a(), policy(vec![allowed]))
                    .await,
                Err(IdentityError::Validation(_))
            ));
        }
        assert_eq!(
            env.admin
                .put_auth_policy(&org_admin, env.org_b(), policy(vec![]))
                .await,
            Err(IdentityError::Forbidden)
        );
        assert_eq!(
            env.admin.auth_policy(&org_admin, env.org_b()).await,
            Err(IdentityError::Forbidden)
        );
        assert_eq!(
            env.admin
                .put_auth_policy(&env.viewer(), env.org_a(), policy(vec![]))
                .await,
            Err(IdentityError::Forbidden)
        );
        assert_eq!(
            env.admin
                .auth_policy(&env.viewer(), env.org_a())
                .await
                .unwrap(),
            policy(vec![platform, own])
        );
        assert_eq!(
            env.admin
                .put_auth_policy(&env.root, OrgId::new(Ulid::new()), policy(vec![]))
                .await,
            Err(IdentityError::NotFound)
        );
        assert_eq!(env.org_revision(env.org_a()).await, before + 1);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn create_replays_under_the_same_idempotency_key() {
    bounded(async {
        let env = setup("identity_providers_idempotency").await;
        let first = env
            .admin
            .create(&env.root, oidc(None, "once"), "key-1")
            .await
            .unwrap();
        let replay = env
            .admin
            .create(&env.root, oidc(None, "once"), "key-1")
            .await;
        assert_eq!(replay, Ok(first));
        assert_eq!(env.count("providers").await, 1);
        assert_eq!(
            env.admin
                .create(&env.root, oidc(None, "other"), "key-1")
                .await,
            Err(IdentityError::IdempotencyMismatch)
        );
        for key in [String::new(), "k".repeat(256)] {
            assert!(matches!(
                env.admin.create(&env.root, oidc(None, "third"), &key).await,
                Err(IdentityError::Validation(_))
            ));
        }
        assert!(matches!(
            env.admin
                .create(&env.root, oidc(None, "once"), "key-2")
                .await,
            Err(IdentityError::Duplicate(_))
        ));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn gated_configs_list_unlicensed_providers_and_org_allowlists() {
    bounded(async {
        let env = setup("identity_providers_gated_configs").await;
        let license = env
            .grant(&[
                "saml_sso",
                "org_idp",
                "jwt_auth",
                "jwt_key_mapping",
                "scoped_ip_allowlist",
            ])
            .await;
        create(&env, oidc(None, "core")).await;
        let org_saml = create(&env, saml(Some(env.org_a()), "org-saml")).await;
        let jwt_provider = create(&env, jwt(None, "platform-jwt", "api")).await;
        let mapping = env
            .admin
            .create_jwt_key_mapping(
                &env.root,
                jwt_provider,
                JwtKeyMappingDraft {
                    claim_name: "team".to_owned(),
                    claim_value: "eng".to_owned(),
                    key_id: ApiKeyId::new(env.a.key),
                },
                &idem(),
            )
            .await
            .unwrap();
        sqlx::query!(
            "UPDATE organizations SET allowed_cidrs = ARRAY['10.1.0.0/16']::cidr[] WHERE id = $1",
            to_uuid(env.a.org)
        )
        .execute(&env.pool)
        .await
        .unwrap();
        assert!(env.admin.gated_configs(None).await.unwrap().is_empty());

        env.revoke(license).await;

        let listed: Vec<(FeatureId, String)> = env
            .admin
            .gated_configs(None)
            .await
            .unwrap()
            .into_iter()
            .map(|e| (e.feature, e.object_id))
            .collect();
        for expected in [
            (FeatureId::SamlSso, org_saml.to_string()),
            (FeatureId::OrgIdp, org_saml.to_string()),
            (FeatureId::JwtAuth, jwt_provider.to_string()),
            (FeatureId::JwtKeyMapping, mapping.to_string()),
            (FeatureId::ScopedIpAllowlist, env.a.org.to_string()),
        ] {
            assert!(
                listed.contains(&expected),
                "{expected:?} missing from {listed:?}"
            );
        }
        assert_eq!(listed.len(), 5, "{listed:?}");
        let only_b = env.admin.gated_configs(Some(env.org_b())).await.unwrap();
        assert!(only_b.is_empty());
        let only_a = env.admin.gated_configs(Some(env.org_a())).await.unwrap();
        assert_eq!(only_a.len(), 3);
        env.close().await;
    })
    .await;
}

fn claim_mapping(name: &str, value: &str, key: Ulid) -> JwtKeyMappingDraft {
    JwtKeyMappingDraft {
        claim_name: name.to_owned(),
        claim_value: value.to_owned(),
        key_id: ApiKeyId::new(key),
    }
}

#[tokio::test]
async fn lookalike_claim_mappings_are_distinct_gated_destinations() {
    bounded(async {
        let env = setup("identity_providers_destination_encoding").await;
        let license = env.grant(&["jwt_auth", "jwt_key_mapping"]).await;
        let provider = create(&env, jwt(None, "platform-jwt", "api")).await;
        env.admin
            .create_jwt_key_mapping(
                &env.root,
                provider,
                claim_mapping("a=b", "c", env.a.key),
                &idem(),
            )
            .await
            .unwrap();
        env.revoke(license).await;

        let lookalike = env
            .admin
            .create_jwt_key_mapping(
                &env.root,
                provider,
                claim_mapping("a", "b=c", env.a.key),
                &idem(),
            )
            .await;

        assert_eq!(
            lookalike,
            Err(IdentityError::LicenseRequired {
                feature: FeatureId::JwtKeyMapping
            })
        );
        assert_eq!(
            env.admin
                .list_jwt_key_mappings(&env.root, provider)
                .await
                .unwrap()
                .len(),
            1
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn stale_versions_are_refused_before_the_change_is_examined() {
    bounded(async {
        let env = setup("identity_providers_stale_versions").await;
        env.grant(&["jwt_auth", "jwt_key_mapping"]).await;
        let provider = create(&env, jwt(None, "platform-jwt", "api")).await;
        let mapping = env
            .admin
            .create_jwt_key_mapping(
                &env.root,
                provider,
                claim_mapping("team", "eng", env.a.key),
                &idem(),
            )
            .await
            .unwrap();

        let stale_key_update = env
            .admin
            .update_jwt_key_mapping(
                &env.root,
                mapping,
                9,
                JwtKeyMappingPatch {
                    key_id: Some(ApiKeyId::new(Ulid::new())),
                    ..JwtKeyMappingPatch::default()
                },
            )
            .await;
        assert_eq!(stale_key_update, Err(IdentityError::VersionConflict));

        let stale_settings = env
            .admin
            .patch_auth_settings(
                &env.root,
                9,
                &json!({"login_throttle": {"max_failures": 0}}),
                None,
            )
            .await;
        assert_eq!(stale_settings, Err(IdentityError::VersionConflict));

        let org_admin = env.org_admin_a();
        let denied = env
            .admin
            .update_jwt_key_mapping(&org_admin, mapping, 9, JwtKeyMappingPatch::default())
            .await;
        assert_eq!(denied, Err(IdentityError::Forbidden));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn jwt_key_mapping_entry_points_hide_other_orgs_providers() {
    bounded(async {
        let env = setup("identity_providers_provider_probe").await;
        env.grant(&["jwt_auth", "org_idp"]).await;
        let org_admin = env.org_admin_a();
        let foreign_oidc = create(&env, oidc(Some(env.org_b()), "b-oidc")).await;
        let foreign_jwt = create(&env, jwt(Some(env.org_b()), "b-jwt", "api")).await;
        let own_oidc = create(&env, oidc(Some(env.org_a()), "a-oidc")).await;
        let missing = IdentityProviderId::new(Ulid::new());
        let draft = claim_mapping("team", "eng", env.a.key);

        for provider in [foreign_oidc, foreign_jwt, missing] {
            assert_eq!(
                env.admin
                    .create_jwt_key_mapping(&org_admin, provider, draft.clone(), &idem())
                    .await,
                Err(IdentityError::Forbidden)
            );
            assert_eq!(
                env.admin.list_jwt_key_mappings(&org_admin, provider).await,
                Err(IdentityError::Forbidden)
            );
        }
        assert!(matches!(
            env.admin
                .create_jwt_key_mapping(&org_admin, own_oidc, draft, &idem())
                .await,
            Err(IdentityError::Validation(_))
        ));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn enabling_a_provider_revalidates_its_stored_config() {
    bounded(async {
        let env = setup("identity_providers_enable_revalidates").await;
        let provider = create(&env, oidc(None, "drifted")).await;
        let disable = ProviderPatch {
            enabled: Some(false),
            ..ProviderPatch::default()
        };
        assert_eq!(
            env.admin.update(&env.root, provider, 1, disable).await,
            Ok(2)
        );
        sqlx::query!(
            "UPDATE identity_providers SET config = $2 WHERE id = $1",
            to_uuid(provider.ulid()),
            json!({"issuer": "http://not-https.example.test"})
        )
        .execute(&env.pool)
        .await
        .unwrap();

        let enable = ProviderPatch {
            enabled: Some(true),
            ..ProviderPatch::default()
        };
        assert!(matches!(
            env.admin.update(&env.root, provider, 2, enable).await,
            Err(IdentityError::Config(_))
        ));
        let rename = ProviderPatch {
            name: Some("renamed".to_owned()),
            ..ProviderPatch::default()
        };
        assert_eq!(
            env.admin.update(&env.root, provider, 2, rename).await,
            Ok(3)
        );
        assert!(!env.admin.get(&env.root, provider).await.unwrap().enabled);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn saml_provider_writes_refuse_an_expired_signing_certificate() {
    bounded(async {
        let env = setup("identity_providers_saml_expired_cert").await;
        env.grant(&["saml_sso"]).await;

        let refused = env
            .admin
            .create(
                &env.root,
                draft(
                    None,
                    "expired",
                    ProviderKind::Saml,
                    saml_config_pinning(&[expired_key()]),
                ),
                &idem(),
            )
            .await;
        assert!(
            matches!(refused, Err(IdentityError::Validation(_))),
            "an ended certificate is refused at creation: {refused:?}"
        );
        assert_eq!(env.count("providers").await, 0);

        let both = env
            .admin
            .create(
                &env.root,
                draft(
                    None,
                    "one-ended",
                    ProviderKind::Saml,
                    saml_config_pinning(&[rsa_key(), expired_key()]),
                ),
                &idem(),
            )
            .await;
        assert!(
            matches!(both, Err(IdentityError::Validation(_))),
            "one ended certificate among live ones is refused too: {both:?}"
        );

        let ending = create(
            &env,
            draft(
                None,
                "ending",
                ProviderKind::Saml,
                saml_config_pinning(&[soon_key()]),
            ),
        )
        .await;
        let healthy = create(&env, saml(None, "healthy")).await;
        assert_eq!(env.count("providers").await, 2);

        let swap_in_expired = ProviderPatch {
            config: Some(saml_config_pinning(&[expired_key()])),
            ..ProviderPatch::default()
        };
        let updated = env
            .admin
            .update(&env.root, healthy, 1, swap_in_expired)
            .await;
        assert!(
            matches!(updated, Err(IdentityError::Validation(_))),
            "an update that stores an ended certificate is refused: {updated:?}"
        );
        assert_eq!(
            env.admin.get(&env.root, healthy).await.unwrap().version,
            1,
            "a refused update changes nothing"
        );

        let disable = ProviderPatch {
            enabled: Some(false),
            ..ProviderPatch::default()
        };
        assert_eq!(env.admin.update(&env.root, ending, 1, disable).await, Ok(2));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn enabling_a_saml_provider_rechecks_its_stored_certificate() {
    bounded(async {
        let env = setup("identity_providers_saml_enable_recheck").await;
        env.grant(&["saml_sso"]).await;
        let provider = create(&env, saml(None, "will-expire")).await;
        let disable = ProviderPatch {
            enabled: Some(false),
            ..ProviderPatch::default()
        };
        assert_eq!(
            env.admin.update(&env.root, provider, 1, disable).await,
            Ok(2)
        );
        sqlx::query!(
            "UPDATE identity_providers SET config = $2 WHERE id = $1",
            to_uuid(provider.ulid()),
            saml_config_pinning(&[expired_key()])
        )
        .execute(&env.pool)
        .await
        .unwrap();

        let enable = ProviderPatch {
            enabled: Some(true),
            ..ProviderPatch::default()
        };
        assert!(matches!(
            env.admin.update(&env.root, provider, 2, enable).await,
            Err(IdentityError::Validation(_))
        ));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn directory_names_the_headers_the_authentication_methods_read() {
    bounded(async {
        let env = setup("identity_providers_header_names").await;
        let empty = IdentityDirectory::load(env.repo.clone()).await.unwrap();
        assert!(empty.identity_header_names().is_empty());
        assert!(empty.webhook_header_names().is_empty());

        create(
            &env,
            draft(
                None,
                "proxy",
                ProviderKind::Oauth2Proxy,
                json!({
                    "user_id_header": "X-Forwarded-User",
                    "email_header": "X-Forwarded-Email",
                    "team_header": "X-Forwarded-Team",
                }),
            ),
        )
        .await;
        create(
            &env,
            draft(
                None,
                "hook",
                ProviderKind::CustomAuthWebhook,
                json!({
                    "url": "https://hook.example.test/auth", "timeout_ms": 2000,
                    "mode": "exclusive", "header_allowlist": ["X-Tenant"],
                }),
            ),
        )
        .await;
        let directory = IdentityDirectory::load(env.repo.clone()).await.unwrap();
        let mut identity = directory.identity_header_names();
        identity.sort();
        assert_eq!(
            identity,
            ["X-Forwarded-Email", "X-Forwarded-Team", "X-Forwarded-User"]
        );
        assert_eq!(directory.webhook_header_names(), ["X-Tenant"]);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn writes_refuse_an_unusable_idempotency_key_before_changing_anything() {
    bounded(async {
        let env = setup("identity_providers_bad_idem").await;
        env.grant(&["org_idp", "jwt_auth", "jwt_key_mapping"]).await;
        let provider = create(&env, oidc(Some(env.org_a()), "org")).await;
        let jwt_provider = create(&env, jwt(Some(env.org_a()), "jwt", "gateway")).await;
        let key = ApiKeyId::new(env.a.key);
        let draft = group(MappingTargetSpec::Org(env.org_a(), Role::OrgAdmin), false);

        for bad in [String::new(), "k".repeat(300)] {
            assert!(
                matches!(
                    env.admin
                        .create_mapping(&env.root, provider, draft.clone(), &bad)
                        .await,
                    Err(IdentityError::Validation(_))
                ),
                "role mapping with a {}-byte key",
                bad.len()
            );
            assert!(
                matches!(
                    env.admin
                        .create_jwt_key_mapping(
                            &env.root,
                            jwt_provider,
                            claim_mapping("team", "eng", key.ulid()),
                            &bad
                        )
                        .await,
                    Err(IdentityError::Validation(_))
                ),
                "jwt key mapping with a {}-byte key",
                bad.len()
            );
        }
        assert!(
            env.admin
                .list_mappings(&env.root, provider)
                .await
                .unwrap()
                .is_empty()
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_read_only_role_cannot_delete_a_role_mapping() {
    bounded(async {
        let env = setup("identity_providers_viewer_delete").await;
        env.grant(&["org_idp"]).await;
        let provider = create(&env, oidc(Some(env.org_a()), "org")).await;
        let mapping = env
            .admin
            .create_mapping(
                &env.root,
                provider,
                group(MappingTargetSpec::Org(env.org_a(), Role::OrgAdmin), false),
                &idem(),
            )
            .await
            .unwrap();

        assert_eq!(
            env.admin
                .delete_mapping(&env.viewer(), provider, mapping)
                .await,
            Err(IdentityError::Forbidden)
        );
        assert_eq!(
            env.admin
                .list_mappings(&env.root, provider)
                .await
                .unwrap()
                .len(),
            1
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn blank_names_claims_and_match_values_are_refused() {
    bounded(async {
        let env = setup("identity_providers_blank_values").await;
        env.grant(&["org_idp", "jwt_auth", "jwt_key_mapping"]).await;
        let provider = create(&env, oidc(Some(env.org_a()), "org")).await;
        let jwt_provider = create(&env, jwt(Some(env.org_a()), "jwt", "gateway")).await;
        let target = MappingTargetSpec::Org(env.org_a(), Role::OrgAdmin);
        let key = ApiKeyId::new(env.a.key);

        assert!(matches!(
            env.admin
                .create(&env.root, oidc(Some(env.org_a()), "   "), &idem())
                .await,
            Err(IdentityError::Validation(_))
        ));
        for blank in [
            MappingMatch::Group(String::new()),
            MappingMatch::ScimGroup(String::new()),
            MappingMatch::ClaimValue {
                claim: String::new(),
                value: "x".to_owned(),
            },
            MappingMatch::ClaimValue {
                claim: "dept".to_owned(),
                value: String::new(),
            },
        ] {
            let draft = MappingDraft {
                match_: blank.clone(),
                target,
                confirm_platform_role: false,
            };
            assert!(
                matches!(
                    env.admin
                        .create_mapping(&env.root, provider, draft, &idem())
                        .await,
                    Err(IdentityError::Validation(_))
                ),
                "{blank:?}"
            );
        }

        let mapping = env
            .admin
            .create_jwt_key_mapping(
                &env.root,
                jwt_provider,
                claim_mapping("team", "eng", key.ulid()),
                &idem(),
            )
            .await
            .unwrap();
        for patch in [
            JwtKeyMappingPatch {
                claim_name: Some("  ".to_owned()),
                ..JwtKeyMappingPatch::default()
            },
            JwtKeyMappingPatch {
                claim_value: Some(String::new()),
                ..JwtKeyMappingPatch::default()
            },
        ] {
            assert!(matches!(
                env.admin
                    .update_jwt_key_mapping(&env.root, mapping, 1, patch)
                    .await,
                Err(IdentityError::Validation(_))
            ));
        }
        env.close().await;
    })
    .await;
}
