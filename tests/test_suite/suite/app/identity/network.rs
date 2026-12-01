//! Layered IP allowlists and key route ACLs on the single API authentication entry (plan Task 25;
//! design §8.21.9, §8.17.4 `scoped_ip_allowlist` and `key_route_acl`; D4, D44, L-3, R-16).

use std::collections::{BTreeMap, BTreeSet};
use std::net::IpAddr;
use std::sync::Arc;

use jiff::{SignedDuration, Timestamp};
use litellm_app::admin::keys::{KeyRequest, KeyStores, Keys, OwnerRef};
use litellm_app::auth::{AuthConfig, AuthError, Credentials, RequestContext};
use litellm_app::identity::api_auth::{ApiAuthentication, ApiAuthenticator, IdentityAuth};
use litellm_app::identity::directory::IdentityDirectory;
use litellm_app::identity::local::{LocalLogin, LoginError, LoginResult};
use litellm_app::identity::sessions::Sessions;
use litellm_app::license::{
    Gate, GateCounters, GatedConfigSource, GatedObject, LicenseError, LicenseEvaluator,
    LicenseHandle, LicenseService,
};
use litellm_app::{OsSecretRng, UlidGen};
use litellm_domain::authz::{Caller, KeyScope, Role, Subject};
use litellm_domain::identity::AuthSettings;
use litellm_domain::identity::mapping::RoleSync;
use litellm_domain::identity::network::HARNESS_INFERENCE_ROUTES;
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::ids::{ApiKeyId, EventId, IdentityProviderId, LicenseId, UserId};
use litellm_domain::keys::RotationPolicy;
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::{GatedConfig, WriteClass};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_identity::{Argon2Hasher, HibpClient, HttpWebhookClient};
use litellm_infra_license::Ed25519Verifier;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::identity::PgIdentityRepo;
use litellm_infra_postgres::ids::{to_uuid, ts_from_micros};
use litellm_infra_postgres::keys::PgKeyRepo;
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::logins::PgLoginRepo;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_infra_redis::{KeySpace, RedisFlowStore, RedisLoginThrottle, RedisSessionStore};
use litellm_license_signer::{sign_license, sign_srl};
use litellm_ports::identity::ProviderMode;
use litellm_ports::identity::{
    IdentityRepo, LoginRepo, NewProvider, PasswordHasher, ProviderDraft,
};
use litellm_ports::keys::{Issued, KeyError};
use litellm_ports::tenancy::{Actor, AuditActorKind, AuditEntry};
use litellm_test_suite::license_keys::TestKeys as LicenseKeys;
use litellm_test_suite::redis::TestRedis;
use litellm_test_suite::webhook_peer::{Reply, WebhookPeer};
use litellm_util::secret::SecretValue;
use serde_json::json;
use ulid::Ulid;

use crate::app::auth::{CountingRepo, Running, start};
use crate::app::keys::{Fx, TestClock, body, fixture, request};
use crate::infra_identity::webhook::{Redirected, SECRET, StaticSecrets, loopback_policy};
use crate::infra_redis::limiter::connect;
use crate::support::bounded;

const PROXY: [u8; 4] = [10, 0, 0, 2];
const MASTER: &str = "bootstrap-master-key-for-tests-0001";
const DAY: SignedDuration = SignedDuration::from_hours(24);

type Ext =
    IdentityAuth<PgIdentityRepo, Redirected<StaticSecrets>, PgIdentityRepo, TestClock, UlidGen>;
type Api =
    ApiAuthenticator<CountingRepo, litellm_infra_redis::RedisLimiter, TestClock, UlidGen, Ext>;
pub(in crate::app) type NetKeys = Keys<
    PgKeyRepo,
    PgIdempotencyRepo,
    PgTenancyRepo,
    OsSecretRng,
    TestClock,
    UlidGen,
    PgLicenseRepo,
>;

fn at_route(client: IpAddr, route: &str) -> RequestContext {
    RequestContext {
        peer: IpAddr::from(PROXY),
        client_ip: client,
        method: "POST".to_owned(),
        route: route.to_owned(),
        trusted_peer: true,
        identity_headers: BTreeMap::new(),
        webhook_headers: BTreeMap::new(),
    }
}

fn from(client: &str) -> RequestContext {
    at_route(client.parse().unwrap(), "/v1/chat/completions")
}

fn route(path: &str) -> RequestContext {
    at_route("10.1.2.9".parse().unwrap(), path)
}

fn bearer(issued: &Issued) -> Credentials {
    Credentials::Bearer(issued.secret.clone())
}

fn nets(list: &[&str]) -> Vec<ipnet::IpNet> {
    list.iter().map(|n| n.parse().unwrap()).collect()
}

fn texts(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| (*s).to_owned()).collect()
}

fn audit() -> AuditEntry {
    AuditEntry {
        id: EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::System,
        actor_id: "test".to_owned(),
    }
}

struct Licensing {
    keys: LicenseKeys,
    handle: LicenseHandle,
    evaluator: LicenseEvaluator<PgLicenseRepo, Ed25519Verifier>,
    service: LicenseService<PgLicenseRepo, Ed25519Verifier, UlidGen>,
}

pub(in crate::app) struct Rig {
    pub(in crate::app) fx: Fx,
    run: Running,
    identity: PgIdentityRepo,
    directory: IdentityDirectory<PgIdentityRepo>,
    api: Api,
    keys: NetKeys,
    gate: Gate<PgLicenseRepo, UlidGen>,
    licensing: Licensing,
    _peer: WebhookPeer,
}

impl Rig {
    pub(in crate::app) async fn new(case: &str) -> Rig {
        Rig::with_config(case, AuthConfig::default()).await
    }

    async fn with_config(case: &str, cfg: AuthConfig) -> Rig {
        let fx = fixture(case).await;
        let run = start(&fx, case, cfg).await;
        let identity = PgIdentityRepo::new(&fx.h.pools);
        let directory = IdentityDirectory::load(identity.clone()).await.unwrap();
        let peer = WebhookPeer::start(SECRET, |_| {
            Reply::Signed(json!({"decision": "deny", "ttl_seconds": 1}).to_string())
        })
        .await
        .unwrap();
        let client = Redirected::new(
            HttpWebhookClient::with_policy(
                &HttpClients::new(HttpConfig::default()).unwrap(),
                loopback_policy(),
                StaticSecrets(SECRET),
            ),
            peer.url(),
        );
        let external = IdentityAuth::new(
            directory.clone(),
            client,
            identity.clone(),
            fx.clock.clone(),
            UlidGen,
        );
        let api = ApiAuthenticator::with_external(run.authenticator(), external);
        let license_repo = PgLicenseRepo::new(&fx.h.pools, Arc::new(UlidGen));
        let lic_keys = LicenseKeys::load().unwrap();
        let (handle, writer) = LicenseHandle::new();
        let verifier = || Ed25519Verifier::new(lic_keys.trusted().unwrap());
        let counters = Arc::new(GateCounters::default());
        let licensing = Licensing {
            evaluator: LicenseEvaluator::new(license_repo.clone(), verifier(), writer),
            service: LicenseService::new(
                license_repo.clone(),
                verifier(),
                handle.clone(),
                Arc::clone(&counters),
                UlidGen,
            ),
            keys: lic_keys,
            handle: handle.clone(),
        };
        let gate = Gate::new(handle, license_repo, UlidGen, counters);
        let keys = Keys::new(
            KeyStores {
                repo: PgKeyRepo::new(&fx.h.pools),
                idempotency: PgIdempotencyRepo::new(&fx.h.pools),
                tenancy: PgTenancyRepo::new(&fx.h.pools),
            },
            OsSecretRng,
            fx.clock.clone(),
            UlidGen,
            RotationPolicy::default(),
            gate.clone(),
        );
        Rig {
            fx,
            run,
            identity,
            directory,
            api,
            keys,
            gate,
            licensing,
            _peer: peer,
        }
    }

    pub(in crate::app) async fn stop(self) {
        self.run.stop().await;
    }

    pub(in crate::app) fn keys(&self) -> &NetKeys {
        &self.keys
    }

    pub(in crate::app) fn gate(&self) -> &Gate<PgLicenseRepo, UlidGen> {
        &self.gate
    }

    pub(in crate::app) async fn principal(
        &self,
        key: &Issued,
    ) -> Arc<litellm_app::auth::Principal> {
        self.api
            .authenticate_inference(Some(&bearer(key)), &from("10.0.0.1"))
            .await
            .unwrap()
    }

    pub(in crate::app) async fn caught_up(&mut self) {
        self.run.caught_up(&self.fx).await;
    }

    async fn pg_now(&self) -> Timestamp {
        let us = sqlx::query_scalar!(
            r#"SELECT (extract(epoch from transaction_timestamp()) * 1000000)::bigint AS "us!""#
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap();
        ts_from_micros(us).unwrap()
    }

    pub(in crate::app) async fn grant(&self, features: &[&str]) -> LicenseId {
        let now = self.pg_now().await;
        let id = LicenseId::new(Ulid::new());
        let key = self.licensing.keys.key("lic-test-a").unwrap();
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
        self.licensing
            .service
            .import(&self.fx.h.root, &[envelope], &Ulid::new().to_string())
            .await
            .unwrap();
        self.licensing.evaluator.evaluate_once().await.unwrap();
        id
    }

    pub(in crate::app) async fn revoke(&self, id: LicenseId) {
        let key = self.licensing.keys.key("srl-test-a").unwrap();
        let payload = serde_json::to_vec(&json!({
            "srl_id": "srl-1",
            "sequence": 1,
            "issued_at": "2026-01-01T00:00:00Z",
            "revoked": [{"license_id": id.to_string(), "revoked_at": "2026-01-01T00:00:00Z", "reason": "test"}],
        }))
        .unwrap();
        let envelope = sign_srl(&payload, &key.signer(), &key.trusted_key()).unwrap();
        self.licensing
            .service
            .import(&self.fx.h.root, &[envelope], &Ulid::new().to_string())
            .await
            .unwrap();
        self.licensing.evaluator.evaluate_once().await.unwrap();
        assert!(
            self.licensing
                .handle
                .load()
                .features
                .iter()
                .next()
                .is_none()
        );
    }

    async fn settings(&self, change: impl FnOnce(&mut AuthSettings)) {
        let (mut settings, version) = self.identity.get_auth_settings().await.unwrap();
        change(&mut settings);
        self.identity
            .update_auth_settings(&audit(), version, &settings, false)
            .await
            .unwrap();
        self.directory.reload().await.unwrap();
    }

    async fn set_org_cidrs(&self, cidrs: &[&str]) {
        sqlx::query!(
            "UPDATE organizations SET allowed_cidrs = $2::text[]::cidr[] WHERE id = $1",
            to_uuid(self.fx.org.ulid()),
            &texts(cidrs)
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
        self.directory.reload().await.unwrap();
    }

    fn key_request(
        &self,
        scopes: &[KeyScope],
        cidrs: Option<&[&str]>,
        routes: Option<&[&str]>,
    ) -> KeyRequest {
        KeyRequest {
            scopes: scopes.iter().copied().collect(),
            allowed_cidrs: cidrs.map(nets),
            allowed_routes: routes.map(texts),
            ..request(self.fx.team, OwnerRef::User(self.fx.owner))
        }
    }

    pub(in crate::app) async fn create(
        &self,
        name: &str,
        cidrs: Option<&[&str]>,
        routes: Option<&[&str]>,
    ) -> Result<Issued, KeyError> {
        self.create_with(name, &[KeyScope::Inference], cidrs, routes)
            .await
    }

    async fn create_with(
        &self,
        name: &str,
        scopes: &[KeyScope],
        cidrs: Option<&[&str]>,
        routes: Option<&[&str]>,
    ) -> Result<Issued, KeyError> {
        self.keys
            .create(
                &self.fx.admin,
                self.key_request(scopes, cidrs, routes),
                name,
                &body(name),
            )
            .await
    }

    async fn inference(&self, key: &Issued, ctx: &RequestContext) -> Result<(), AuthError> {
        self.api
            .authenticate_inference(Some(&bearer(key)), ctx)
            .await
            .map(|principal| assert_eq!(principal.key, Some(key.key)))
    }

    async fn admin(&self, key: &Issued, ctx: &RequestContext) -> Result<(), AuthError> {
        self.api
            .authenticate_admin(Some(&bearer(key)), ctx)
            .await
            .map(drop)
    }

    async fn stored(&self, key: ApiKeyId) -> (Option<Vec<String>>, Option<Vec<String>>) {
        let row = sqlx::query!(
            r#"SELECT allowed_cidrs::text[] AS "cidrs?", allowed_routes AS "routes?"
                 FROM api_keys WHERE id = $1"#,
            to_uuid(key.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap();
        (row.cidrs, row.routes)
    }
}

const LICENSED: [&str; 2] = ["scoped_ip_allowlist", "key_route_acl"];

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn layers_are_intersected() {
    bounded(async {
        let rig = Rig::new("net_layers").await;
        rig.grant(&LICENSED).await;
        let narrow = rig
            .create("narrow", Some(&["10.1.2.0/24"]), None)
            .await
            .unwrap();
        let open = rig.create("open", None, None).await.unwrap();

        for client in ["192.0.2.1", "10.1.3.1", "10.1.2.9"] {
            assert_eq!(
                rig.inference(&open, &from(client)).await,
                Ok(()),
                "no layer is configured: {client}"
            );
        }

        rig.settings(|s| s.ip_allowlist = Some(nets(&["10.0.0.0/8"])))
            .await;
        rig.set_org_cidrs(&["10.1.0.0/16"]).await;

        assert_eq!(rig.inference(&narrow, &from("10.1.2.9")).await, Ok(()));
        assert_eq!(rig.admin(&narrow, &from("10.1.2.9")).await, Ok(()));
        for client in ["10.1.3.1", "10.2.0.1", "192.0.2.1"] {
            assert_eq!(
                rig.inference(&narrow, &from(client)).await,
                Err(AuthError::Forbidden),
                "{client}"
            );
            assert_eq!(
                rig.admin(&narrow, &from(client)).await,
                Err(AuthError::Forbidden),
                "{client}"
            );
        }
        assert_eq!(
            rig.inference(&open, &from("10.1.3.1")).await,
            Ok(()),
            "an unconfigured key layer does not restrict"
        );
        assert_eq!(
            rig.inference(&open, &from("10.2.0.1")).await,
            Err(AuthError::Forbidden),
            "the organization layer rejects what platform and key accept"
        );

        rig.set_org_cidrs(&["0.0.0.0/0"]).await;
        assert_eq!(
            rig.inference(&open, &from("192.0.2.1")).await,
            Err(AuthError::Forbidden),
            "the platform layer rejects what organization and key accept"
        );
        assert_eq!(rig.inference(&open, &from("10.9.9.9")).await, Ok(()));
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn existing_scoped_allowlist_keeps_enforcing_without_license() {
    bounded(async {
        let rig = Rig::new("net_license_removed").await;
        let license = rig.grant(&LICENSED).await;
        let restricted = rig
            .create("restricted", Some(&["10.1.0.0/16"]), Some(&["/v1/chat/*"]))
            .await
            .unwrap();
        let plain = rig.create("plain", None, None).await.unwrap();
        rig.set_org_cidrs(&["10.0.0.0/8"]).await;
        assert_eq!(rig.inference(&restricted, &from("10.1.2.9")).await, Ok(()));
        assert_eq!(rig.inference(&plain, &from("10.7.7.7")).await, Ok(()));

        rig.revoke(license).await;

        assert_eq!(rig.inference(&restricted, &from("10.1.2.9")).await, Ok(()));
        assert_eq!(
            rig.inference(&restricted, &from("10.2.0.1")).await,
            Err(AuthError::Forbidden),
            "the key allowlist outlives the license"
        );
        assert_eq!(
            rig.inference(&restricted, &route_at("10.1.2.9", "/v1/embeddings"))
                .await,
            Err(AuthError::Forbidden),
            "the key route ACL outlives the license"
        );
        assert_eq!(
            rig.inference(&plain, &from("192.0.2.1")).await,
            Err(AuthError::Forbidden),
            "the organization allowlist outlives the license"
        );

        assert!(matches!(
            rig.create("new-cidrs", Some(&["10.1.0.0/16"]), None).await,
            Err(KeyError::LicenseRequired {
                feature: FeatureId::ScopedIpAllowlist
            })
        ));
        assert!(matches!(
            rig.create("new-routes", None, Some(&["/v1/chat/*"])).await,
            Err(KeyError::LicenseRequired {
                feature: FeatureId::KeyRouteAcl
            })
        ));
        assert!(
            rig.create("new-plain", None, None).await.is_ok(),
            "a key without allowlist is core"
        );

        let cidrs = |list: &[&str]| GatedConfig::Cidrs(nets(list).into_iter().collect());
        let object = GatedObject {
            kind: "api_key",
            id: restricted.key.to_string(),
            org: Some(rig.fx.org),
        };
        assert_eq!(
            rig.gate
                .check_write(
                    &rig.fx.admin,
                    FeatureId::ScopedIpAllowlist,
                    Some(&cidrs(&["10.1.0.0/16", "10.2.0.0/16"])),
                    Some(&cidrs(&["10.1.0.0/16"])),
                    &object
                )
                .await,
            Ok(WriteClass::Narrow),
            "narrowing an allowlist is allowed without the license"
        );
        assert!(matches!(
            rig.gate
                .check_write(
                    &rig.fx.admin,
                    FeatureId::ScopedIpAllowlist,
                    Some(&cidrs(&["10.1.0.0/16"])),
                    Some(&cidrs(&["10.1.0.0/16", "10.2.0.0/16"])),
                    &object
                )
                .await,
            Err(LicenseError::LicenseRequired { .. })
        ));
        rig.stop().await;
    })
    .await;
}

fn route_at(client: &str, path: &str) -> RequestContext {
    at_route(client.parse().unwrap(), path)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn platform_allowlist_is_core() {
    bounded(async {
        let cfg = AuthConfig {
            master_key: Some(SecretValue::new(MASTER)),
            break_glass: true,
            ..AuthConfig::default()
        };
        let rig = Rig::with_config("net_platform_core", cfg).await;
        let key = rig.create("core", None, None).await.unwrap();
        rig.run
            .authenticator()
            .bootstrap(
                &SecretValue::new(MASTER),
                "admin@example.com",
                &SecretValue::new("a-long-enough-password-0001"),
                &Argon2Hasher::new(),
                IpAddr::from([10, 0, 0, 1]),
            )
            .await
            .unwrap();
        rig.settings(|s| s.ip_allowlist = Some(nets(&["203.0.113.0/24"])))
            .await;

        assert_eq!(rig.inference(&key, &from("203.0.113.9")).await, Ok(()));
        assert_eq!(rig.admin(&key, &from("203.0.113.9")).await, Ok(()));
        assert_eq!(
            rig.inference(&key, &from("198.51.100.1")).await,
            Err(AuthError::Forbidden)
        );
        assert_eq!(
            rig.admin(&key, &from("198.51.100.1")).await,
            Err(AuthError::Forbidden)
        );
        let master = Credentials::Bearer(SecretValue::new(MASTER));
        assert!(
            rig.api
                .authenticate_admin(Some(&master), &from("203.0.113.9"))
                .await
                .is_ok()
        );
        assert_eq!(
            rig.api
                .authenticate_admin(Some(&master), &from("198.51.100.1"))
                .await
                .map(drop),
            Err(AuthError::Forbidden),
            "the break-glass master key is inside the platform allowlist too"
        );

        rig.settings(|s| s.ip_allowlist = Some(Vec::new())).await;
        assert_eq!(
            rig.inference(&key, &from("203.0.113.9")).await,
            Err(AuthError::Forbidden),
            "a configured empty allowlist denies everything"
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn route_acl_and_admin_only_routes() {
    bounded(async {
        let cfg = AuthConfig {
            fail_threshold: 1_000,
            ..AuthConfig::default()
        };
        let rig = Rig::with_config("net_routes", cfg).await;
        rig.grant(&LICENSED).await;
        let embeddings = rig
            .create("embed", None, Some(&["/v1/embeddings"]))
            .await
            .unwrap();
        assert_eq!(
            rig.inference(&embeddings, &route("/v1/embeddings")).await,
            Ok(())
        );
        for path in [
            "/v1/chat/completions",
            "/v1/embeddings/",
            "/V1/embeddings",
            "/v1/embeddings/../chat/completions",
            "/v1/chat/../embeddings",
            "/v1/%65mbeddings",
            "/v1/embeddings%2f",
            "/v1//embeddings",
            "/v1/./embeddings",
            "/v1/embeddings?x=1",
            "/v1/embeddings#x",
            "/v1/embeddings\\",
            "v1/embeddings",
            "/v1/embeddings/x",
            "",
        ] {
            assert_eq!(
                rig.inference(&embeddings, &route(path)).await,
                Err(AuthError::Forbidden),
                "{path:?}"
            );
        }

        let wildcard = rig
            .create("wild", None, Some(&["/v1/fine_tuning/*"]))
            .await
            .unwrap();
        for path in ["/v1/fine_tuning/jobs", "/v1/fine_tuning"] {
            assert_eq!(
                rig.inference(&wildcard, &route(path)).await,
                Ok(()),
                "{path}"
            );
        }
        for path in [
            "/v1/fine_tuning_evil",
            "/v1/fine_tuning/../chat/completions",
            "/v1/fine_tuning/jobs/",
            "/v1/%66ine_tuning/jobs",
            "/v1/chat/completions",
        ] {
            assert_eq!(
                rig.inference(&wildcard, &route(path)).await,
                Err(AuthError::Forbidden),
                "{path}"
            );
        }

        rig.settings(|s| s.admin_only_routes = texts(&["/v1/fine_tuning/*"]))
            .await;
        let plain = rig.create("plain", None, None).await.unwrap();
        let admin = rig
            .create_with(
                "admin",
                &[KeyScope::Inference, KeyScope::AdminRead],
                None,
                None,
            )
            .await
            .unwrap();
        assert_eq!(
            rig.inference(&plain, &route("/v1/chat/completions")).await,
            Ok(())
        );
        for path in [
            "/v1/fine_tuning/jobs",
            "/v1/fine_tuning",
            "/v1/fine_tuning/jobs/",
            "/v1/chat/../fine_tuning/jobs",
            "/v1/%66ine_tuning/jobs",
            "/v1//fine_tuning/jobs",
        ] {
            assert_eq!(
                rig.inference(&plain, &route(path)).await,
                Err(AuthError::Forbidden),
                "a key without an admin scope: {path}"
            );
            assert_eq!(rig.inference(&admin, &route(path)).await, Ok(()), "{path}");
        }
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn denials_count_toward_ip_throttle() {
    bounded(async {
        let rig = Rig::new("net_throttle").await;
        rig.grant(&LICENSED).await;
        let key = rig
            .create("bound", Some(&["10.1.2.0/24"]), None)
            .await
            .unwrap();
        let outsider = from("192.0.2.7");
        for n in 1..=AuthConfig::default().fail_threshold {
            assert_eq!(
                rig.inference(&key, &outsider).await,
                Err(AuthError::Forbidden),
                "denial {n}"
            );
        }
        let refused = rig.inference(&key, &outsider).await;
        assert!(
            matches!(refused, Err(AuthError::Throttled { .. })),
            "{refused:?}"
        );
        assert!(matches!(
            rig.admin(&key, &outsider).await,
            Err(AuthError::Throttled { .. })
        ));
        assert_eq!(
            rig.inference(&key, &from("10.1.2.9")).await,
            Ok(()),
            "another client behind the same proxy is not throttled"
        );

        let route_bound = rig
            .create("route-bound", None, Some(&["/v1/embeddings"]))
            .await
            .unwrap();
        let wrong = route_at("198.51.100.4", "/v1/chat/completions");
        for n in 1..=AuthConfig::default().fail_threshold {
            assert_eq!(
                rig.inference(&route_bound, &wrong).await,
                Err(AuthError::Forbidden),
                "route denial {n}"
            );
        }
        assert!(matches!(
            rig.inference(&route_bound, &wrong).await,
            Err(AuthError::Throttled { .. })
        ));
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn rotation_copies_allowlist_and_routes() {
    bounded(async {
        let rig = Rig::new("net_rotation").await;
        let license = rig.grant(&LICENSED).await;
        let first = rig
            .create(
                "rotating",
                Some(&["10.1.2.0/24", "2001:db8::/32"]),
                Some(&["/v1/chat/*"]),
            )
            .await
            .unwrap();
        let stored = rig.stored(first.key).await;
        assert_eq!(
            stored,
            (
                Some(texts(&["10.1.2.0/24", "2001:db8::/32"])),
                Some(texts(&["/v1/chat/*"]))
            )
        );
        rig.revoke(license).await;

        let successor = rig
            .keys
            .rotate(&rig.fx.admin, first.key, "rotate-1", &body("rotate-1"))
            .await
            .unwrap();
        assert_eq!(rig.stored(successor.key).await, stored);
        assert_eq!(rig.inference(&successor, &from("10.1.2.9")).await, Ok(()));
        assert_eq!(
            rig.inference(&successor, &from("192.0.2.1")).await,
            Err(AuthError::Forbidden),
            "a rotated key never becomes unrestricted"
        );
        assert_eq!(
            rig.inference(&successor, &route_at("10.1.2.9", "/v1/embeddings"))
                .await,
            Err(AuthError::Forbidden)
        );

        let (_lock, lease) = rig.fx.lease().await;
        let pending = rig.fx.pending(&lease, successor.key).await;
        assert_eq!(
            rig.stored(pending).await,
            stored,
            "a pending claim copies both columns"
        );
        let claimed = rig
            .keys
            .claim(&rig.fx.admin, pending, "claim-1", &body("claim-1"))
            .await
            .unwrap();
        assert_eq!(rig.stored(claimed.key).await, stored);
        assert_eq!(
            rig.inference(&claimed, &from("192.0.2.1")).await,
            Err(AuthError::Forbidden)
        );
        assert_eq!(rig.inference(&claimed, &from("10.1.2.9")).await, Ok(()));
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn ipv4_mapped_clients_match_ipv4_allowlists() {
    bounded(async {
        let rig = Rig::new("net_mapped").await;
        rig.grant(&LICENSED).await;
        let v4 = rig
            .create("v4", Some(&["10.1.2.0/24"]), None)
            .await
            .unwrap();
        let v6 = rig
            .create("v6", Some(&["2001:db8::/32"]), None)
            .await
            .unwrap();
        assert_eq!(rig.inference(&v4, &from("::ffff:10.1.2.9")).await, Ok(()));
        assert_eq!(
            rig.inference(&v4, &from("::ffff:10.1.3.9")).await,
            Err(AuthError::Forbidden)
        );
        assert_eq!(
            rig.inference(&v4, &from("2001:db8::1")).await,
            Err(AuthError::Forbidden)
        );
        assert_eq!(rig.inference(&v6, &from("2001:db8::1")).await, Ok(()));
        assert_eq!(
            rig.inference(&v6, &from("2001:db9::1")).await,
            Err(AuthError::Forbidden)
        );
        assert_eq!(
            rig.inference(&v6, &from("::ffff:10.1.2.9")).await,
            Err(AuthError::Forbidden),
            "a mapped IPv4 address is not inside an IPv6 allowlist"
        );

        rig.settings(|s| s.ip_allowlist = Some(nets(&["10.0.0.0/8"])))
            .await;
        let open = rig.create("open", None, None).await.unwrap();
        assert_eq!(rig.inference(&open, &from("::ffff:10.9.9.9")).await, Ok(()));
        assert_eq!(
            rig.inference(&open, &from("::ffff:192.0.2.1")).await,
            Err(AuthError::Forbidden)
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn key_writes_refuse_entries_that_can_never_match() {
    bounded(async {
        let rig = Rig::new("net_write_validation").await;
        rig.grant(&LICENSED).await;
        for cidrs in [
            vec!["::ffff:10.0.0.0/104"],
            vec!["10.0.0.0/8", "::ffff:0:0/96"],
        ] {
            assert!(
                matches!(
                    rig.create("bad-net", Some(&cidrs), None).await,
                    Err(KeyError::Validation(_))
                ),
                "{cidrs:?}"
            );
        }
        for routes in [
            vec!["/v1/chat*"],
            vec!["/a/../b"],
            vec!["/v1/chat/"],
            vec!["/v1/%63hat"],
            vec![""],
        ] {
            assert!(
                matches!(
                    rig.create("bad-route", None, Some(&routes)).await,
                    Err(KeyError::Validation(_))
                ),
                "{routes:?}"
            );
        }
        let rows = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM api_keys"#)
            .fetch_one(&rig.fx.h.pool)
            .await
            .unwrap();
        assert_eq!(rows, 0, "nothing was written");
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn gated_configs_list_key_allowlists_and_routes() {
    bounded(async {
        let rig = Rig::new("net_gated_configs").await;
        let license = rig.grant(&LICENSED).await;
        let cidrs = rig
            .create("with-cidrs", Some(&["10.1.0.0/16"]), None)
            .await
            .unwrap();
        let routes = rig
            .create("with-routes", None, Some(&["/v1/embeddings"]))
            .await
            .unwrap();
        rig.create("plain", None, None).await.unwrap();
        assert!(rig.keys.gated_configs(None).await.unwrap().is_empty());

        rig.revoke(license).await;

        let listed: Vec<(FeatureId, String, &str)> = rig
            .keys
            .gated_configs(None)
            .await
            .unwrap()
            .into_iter()
            .map(|e| (e.feature, e.object_id, e.object_kind))
            .collect();
        assert_eq!(listed.len(), 2, "{listed:?}");
        assert!(listed.contains(&(
            FeatureId::ScopedIpAllowlist,
            cidrs.key.to_string(),
            "api_key"
        )));
        assert!(listed.contains(&(FeatureId::KeyRouteAcl, routes.key.to_string(), "api_key")));
        let owner = rig.keys.gated_configs(Some(rig.fx.org)).await.unwrap();
        assert!(owner.iter().all(|e| e.owner_org == Some(rig.fx.org)));
        assert_eq!(owner.len(), 2);
        let other = rig.fx.h.org("elsewhere").await;
        assert!(
            rig.keys
                .gated_configs(Some(other))
                .await
                .unwrap()
                .is_empty()
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn selected_entities_are_held_to_the_same_layers() {
    bounded(async {
        let rig = Rig::new("net_selected").await;
        let id = IdentityProviderId::new(Ulid::new());
        let new = NewProvider {
            id,
            draft: ProviderDraft {
                owner_org: None,
                name: format!("proxy-{id}"),
                kind: ProviderKind::Oauth2Proxy,
                enabled: true,
                mode: ProviderMode::Active,
                config: json!({"user_id_header": "X-Forwarded-User"}),
                credential_id: None,
                aux_credential_id: None,
                max_role: Role::Member,
                role_sync: RoleSync::Sync,
                jit_enabled: false,
            },
            created_by_user: None,
            created_by_role: Some(Role::PlatformAdmin),
        };
        rig.identity
            .create_provider(&audit(), &new, None)
            .await
            .unwrap();
        rig.directory.reload().await.unwrap();
        rig.set_org_cidrs(&["10.1.0.0/16"]).await;

        let proxied = |client: &str| {
            let mut ctx = from(client);
            ctx.identity_headers =
                BTreeMap::from([("x-forwarded-user".to_owned(), rig.fx.owner.to_string())]);
            ctx
        };
        let inside = rig
            .api
            .authenticate_inference(None, &proxied("10.1.2.9"))
            .await
            .unwrap();
        assert_eq!(inside.user, Some(rig.fx.owner));
        assert_eq!(
            rig.api
                .authenticate_inference(None, &proxied("192.0.2.1"))
                .await
                .map(drop),
            Err(AuthError::Forbidden)
        );
        assert_eq!(
            rig.api
                .authenticate_admin(None, &proxied("192.0.2.1"))
                .await
                .map(drop),
            Err(AuthError::Forbidden)
        );
        rig.stop().await;
    })
    .await;
}

type Login = LocalLogin<
    PgLoginRepo,
    Argon2Hasher,
    HibpClient,
    RedisLoginThrottle,
    RedisFlowStore,
    RedisSessionStore,
    TestClock,
    PgIdentityRepo,
    UlidGen,
>;

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn login_endpoint_allowlist() {
    bounded(async {
        let case = "net_login";
        let fx = fixture(case).await;
        let redis = TestRedis::new(case).unwrap();
        let identity = PgIdentityRepo::new(&fx.h.pools);
        let logins = PgLoginRepo::new(&fx.h.pools);
        let directory = IdentityDirectory::load(identity.clone()).await.unwrap();
        let client = connect(&redis).await;
        let keys = || KeySpace::new(redis.prefix());
        let sessions = Arc::new(Sessions::new(
            Arc::new(logins.clone()),
            RedisSessionStore::new(client.clone(), keys()),
            directory.clone(),
            fx.clock.clone(),
        ));
        let login: Login = LocalLogin::new(
            Argon2Hasher::new(),
            HibpClient::new(&HttpClients::new(HttpConfig::default()).unwrap()),
            RedisLoginThrottle::new(client.clone(), keys()),
            RedisFlowStore::new(client, keys()),
            Arc::clone(&sessions),
            UlidGen,
        );
        let password = "correct horse battery staple";
        let user: UserId = fx.h.user("kate@example.test", None).await;
        let phc = Argon2Hasher::new()
            .hash(&SecretValue::new(password))
            .await
            .unwrap();
        logins.set_password(&audit(), user, &phc).await.unwrap();
        let (mut settings, version) = identity.get_auth_settings().await.unwrap();
        settings.login_ip_allowlist = Some(nets(&["198.51.100.0/24"]));
        identity
            .update_auth_settings(&audit(), version, &settings, false)
            .await
            .unwrap();
        directory.reload().await.unwrap();

        let attempt = |client: &str| {
            let ctx = from(client);
            let login = &login;
            async move {
                login
                    .login("kate@example.test", SecretValue::new(password), &ctx, false)
                    .await
            }
        };
        for n in 1..=9 {
            assert_eq!(
                attempt("203.0.113.9").await.map(|_| ()),
                Err(LoginError::IpNotAllowed),
                "refusal {n}"
            );
        }
        assert!(
            matches!(
                attempt("203.0.113.9").await,
                Err(LoginError::Throttled { .. })
            ),
            "refusals count as failures of the source"
        );
        assert!(matches!(
            attempt("198.51.100.4").await,
            Ok(LoginResult::Session(_))
        ));
        assert_eq!(
            attempt("::ffff:203.0.113.77").await.map(|_| ()),
            Err(LoginError::IpNotAllowed)
        );
        assert!(matches!(
            attempt("::ffff:198.51.100.5").await,
            Ok(LoginResult::Session(_))
        ));

        let (mut settings, version) = identity.get_auth_settings().await.unwrap();
        settings.ip_allowlist = Some(nets(&["192.0.2.0/24"]));
        identity
            .update_auth_settings(&audit(), version, &settings, false)
            .await
            .unwrap();
        directory.reload().await.unwrap();
        assert_eq!(
            attempt("198.51.100.4").await.map(|_| ()),
            Err(LoginError::IpNotAllowed),
            "the login allowlist alone is not enough while the platform allowlist excludes the address"
        );
        assert_eq!(
            attempt("192.0.2.5").await.map(|_| ()),
            Err(LoginError::IpNotAllowed),
            "the platform allowlist alone is not enough while the login allowlist excludes the address"
        );
        let (mut settings, version) = identity.get_auth_settings().await.unwrap();
        settings.login_ip_allowlist = None;
        identity
            .update_auth_settings(&audit(), version, &settings, false)
            .await
            .unwrap();
        directory.reload().await.unwrap();
        assert!(matches!(
            attempt("192.0.2.5").await,
            Ok(LoginResult::Session(_))
        ));
        assert_eq!(
            attempt("198.51.100.6").await.map(|_| ()),
            Err(LoginError::IpNotAllowed),
            "a platform-only allowlist refuses logins from outside it"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn restricted_keys_issue_only_keys_within_their_own_controls() {
    bounded(async {
        let rig = Rig::new("net_confinement").await;
        rig.grant(&LICENSED).await;
        let restricted = rig
            .create("restricted", Some(&["10.1.0.0/16"]), Some(&["/v1/chat/*"]))
            .await
            .unwrap();
        let open = rig.create("open", None, None).await.unwrap();
        let caller = Actor {
            subject: Subject {
                caller: Caller::Key {
                    key: restricted.key,
                    owner_user: None,
                    scopes: BTreeSet::from([KeyScope::AdminWrite]),
                },
                grants: rig.fx.admin.subject.grants.clone(),
            },
            audit_id: restricted.key.to_string(),
        };
        let issue = |name: &'static str, cidrs: Option<&[&str]>, routes: Option<&[&str]>| {
            let req = rig.key_request(&[KeyScope::Inference], cidrs, routes);
            let caller = &caller;
            let keys = &rig.keys;
            async move { keys.create(caller, req, name, &body(name)).await }
        };

        let inherited = issue("inherit", None, None).await.unwrap();
        assert_eq!(
            rig.stored(inherited.key).await,
            rig.stored(restricted.key).await,
            "omitted controls are inherited"
        );
        for (name, cidrs, routes) in [
            ("wide-cidr", Some(&["10.0.0.0/8"][..]), None),
            ("any-cidr", Some(&["0.0.0.0/0"][..]), None),
            ("other-cidr", Some(&["192.0.2.0/24"][..]), None),
            (
                "mixed-cidr",
                Some(&["10.1.2.0/24", "10.2.0.0/16"][..]),
                None,
            ),
            ("wide-route", None, Some(&["/v1/*"][..])),
            ("all-routes", None, Some(&["/*"][..])),
            ("other-route", None, Some(&["/v1/models"][..])),
            (
                "ok-cidr-bad-route",
                Some(&["10.1.2.0/24"][..]),
                Some(&["/v1/models"][..]),
            ),
        ] {
            assert!(
                matches!(
                    issue(name, cidrs, routes).await,
                    Err(KeyError::NetworkExceedsCaller)
                ),
                "{name}"
            );
        }
        let narrower = issue(
            "narrower",
            Some(&["10.1.2.0/24"]),
            Some(&["/v1/chat/completions", "/v1/chat/x/*"]),
        )
        .await
        .unwrap();
        assert_eq!(
            rig.stored(narrower.key).await,
            (
                Some(texts(&["10.1.2.0/24"])),
                Some(texts(&["/v1/chat/completions", "/v1/chat/x/*"]))
            )
        );

        let rotate = |key: ApiKeyId, name: &'static str| {
            let caller = &caller;
            let keys = &rig.keys;
            async move { keys.rotate(caller, key, name, &body(name)).await }
        };
        assert!(matches!(
            rotate(open.key, "rotate-open").await,
            Err(KeyError::NetworkExceedsCaller)
        ));
        let successor = rotate(narrower.key, "rotate-narrower").await.unwrap();
        assert_eq!(
            rig.stored(successor.key).await,
            rig.stored(narrower.key).await
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn empty_key_allowlist_denies_everything() {
    bounded(async {
        let rig = Rig::new("net_empty_key_list").await;
        rig.grant(&LICENSED).await;
        let key = rig.create("deny-all", Some(&[]), None).await.unwrap();
        for client in ["10.1.2.9", "192.0.2.1", "::ffff:10.1.2.9", "2001:db8::1"] {
            assert_eq!(
                rig.inference(&key, &from(client)).await,
                Err(AuthError::Forbidden),
                "{client}"
            );
        }
        let routes = rig.create("no-routes", None, Some(&[])).await.unwrap();
        assert_eq!(
            rig.inference(&routes, &from("10.1.2.9")).await,
            Err(AuthError::Forbidden)
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_harness_session_key_reaches_only_the_harness_inference_routes_on_every_entry() {
    bounded(async {
        let cfg = AuthConfig {
            fail_threshold: 1_000,
            ..AuthConfig::default()
        };
        let rig = Rig::with_config("net_harness_keys", cfg).await;
        let session = rig.create("session", None, None).await.unwrap();
        sqlx::query!(
            "UPDATE api_keys SET kind = 'sandbox_session' WHERE id = $1",
            to_uuid(session.key.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        let plain = rig.create("plain", None, None).await.unwrap();

        for path in HARNESS_INFERENCE_ROUTES {
            assert_eq!(
                rig.inference(&session, &route(path)).await,
                Ok(()),
                "{path}"
            );
            assert_eq!(
                rig.inference(&plain, &route(path)).await,
                Err(AuthError::Forbidden),
                "a standard key on {path}"
            );
        }
        for path in [
            "/v1/chat/completions",
            "/v1/models",
            "/v1/harness/sessions",
            "/v1/harness/sessions/{id}/turns",
            "/harness/v1/unknown",
            "/harness/v1",
            "/v1/search",
            "/a2a/{agent}",
        ] {
            assert_eq!(
                rig.inference(&session, &route(path)).await,
                Err(AuthError::Forbidden),
                "a session key on {path}"
            );
        }
        for path in ["/v1/chat/completions", "/v1/harness/sessions"] {
            assert_eq!(rig.inference(&plain, &route(path)).await, Ok(()), "{path}");
        }

        for path in [
            "/admin/v1/keys",
            "/admin/v1/sandbox-profiles",
            "/key/generate",
        ] {
            assert_eq!(
                rig.admin(&session, &route(path)).await,
                Err(AuthError::Forbidden),
                "a session key on {path}"
            );
            assert_eq!(rig.admin(&plain, &route(path)).await, Ok(()), "{path}");
        }
        rig.stop().await;
    })
    .await;
}
