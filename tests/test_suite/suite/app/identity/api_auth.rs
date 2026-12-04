//! The single API authentication entry (plan Tasks 9′ and 24, D3, R-7, R-8, design §8.21.8): the
//! virtual-key path counts the request context's client IP; the custom auth webhook and the
//! oauth2-proxy identity headers only ever select an existing entity, whose rows alone decide
//! what it may do. The webhook peer is a real local HTTP server speaking the signed protocol.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::join_all;
use jiff::{SignedDuration, Timestamp};
use litellm_api_http::auth::credentials_for;
use litellm_api_http::client_ip::{TrustedProxies, request_context};
use litellm_app::UlidGen;
use litellm_app::admin::keys::OwnerRef;
use litellm_app::auth::{
    ApiCredentials, AuthConfig, AuthError, CredentialMode, Credentials, Principal, RequestContext,
    Selected, Selection,
};
use litellm_app::identity::api_auth::{
    ApiAuthentication, ApiAuthenticator, BearerAuthentication, ExternalAuthentication, GrantedMcp,
    IdentityAuth, NoBearerAuth, NoExternalAuth,
};
use litellm_app::identity::bearer::TokenAuth;
use litellm_app::identity::directory::IdentityDirectory;
use litellm_app::identity::login::{LoginOrchestrator, NoSsoWebhook};
use litellm_app::identity::sessions::Sessions;
use litellm_app::license::{Gate, GateCounters, LicenseEvaluator, LicenseHandle, LicenseService};
use litellm_app::oauth::OAuthErrorKind;
use litellm_app::oauth::authorize::TeamChoice;
use litellm_app::oauth::exchange::{
    AssertionRefusal, AssertionVerifier, IdentityAssertions, PrincipalDirectory,
};
use litellm_domain::authz::{
    Action, AdminResource, AuthMethod, Caller, Decision, DenyReason, KeyScope, Role, RoleGrant,
    RoleScope, Target, authorize,
};
use litellm_domain::identity::AuthSettings;
use litellm_domain::identity::jwt::JwtRejection;
use litellm_domain::identity::login::JIT_PLACEHOLDER_DOMAIN;
use litellm_domain::identity::mapping::{MappingMatch, MappingTarget, RoleSync};
use litellm_domain::identity::provider::{JwtConfig, ProviderKind, ProviderScope, validate_config};
use litellm_domain::ids::{
    ApiKeyId, EventId, IdentityProviderId, JwtKeyMappingId, LicenseId, McpServerId, OAuthGrantId,
    OrgId, RoleMappingId, ServiceAccountId, TeamId, UserId,
};
use litellm_domain::license::feature::FeatureId;
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_identity::{
    HttpIntrospector, HttpWebhookClient, IntrospectionSettings, JwtSettings, JwtVerifier,
};
use litellm_infra_license::Ed25519Verifier;
use litellm_infra_postgres::identity::PgIdentityRepo;
use litellm_infra_postgres::ids::{to_uuid, ts_from_micros};
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::logins::PgLoginRepo;
use litellm_infra_redis::{KeySpace, RedisLimiter, RedisSessionStore};
use litellm_license_signer::sign_license;
use litellm_ports::clock::Clock;
use litellm_ports::identity::{
    DirectoryRows, IdentityRepo, IdpError, JwksSource, JwtKeyMappingRow, MappingRow, NewProvider,
    OidcCredentials, ProviderDraft, ProviderMode, ProviderRow, TokenIntrospector, UnverifiedJwt,
    VerifiedJwt,
};
use litellm_ports::tenancy::{Actor, AuditActorKind, AuditEntry, NewServiceAccount};
use litellm_test_suite::license_keys::TestKeys;
use litellm_test_suite::redis::TestRedis;
use litellm_test_suite::webhook_peer::{Reply, WebhookPeer};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use ulid::Ulid;
use url::Url;

use crate::app::auth::{CountingRepo, Running, random_key, start};
use crate::app::keys::{Fx, TestClock, body, fixture, request};
use crate::app::oauth::support::Teams;
use crate::infra_identity::webhook::{
    Redirected, SECRET, StaticSecrets, loopback_policy, provider_row,
};
use crate::infra_redis::limiter::connect;
use crate::support::bounded;
use crate::support::fake_idp::{FakeClient, FakeIdp, Fault, Mint};

const PROXY: [u8; 4] = [10, 0, 0, 2];
const WEBHOOK_URL: &str = "https://webhook.example.test/auth";

fn ctx(client: [u8; 4]) -> RequestContext {
    RequestContext {
        peer: IpAddr::from(PROXY),
        client_ip: IpAddr::from(client),
        method: "POST".to_owned(),
        route: "/v1/chat/completions".to_owned(),
        trusted_peer: true,
        identity_headers: BTreeMap::new(),
        webhook_headers: BTreeMap::new(),
    }
}

#[tokio::test]
async fn virtual_key_principal_reports_its_method() {
    bounded(async {
        let fx = fixture("api_auth_method").await;
        let issued = fx.issue("k-1").await;
        let run = start(&fx, "api_auth_method", AuthConfig::default()).await;
        let api = ApiAuthenticator::new(run.authenticator());
        let creds = Credentials::Bearer(issued.secret.clone());

        let p = api
            .authenticate_inference(Some(&creds), &ctx([203, 0, 113, 9]))
            .await
            .unwrap();
        assert_eq!(p.key, Some(issued.key));
        assert_eq!(p.via, AuthMethod::VirtualKey);
        assert!(
            matches!(p.subject.caller, Caller::Key { key, .. } if key == issued.key),
            "{:?}",
            p.subject.caller
        );
        assert!(p.facts.key.is_some());

        let actor = api
            .authenticate_admin(Some(&creds), &ctx([203, 0, 113, 9]))
            .await
            .unwrap();
        assert!(matches!(actor.subject.caller, Caller::Key { key, .. } if key == issued.key));
        run.stop().await;
    })
    .await;
}

#[tokio::test]
async fn client_ip_from_context_feeds_failure_throttle() {
    bounded(async {
        let fx = fixture("api_auth_client_ip").await;
        let issued = fx.issue("k-1").await;
        let run = start(&fx, "api_auth_client_ip", AuthConfig::default()).await;
        let api = ApiAuthenticator::new(run.authenticator());
        let attacker = ctx([203, 0, 113, 9]);
        for n in 1..=AuthConfig::default().fail_threshold {
            let guess = Credentials::Bearer(random_key());
            assert_eq!(
                api.authenticate_inference(Some(&guess), &attacker).await,
                Err(AuthError::Unauthenticated),
                "failure {n}"
            );
        }
        let valid = Credentials::Bearer(issued.secret.clone());
        let throttled = api.authenticate_inference(Some(&valid), &attacker).await;
        assert!(
            matches!(throttled, Err(AuthError::Throttled { .. })),
            "{throttled:?}"
        );
        assert!(matches!(
            api.authenticate_admin(Some(&valid), &attacker).await,
            Err(AuthError::Throttled { .. })
        ));
        // Same proxy, another client behind it: not throttled.
        let neighbour = api
            .authenticate_inference(Some(&valid), &ctx([203, 0, 113, 10]))
            .await
            .unwrap();
        assert_eq!(neighbour.key, Some(issued.key));
        run.stop().await;
    })
    .await;
}

#[tokio::test]
async fn no_credentials_is_unauthenticated() {
    bounded(async {
        let fx = fixture("api_auth_no_creds").await;
        let run = start(&fx, "api_auth_no_creds", AuthConfig::default()).await;
        let api = ApiAuthenticator::new(run.authenticator());
        let here = ctx([203, 0, 113, 9]);
        assert_eq!(
            api.authenticate_inference(None, &here).await,
            Err(AuthError::Unauthenticated)
        );
        assert_eq!(
            api.authenticate_admin(None, &here).await.map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        run.stop().await;
    })
    .await;
}

type Ext =
    IdentityAuth<PgIdentityRepo, Redirected<StaticSecrets>, PgIdentityRepo, TestClock, UlidGen>;
type Api = ApiAuthenticator<CountingRepo, RedisLimiter, TestClock, UlidGen, Ext>;

fn digest(token: &str) -> String {
    hex::encode(Sha256::digest(token.as_bytes()))
}

fn bearer(token: &str) -> Credentials {
    Credentials::Bearer(SecretValue::new(token))
}

fn allow_user(user: UserId, team: TeamId, ttl: u32) -> String {
    json!({"decision": "allow", "principal": {"user_id": user.to_string(), "team_id": team.to_string()}, "ttl_seconds": ttl})
        .to_string()
}

fn allow_key(key: ApiKeyId) -> String {
    json!({"decision": "allow", "principal": {"key_id": key.to_string()}, "ttl_seconds": 30})
        .to_string()
}

fn allow_service_account(sa: ServiceAccountId) -> String {
    json!({"decision": "allow", "principal": {"service_account_id": sa.to_string()}, "ttl_seconds": 30})
        .to_string()
}

fn deny() -> String {
    json!({"decision": "deny", "ttl_seconds": 30}).to_string()
}

fn webhook_config(extra: &Value) -> Value {
    let mut config = json!({"url": WEBHOOK_URL, "timeout_ms": 2000, "mode": "exclusive"});
    if let (Some(base), Some(more)) = (config.as_object_mut(), extra.as_object()) {
        base.extend(more.clone());
    }
    config
}

struct Rig {
    fx: Fx,
    run: Running,
    directory: IdentityDirectory<PgIdentityRepo>,
    webhook: IdentityProviderId,
    proxy: IdentityProviderId,
    peer: WebhookPeer,
    api: Api,
}

impl Rig {
    /// A webhook provider and an oauth2-proxy provider over `fx`, the peer answering each
    /// known credential with its scripted reply and every other credential with a denial.
    async fn new(fx: Fx, case: &str, config: Value, replies: Vec<(&str, Reply)>) -> Rig {
        let run = start(&fx, case, AuthConfig::default()).await;
        let script: BTreeMap<String, Reply> = replies
            .into_iter()
            .map(|(token, reply)| (digest(token), reply))
            .collect();
        let peer = WebhookPeer::start(SECRET, move |call| {
            let seen = call.json["credential_sha256"].as_str().unwrap_or_default();
            script
                .get(seen)
                .cloned()
                .unwrap_or_else(|| Reply::Signed(deny()))
        })
        .await
        .unwrap();
        let repo = PgIdentityRepo::new(&fx.h.pools);
        let directory = IdentityDirectory::load(repo.clone()).await.unwrap();
        let webhook = add_provider(
            &repo,
            ProviderKind::CustomAuthWebhook,
            webhook_config(&config),
        )
        .await;
        let proxy = add_provider(
            &repo,
            ProviderKind::Oauth2Proxy,
            json!({"user_id_header": "X-Forwarded-User", "email_header": "X-Forwarded-Email", "team_header": "X-Forwarded-Team"}),
        )
        .await;
        directory.reload().await.unwrap();
        let client = Redirected::new(
            HttpWebhookClient::with_policy(
                &HttpClients::new(HttpConfig::default()).unwrap(),
                loopback_policy(),
                StaticSecrets(SECRET),
            ),
            peer.url(),
        );
        let external =
            IdentityAuth::new(directory.clone(), client, repo, fx.clock.clone(), UlidGen);
        let api = ApiAuthenticator::with_external(run.authenticator(), external);
        Rig {
            fx,
            run,
            directory,
            webhook,
            proxy,
            peer,
            api,
        }
    }

    async fn inference(&self, token: &str) -> Result<Arc<Principal>, AuthError> {
        self.inference_in(token, &ctx([203, 0, 113, 9])).await
    }

    async fn inference_in(
        &self,
        token: &str,
        context: &RequestContext,
    ) -> Result<Arc<Principal>, AuthError> {
        self.api
            .authenticate_inference(Some(&bearer(token)), context)
            .await
    }

    async fn admin(&self, token: &str) -> Result<Actor, AuthError> {
        self.api
            .authenticate_admin(Some(&bearer(token)), &ctx([203, 0, 113, 9]))
            .await
    }

    fn peer_calls(&self) -> usize {
        self.peer.calls().len()
    }

    fn advance(&self, seconds: i64) {
        self.fx.clock.advance(SignedDuration::from_secs(seconds));
    }

    async fn set_webhook_config(&self, config: Value) {
        sqlx::query!(
            "UPDATE identity_providers SET config = $2 WHERE id = $1",
            to_uuid(self.webhook.ulid()),
            config
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
        self.directory.reload().await.unwrap();
    }

    async fn set_mode(&self, provider: IdentityProviderId, mode: &str) {
        sqlx::query!(
            "UPDATE identity_providers SET mode = $2 WHERE id = $1",
            to_uuid(provider.ulid()),
            mode
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
        self.directory.reload().await.unwrap();
    }

    async fn circuit_alerts(&self) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "count!" FROM event_outbox
                WHERE kind = 'identity' AND metadata->>'alert_type' = 'auth_webhook_circuit_open'"#
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    async fn stop(self) {
        self.run.stop().await;
    }
}

async fn add_provider(
    repo: &PgIdentityRepo,
    kind: ProviderKind,
    config: Value,
) -> IdentityProviderId {
    let id = IdentityProviderId::new(Ulid::new());
    let new = NewProvider {
        id,
        draft: ProviderDraft {
            owner_org: None,
            name: format!("provider-{id}"),
            kind,
            enabled: true,
            mode: ProviderMode::Active,
            config,
            credential_id: None,
            aux_credential_id: None,
            max_role: Role::Member,
            role_sync: RoleSync::Sync,
            jit_enabled: false,
        },
        created_by_user: None,
        created_by_role: Some(Role::PlatformAdmin),
    };
    let audit = AuditEntry {
        id: EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::System,
        actor_id: "test".to_owned(),
    };
    repo.create_provider(&audit, &new, None).await.unwrap();
    id
}

fn member_grant(team: TeamId) -> Vec<RoleGrant> {
    vec![RoleGrant {
        role: Role::Member,
        scope: RoleScope::Team(team),
    }]
}

#[tokio::test]
async fn webhook_selects_existing_entities_only() {
    bounded(async {
        let fx = fixture("api_auth_wh_select").await;
        let issued = fx.issue("k-1").await;
        let sa =
            fx.h.tenancy
                .create_service_account(
                    &fx.admin,
                    NewServiceAccount {
                        team: fx.team,
                        name: "bot".to_owned(),
                        role: Role::Member,
                    },
                )
                .await
                .unwrap();
        let elsewhere = fx.h.team(fx.org, "elsewhere").await;
        let (owner, team) = (fx.owner, fx.team);
        let rig = Rig::new(
            fx,
            "api_auth_wh_select",
            json!({}),
            vec![
                (
                    "cred-ghost-user",
                    Reply::Signed(allow_user(UserId::new(Ulid::new()), team, 30)),
                ),
                (
                    "cred-ghost-key",
                    Reply::Signed(allow_key(ApiKeyId::new(Ulid::new()))),
                ),
                (
                    "cred-ghost-sa",
                    Reply::Signed(allow_service_account(ServiceAccountId::new(Ulid::new()))),
                ),
                (
                    "cred-no-membership",
                    Reply::Signed(allow_user(owner, elsewhere, 30)),
                ),
                ("cred-key", Reply::Signed(allow_key(issued.key))),
                ("cred-user", Reply::Signed(allow_user(owner, team, 30))),
                ("cred-sa", Reply::Signed(allow_service_account(sa))),
            ],
        )
        .await;

        for ghost in [
            "cred-ghost-user",
            "cred-ghost-key",
            "cred-ghost-sa",
            "cred-no-membership",
            "cred-unknown-to-the-peer",
        ] {
            assert_eq!(
                rig.inference(ghost).await.map(|_| ()),
                Err(AuthError::Unauthenticated),
                "{ghost}"
            );
        }

        let provider = rig.webhook;
        let by_key = rig.inference("cred-key").await.unwrap();
        assert_eq!(by_key.key, Some(issued.key));
        assert_eq!(by_key.via, AuthMethod::Webhook { provider });
        assert!(by_key.facts.key.is_some());
        assert!(matches!(by_key.subject.caller, Caller::Key { key, .. } if key == issued.key));

        let by_user = rig.inference("cred-user").await.unwrap();
        assert_eq!(by_user.key, None);
        assert_eq!(by_user.user, Some(owner));
        assert_eq!(by_user.team, team);
        assert_eq!(by_user.via, AuthMethod::Webhook { provider });
        assert_eq!(by_user.scopes, BTreeSet::from([KeyScope::Inference]));
        assert!(by_user.facts.key.is_none() && by_user.membership.is_some());
        assert!(matches!(
            &by_user.subject.caller,
            Caller::External { user: Some(u), method, .. }
                if *u == owner && *method == AuthMethod::Webhook { provider }
        ));

        let by_sa = rig.inference("cred-sa").await.unwrap();
        assert_eq!((by_sa.key, by_sa.user, by_sa.team), (None, None, team));
        assert_eq!(by_sa.subject.grants, member_grant(team));

        // Every request re-reads the entity: a cached allow never outlives its availability.
        sqlx::query!(
            "UPDATE users SET status = 'disabled' WHERE id = $1",
            to_uuid(owner.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE api_keys SET state = 'revoked' WHERE id = $1",
            to_uuid(issued.key.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE service_accounts SET status = 'disabled' WHERE id = $1",
            to_uuid(sa.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        for gone in ["cred-user", "cred-key", "cred-sa"] {
            assert_eq!(
                rig.inference(gone).await.map(|_| ()),
                Err(AuthError::Unauthenticated),
                "{gone}"
            );
        }
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn an_owner_seat_is_a_keyless_inference_principal_of_an_owner_who_can_still_act() {
    use litellm_app::auth::{OwnerSeats, SeatOwner};
    bounded(async {
        let fx = fixture("api_auth_owner_seat").await;
        let sa =
            fx.h.tenancy
                .create_service_account(
                    &fx.admin,
                    NewServiceAccount {
                        team: fx.team,
                        name: "bot".to_owned(),
                        role: Role::Member,
                    },
                )
                .await
                .unwrap();
        let elsewhere = fx.h.team(fx.org, "elsewhere").await;
        let (owner, team, org) = (fx.owner, fx.team, fx.org);
        let run = start(&fx, "api_auth_owner_seat", AuthConfig::default()).await;
        let auth = run.authenticator();

        let by_user = auth
            .owner_seat(SeatOwner::User { user: owner, team })
            .await
            .unwrap();
        assert_eq!(by_user.key, None);
        assert_eq!(by_user.user, Some(owner));
        assert_eq!((by_user.org, by_user.team), (org, team));
        assert_eq!(by_user.scopes, BTreeSet::from([KeyScope::Inference]));
        assert!(by_user.facts.key.is_none() && by_user.membership.is_some());

        let by_account = auth
            .owner_seat(SeatOwner::ServiceAccount(sa))
            .await
            .unwrap();
        assert_eq!(
            (by_account.key, by_account.user, by_account.team),
            (None, None, team)
        );
        assert_eq!(by_account.service_account, Some(sa));
        assert_eq!(by_account.scopes, BTreeSet::from([KeyScope::Inference]));

        for (who, seat) in [
            (
                "a user with no membership covering the team",
                SeatOwner::User {
                    user: owner,
                    team: elsewhere,
                },
            ),
            (
                "a user that does not exist",
                SeatOwner::User {
                    user: UserId::new(Ulid::new()),
                    team,
                },
            ),
            (
                "a service account that does not exist",
                SeatOwner::ServiceAccount(ServiceAccountId::new(Ulid::new())),
            ),
        ] {
            assert!(
                matches!(
                    auth.owner_seat(seat).await,
                    Err(AuthError::Unauthenticated | AuthError::Forbidden)
                ),
                "{who} has no seat"
            );
        }

        sqlx::query!(
            "UPDATE users SET status = 'disabled' WHERE id = $1",
            to_uuid(owner.ulid())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE service_accounts SET status = 'disabled' WHERE id = $1",
            to_uuid(sa.ulid())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        for (who, seat) in [
            ("a disabled user", SeatOwner::User { user: owner, team }),
            ("a disabled service account", SeatOwner::ServiceAccount(sa)),
        ] {
            assert!(
                matches!(
                    auth.owner_seat(seat).await,
                    Err(AuthError::Unauthenticated | AuthError::Forbidden)
                ),
                "{who} has no seat"
            );
        }
        run.stop().await;
    })
    .await;
}

#[tokio::test]
async fn webhook_cannot_escalate() {
    bounded(async {
        let fx = fixture("api_auth_wh_escalate").await;
        let padmin = fx
            .h
            .user("root2@example.test", Some(Role::PlatformAdmin))
            .await;
        fx.h.member(padmin, fx.org, Some(fx.team), Role::Member).await;
        let (owner, team) = (fx.owner, fx.team);
        let with_role: Value = json!({"decision": "allow", "ttl_seconds": 30, "role": "platform_admin",
            "principal": {"user_id": owner.to_string(), "team_id": team.to_string()}});
        let with_scopes: Value = json!({"decision": "allow", "ttl_seconds": 30,
            "principal": {"user_id": owner.to_string(), "team_id": team.to_string(), "scopes": ["admin:*"]}});
        let rig = Rig::new(
            fx,
            "api_auth_wh_escalate",
            json!({}),
            vec![
                ("cred-role", Reply::Signed(with_role.to_string())),
                ("cred-scopes", Reply::Signed(with_scopes.to_string())),
                ("cred-ok", Reply::Signed(allow_user(owner, team, 30))),
                ("cred-padmin", Reply::Signed(allow_user(padmin, team, 30))),
            ],
        )
        .await;

        for refused in ["cred-role", "cred-scopes"] {
            assert_eq!(
                rig.inference(refused).await.map(|_| ()),
                Err(AuthError::Unauthenticated),
                "{refused}"
            );
            assert_eq!(
                rig.admin(refused).await.map(|_| ()),
                Err(AuthError::Unauthenticated),
                "{refused}"
            );
        }

        let actor = rig.admin("cred-ok").await.unwrap();
        assert_eq!(actor.subject.grants, member_grant(team));
        assert!(matches!(
            &actor.subject.caller,
            Caller::External { scopes, .. } if scopes == &BTreeSet::from([KeyScope::Inference])
        ));
        let principal = rig.inference("cred-ok").await.unwrap();
        assert_eq!(principal.subject.grants, member_grant(team));

        // A platform admin selected this way holds its platform grants but only the inference
        // scope, so administrative actions stop at the key-scope gate.
        let root = rig.admin("cred-padmin").await.unwrap();
        assert!(root.subject.grants.iter().any(|g| g.scope == RoleScope::Platform));
        assert_eq!(
            authorize(&root.subject, &Action::Write(AdminResource::Organizations), &Target::default()),
            Decision::Deny(DenyReason::MissingKeyScope(KeyScope::AdminWrite))
        );
        assert_eq!(
            authorize(&root.subject, &Action::Read(AdminResource::Keys), &Target::default()),
            Decision::Deny(DenyReason::MissingKeyScope(KeyScope::AdminRead))
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn webhook_timeout_fails_closed() {
    bounded(async {
        let fx = fixture("api_auth_wh_timeout").await;
        let (owner, team) = (fx.owner, fx.team);
        let slow = || {
            Reply::After(
                Duration::from_secs(3),
                Box::new(Reply::Signed(allow_user(owner, team, 30))),
            )
        };
        let tokens = ["slow-1", "slow-2", "slow-3", "slow-4", "slow-5"];
        let mut replies: Vec<(&str, Reply)> = tokens.iter().map(|t| (*t, slow())).collect();
        replies.push(("fast", Reply::Signed(allow_user(owner, team, 30))));
        let rig = Rig::new(fx, "api_auth_wh_timeout", json!({}), replies).await;

        let started = Instant::now();
        let attempts = join_all(tokens.iter().map(|t| rig.inference(t))).await;
        for attempt in &attempts {
            assert_eq!(attempt.as_ref().map(|_| ()), Err(&AuthError::Unavailable));
        }
        assert!(
            started.elapsed() < Duration::from_millis(2900),
            "cut at the 2 s timeout"
        );
        assert_eq!(rig.peer_calls(), 5);
        assert_eq!(rig.circuit_alerts().await, 1);

        let open = Instant::now();
        assert_eq!(
            rig.inference("fast").await.map(|_| ()),
            Err(AuthError::Unavailable),
            "the open breaker refuses without calling the webhook"
        );
        assert!(open.elapsed() < Duration::from_millis(500));
        assert_eq!(rig.peer_calls(), 5);
        assert_eq!(rig.circuit_alerts().await, 1);

        rig.advance(31);
        assert!(
            rig.inference("fast").await.is_ok(),
            "the breaker closes after 30 s"
        );
        assert_eq!(rig.peer_calls(), 6);
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn webhook_does_not_receive_raw_credential_by_default() {
    bounded(async {
        let fx = fixture("api_auth_wh_raw").await;
        let issued = fx.issue("k-1").await;
        let rig = Rig::new(
            fx,
            "api_auth_wh_raw",
            json!({}),
            vec![
                ("customer-token-one", Reply::Signed(allow_key(issued.key))),
                ("customer-token-two", Reply::Signed(allow_key(issued.key))),
            ],
        )
        .await;

        rig.inference("customer-token-one").await.unwrap();
        rig.set_webhook_config(webhook_config(&json!({"forward_credential": true})))
            .await;
        rig.inference("customer-token-two").await.unwrap();

        let calls = rig.peer.calls();
        let (plain, forwarded) = (&calls[0], &calls[1]);
        assert_eq!(
            plain.json["credential_sha256"],
            digest("customer-token-one")
        );
        assert!(!String::from_utf8_lossy(&plain.body).contains("customer-token-one"));
        assert!(!plain.headers.contains_key("authorization"));
        assert!(!String::from_utf8_lossy(&forwarded.body).contains("customer-token-two"));
        assert_eq!(
            forwarded.headers.get("authorization").map(String::as_str),
            Some("Bearer customer-token-two")
        );
        let extra: Vec<&String> = forwarded
            .headers
            .keys()
            .filter(|name| !plain.headers.contains_key(*name))
            .collect();
        assert_eq!(
            extra,
            vec!["authorization"],
            "only the Authorization header is added"
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn webhook_receives_only_allowlisted_headers() {
    bounded(async {
        let fx = fixture("api_auth_wh_headers").await;
        let issued = fx.issue("k-1").await;
        let rig = Rig::new(
            fx,
            "api_auth_wh_headers",
            json!({"header_allowlist": ["X-Tenant"]}),
            vec![("cred-key", Reply::Signed(allow_key(issued.key)))],
        )
        .await;
        let mut context = ctx([203, 0, 113, 9]);
        context.webhook_headers = BTreeMap::from([
            ("x-tenant".to_owned(), "acme".to_owned()),
            ("x-internal-token".to_owned(), "do-not-send".to_owned()),
        ]);

        rig.inference_in("cred-key", &context).await.unwrap();

        let call = &rig.peer.calls()[0];
        assert_eq!(call.json["headers"], json!({"x-tenant": "acme"}));
        assert_eq!(call.json["method"], "POST");
        assert_eq!(call.json["path"], "/v1/chat/completions");
        assert_eq!(call.json["client_ip"], "203.0.113.9");
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn webhook_results_are_cached_by_credential_digest() {
    bounded(async {
        let fx = fixture("api_auth_wh_cache").await;
        let (owner, team) = (fx.owner, fx.team);
        let rig = Rig::new(
            fx,
            "api_auth_wh_cache",
            json!({}),
            vec![
                ("long", Reply::Signed(allow_user(owner, team, 300))),
                ("other", Reply::Signed(allow_user(owner, team, 300))),
                ("never", Reply::Signed(allow_user(owner, team, 0))),
                ("denied", Reply::Signed(deny())),
            ],
        )
        .await;

        rig.inference("long").await.unwrap();
        rig.inference("long").await.unwrap();
        assert_eq!(rig.peer_calls(), 1, "an allow is cached");
        rig.inference("other").await.unwrap();
        assert_eq!(rig.peer_calls(), 2, "another credential is another entry");
        rig.inference("never").await.unwrap();
        rig.inference("never").await.unwrap();
        assert_eq!(rig.peer_calls(), 4, "ttl_seconds = 0 is not cached");
        for _ in 0..2 {
            assert_eq!(
                rig.inference("denied").await.map(|_| ()),
                Err(AuthError::Unauthenticated)
            );
        }
        assert_eq!(rig.peer_calls(), 5, "a denial is cached");

        rig.advance(11);
        assert_eq!(
            rig.inference("denied").await.map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        assert_eq!(rig.peer_calls(), 6, "a denial is cached for 10 s");
        rig.inference("long").await.unwrap();
        assert_eq!(rig.peer_calls(), 6, "an allow outlives the denial window");

        rig.advance(50);
        rig.inference("long").await.unwrap();
        assert_eq!(rig.peer_calls(), 7, "an allow is cached for at most 60 s");
        rig.stop().await;
    })
    .await;
}

fn proxies() -> TrustedProxies {
    TrustedProxies {
        cidrs: vec!["10.0.0.0/8".parse().unwrap()],
        xff_hops: 1,
    }
}

fn http_context(peer: [u8; 4], headers: &[(&str, &str)], names: &[&str]) -> RequestContext {
    let mut builder = http::Request::builder().uri("/v1/chat/completions");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let parts = builder.body(()).unwrap().into_parts().0;
    let names: Vec<String> = names.iter().map(|n| (*n).to_owned()).collect();
    request_context(
        &parts,
        SocketAddr::from((peer, 51_000)),
        &proxies(),
        "/v1/chat/completions",
        &names,
        &[],
    )
}

#[tokio::test]
async fn trusted_headers_from_untrusted_peer_are_stripped() {
    bounded(async {
        let fx = fixture("api_auth_th_strip").await;
        let (owner, team) = (fx.owner, fx.team);
        let rig = Rig::new(fx, "api_auth_th_strip", json!({}), Vec::new()).await;
        let user = owner.to_string();
        let names = ["x-forwarded-user", "x-forwarded-email", "x-forwarded-team"];
        let headers = [
            ("x-forwarded-user", user.as_str()),
            ("x-forwarded-email", "dev@example.test"),
        ];

        let untrusted = http_context([198, 51, 100, 7], &headers, &names);
        assert!(untrusted.identity_headers.is_empty());
        assert_eq!(
            rig.api
                .authenticate_inference(None, &untrusted)
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated)
        );

        let mut forged = untrusted.clone();
        forged
            .identity_headers
            .insert("x-forwarded-user".to_owned(), user.clone());
        assert_eq!(
            rig.api
                .authenticate_inference(None, &forged)
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated),
            "the authentication layer reads identity headers from trusted peers only"
        );
        assert_eq!(
            rig.api.authenticate_admin(None, &forged).await.map(|_| ()),
            Err(AuthError::Unauthenticated)
        );

        let trusted = http_context(PROXY, &headers, &names);
        let principal = rig
            .api
            .authenticate_inference(None, &trusted)
            .await
            .unwrap();
        let provider = rig.directory.trusted_header().unwrap().row.id;
        assert_eq!(principal.via, AuthMethod::TrustedHeader { provider });
        assert_eq!(
            (principal.key, principal.user, principal.team),
            (None, Some(owner), team)
        );
        let actor = rig.api.authenticate_admin(None, &trusted).await.unwrap();
        assert_eq!(actor.subject.grants, member_grant(team));

        let with_email = |email: &str| {
            http_context(
                PROXY,
                &[
                    ("x-forwarded-user", user.as_str()),
                    ("x-forwarded-email", email),
                ],
                &names,
            )
        };
        assert!(
            rig.api
                .authenticate_inference(None, &with_email("DEV@example.test"))
                .await
                .is_ok()
        );
        for refused in [
            with_email("someone-else@example.test"),
            http_context(PROXY, &[("x-forwarded-user", "not-an-id")], &names),
            http_context(PROXY, &[("x-forwarded-user", user.as_str())], &names),
        ] {
            assert_eq!(
                rig.api
                    .authenticate_inference(None, &refused)
                    .await
                    .map(|_| ()),
                Err(AuthError::Unauthenticated)
            );
        }
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn trusted_header_role_is_never_read() {
    bounded(async {
        let fx = fixture("api_auth_th_role").await;
        let (owner, team) = (fx.owner, fx.team);
        let rig = Rig::new(fx, "api_auth_th_role", json!({}), Vec::new()).await;
        let user = owner.to_string();
        let context = http_context(
            PROXY,
            &[
                ("x-forwarded-user", user.as_str()),
                ("x-forwarded-email", "dev@example.test"),
                ("x-forwarded-groups", "platform_admin"),
                ("x-forwarded-role", "platform_admin"),
                ("x-forwarded-scopes", "admin:*"),
            ],
            &[
                "x-forwarded-user",
                "x-forwarded-email",
                "x-forwarded-groups",
                "x-forwarded-role",
                "x-forwarded-scopes",
            ],
        );
        assert_eq!(context.identity_headers.len(), 5);

        let principal = rig
            .api
            .authenticate_inference(None, &context)
            .await
            .unwrap();
        assert_eq!(principal.subject.grants, member_grant(team));
        assert_eq!(principal.scopes, BTreeSet::from([KeyScope::Inference]));
        let actor = rig.api.authenticate_admin(None, &context).await.unwrap();
        assert_eq!(actor.subject.grants, member_grant(team));
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn shadow_providers_never_authenticate() {
    bounded(async {
        let fx = fixture("api_auth_shadow").await;
        let (owner, team) = (fx.owner, fx.team);
        let rig = Rig::new(
            fx,
            "api_auth_shadow",
            json!({}),
            vec![("cred-user", Reply::Signed(allow_user(owner, team, 30)))],
        )
        .await;
        let user = owner.to_string();
        let trusted = http_context(
            PROXY,
            &[
                ("x-forwarded-user", user.as_str()),
                ("x-forwarded-email", "dev@example.test"),
            ],
            &["x-forwarded-user", "x-forwarded-email"],
        );

        rig.set_mode(rig.proxy, "shadow").await;
        assert_eq!(
            rig.api
                .authenticate_inference(None, &trusted)
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated),
            "a shadow oauth2-proxy provider admits nobody"
        );
        rig.set_mode(rig.proxy, "active").await;
        assert!(rig.api.authenticate_inference(None, &trusted).await.is_ok());

        rig.set_mode(rig.webhook, "shadow").await;
        assert_eq!(
            rig.inference("cred-user").await.map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        assert_eq!(rig.peer_calls(), 0, "a shadow auth webhook is not called");
        rig.set_mode(rig.webhook, "active").await;
        assert!(rig.inference("cred-user").await.is_ok());
        assert_eq!(rig.peer_calls(), 1);
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn directory_serves_only_active_providers_by_kind() {
    bounded(async {
        let fx = fixture("api_auth_dir_shadow").await;
        let repo = PgIdentityRepo::new(&fx.h.pools);
        let jwt = json!({"issuer": "https://jwt.example.test", "audience": "gateway", "jwks_uri": "https://jwt.example.test/jwks"});
        let introspection = json!({"endpoint": "https://idp.example.test/introspect", "client_id": "gateway", "user_field": "sub", "team_field": "team"});
        let jwt_id = add_provider(&repo, ProviderKind::Jwt, jwt).await;
        let intro_id =
            add_provider(&repo, ProviderKind::Oauth2Introspection, introspection).await;
        let sso_id = add_provider(
            &repo,
            ProviderKind::CustomSsoWebhook,
            json!({"url": "https://hook.example.test/sso"}),
        )
        .await;
        for id in [jwt_id, intro_id, sso_id] {
            sqlx::query!(
                "UPDATE identity_providers SET mode = 'shadow' WHERE id = $1",
                to_uuid(id.ulid())
            )
            .execute(&fx.h.pool)
            .await
            .unwrap();
        }
        let directory = IdentityDirectory::load(repo).await.unwrap();

        assert!(directory.jwt_provider_for("https://jwt.example.test", "gateway").is_none());
        assert!(directory.introspection().is_none());
        assert!(directory.sso_webhook().is_none());
        for id in [jwt_id, intro_id, sso_id] {
            assert!(directory.provider(id).is_some(), "lookup by id still sees the row");
        }

        for id in [jwt_id, intro_id, sso_id] {
            sqlx::query!(
                "UPDATE identity_providers SET mode = 'active' WHERE id = $1",
                to_uuid(id.ulid())
            )
            .execute(&fx.h.pool)
            .await
            .unwrap();
        }
        directory.reload().await.unwrap();
        assert!(directory.jwt_provider_for("https://jwt.example.test", "gateway").is_some());
        assert!(directory.introspection().is_some());
        assert!(directory.sso_webhook().is_some());
    })
    .await;
}

#[tokio::test]
async fn webhook_denials_count_against_the_source_ip() {
    bounded(async {
        let fx = fixture("api_auth_wh_throttle").await;
        let rig = Rig::new(fx, "api_auth_wh_throttle", json!({}), Vec::new()).await;
        let threshold = AuthConfig::default().fail_threshold;
        for n in 1..=threshold {
            assert_eq!(
                rig.inference(&format!("guess-{n}")).await.map(|_| ()),
                Err(AuthError::Unauthenticated),
                "denial {n}"
            );
        }
        let calls = rig.peer_calls();
        assert_eq!(calls, usize::try_from(threshold).unwrap());
        let banned = rig.inference("one-more-guess").await;
        assert!(
            matches!(banned, Err(AuthError::Throttled { .. })),
            "{banned:?}"
        );
        assert_eq!(
            rig.peer_calls(),
            calls,
            "a banned IP costs no outbound call"
        );
        let neighbour = rig
            .api
            .authenticate_inference(Some(&bearer("guess-elsewhere")), &ctx([203, 0, 113, 77]))
            .await;
        assert_eq!(neighbour.map(|_| ()), Err(AuthError::Unauthenticated));
        assert_eq!(rig.peer_calls(), calls + 1, "another IP is still served");
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn unavailable_entities_are_refused_on_both_paths() {
    bounded(async {
        let fx = fixture("api_auth_unavailable").await;
        let root = fx.h.root.clone();
        let other_org = fx.h.org("other-org").await;
        let foreign_team = fx.h.team(other_org, "foreign").await;
        let blocked_team = fx.h.team(fx.org, "blocked").await;
        let deleted_user = fx.h.user("deleted@example.test", None).await;
        fx.h.member(deleted_user, fx.org, Some(fx.team), Role::Member)
            .await;
        let blocked_user = fx.h.user("blocked@example.test", None).await;
        fx.h.member(blocked_user, fx.org, Some(blocked_team), Role::Member)
            .await;
        let deleted_key = fx.issue("k-deleted").await;
        let blocked_key = fx
            .keys
            .create(
                &root,
                request(blocked_team, OwnerRef::User(blocked_user)),
                "k-blocked",
                &body("blocked"),
            )
            .await
            .unwrap();
        sqlx::query!(
            "UPDATE users SET deleted_at = now() WHERE id = $1",
            to_uuid(deleted_user.ulid())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE api_keys SET deleted_at = now() WHERE id = $1",
            to_uuid(deleted_key.key.ulid())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE teams SET blocked = true WHERE id = $1",
            to_uuid(blocked_team.ulid())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        let (owner, team) = (fx.owner, fx.team);
        let rig = Rig::new(
            fx,
            "api_auth_unavailable",
            json!({}),
            vec![
                ("cred-ok", Reply::Signed(allow_user(owner, team, 30))),
                (
                    "cred-foreign-team",
                    Reply::Signed(allow_user(owner, foreign_team, 30)),
                ),
                (
                    "cred-deleted-user",
                    Reply::Signed(allow_user(deleted_user, team, 30)),
                ),
                (
                    "cred-deleted-key",
                    Reply::Signed(allow_key(deleted_key.key)),
                ),
                (
                    "cred-blocked-team",
                    Reply::Signed(allow_user(blocked_user, blocked_team, 30)),
                ),
                (
                    "cred-blocked-key",
                    Reply::Signed(allow_key(blocked_key.key)),
                ),
            ],
        )
        .await;

        assert!(rig.inference("cred-ok").await.is_ok());
        for refused in [
            "cred-foreign-team",
            "cred-deleted-user",
            "cred-deleted-key",
            "cred-blocked-team",
            "cred-blocked-key",
        ] {
            assert_eq!(
                rig.inference(refused).await.map(|_| ()),
                Err(AuthError::Unauthenticated),
                "{refused}"
            );
            assert_eq!(
                rig.admin(refused).await.map(|_| ()),
                Err(AuthError::Unauthenticated),
                "{refused}"
            );
        }

        let names = ["x-forwarded-user", "x-forwarded-email", "x-forwarded-team"];
        let via_header = |user: UserId, email: &str, team: TeamId| {
            let (user, team) = (user.to_string(), team.to_string());
            http_context(
                PROXY,
                &[
                    ("x-forwarded-user", user.as_str()),
                    ("x-forwarded-email", email),
                    ("x-forwarded-team", team.as_str()),
                ],
                &names,
            )
        };
        let allowed = via_header(owner, "dev@example.test", team);
        assert!(rig.api.authenticate_inference(None, &allowed).await.is_ok());
        for refused in [
            via_header(owner, "dev@example.test", foreign_team),
            via_header(deleted_user, "deleted@example.test", team),
            via_header(blocked_user, "blocked@example.test", blocked_team),
        ] {
            assert_eq!(
                rig.api
                    .authenticate_inference(None, &refused)
                    .await
                    .map(|_| ()),
                Err(AuthError::Unauthenticated)
            );
        }
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn directory_serves_no_disabled_provider() {
    bounded(async {
        let fx = fixture("api_auth_dir_disabled").await;
        let repo = PgIdentityRepo::new(&fx.h.pools);
        let rows = |enabled: bool| {
            let provider = |kind: ProviderKind, config: Value| {
                let mut row = provider_row(kind);
                row.enabled = enabled;
                row.config = config;
                row
            };
            DirectoryRows {
                providers: vec![
                    provider(ProviderKind::Oauth2Proxy, json!({"user_id_header": "X-Forwarded-User"})),
                    provider(ProviderKind::CustomSsoWebhook, json!({"url": "https://hook.example.test/sso"})),
                    provider(ProviderKind::CustomAuthWebhook, webhook_config(&json!({}))),
                    provider(
                        ProviderKind::Oauth2Introspection,
                        json!({"endpoint": "https://idp.example.test/introspect", "client_id": "gateway", "user_field": "sub", "team_field": "team"}),
                    ),
                    provider(
                        ProviderKind::Jwt,
                        json!({"issuer": "https://jwt.example.test", "audience": "gateway", "jwks_uri": "https://jwt.example.test/jwks"}),
                    ),
                ],
                mappings: Vec::new(),
                settings: AuthSettings::default(),
                orgs: Vec::new(),
            }
        };
        let jwt_of = |d: &IdentityDirectory<PgIdentityRepo>| {
            d.jwt_provider_for("https://jwt.example.test", "gateway")
        };

        let disabled_rows = rows(false);
        let ids: Vec<IdentityProviderId> = disabled_rows.providers.iter().map(|p| p.id).collect();
        let disabled = IdentityDirectory::from_rows(repo.clone(), disabled_rows);
        assert!(disabled.trusted_header().is_none());
        assert!(disabled.sso_webhook().is_none());
        assert!(disabled.webhook().is_none());
        assert!(disabled.introspection().is_none());
        assert!(jwt_of(&disabled).is_none());
        for id in &ids {
            assert!(disabled.provider(*id).is_some(), "the full table keeps the row");
            assert!(disabled.active_provider(*id).is_none());
        }

        let enabled_rows = rows(true);
        let ids: Vec<IdentityProviderId> = enabled_rows.providers.iter().map(|p| p.id).collect();
        let enabled = IdentityDirectory::from_rows(repo, enabled_rows);
        assert!(enabled.trusted_header().is_some());
        assert!(enabled.sso_webhook().is_some());
        assert!(enabled.webhook().is_some());
        assert!(enabled.introspection().is_some());
        assert!(jwt_of(&enabled).is_some());
        for id in ids {
            assert!(enabled.active_provider(id).is_some());
        }
    })
    .await;
}

// ---------------------------------------------------------------------------------------------
// JWT, JWT -> key mapping and OAuth2 introspection (plan Task 23, design §8.21.8). The provider is
// the scripted local one of `support::fake_idp`; its keys, JWK Set and introspection endpoint are
// real HTTP served on loopback, and the entities are real rows.

const AUD: &str = "gateway-api";
const INTRO_CLIENT: &str = "gw-introspect";
const INTRO_SECRET: &str = "introspect-secret-for-tests";
const DAY: SignedDuration = SignedDuration::from_hours(24);

#[derive(Clone)]
struct StaticClientSecret;

impl OidcCredentials for StaticClientSecret {
    async fn client_secret(&self, _p: &ProviderRow) -> Result<Option<SecretValue>, IdpError> {
        Ok(Some(SecretValue::new(INTRO_SECRET)))
    }
}

/// The real verifier with the JWK Set address pinned to the local provider: an organization's
/// provider must name an https address, which no local peer can serve, so the fetch is redirected
/// and held to the platform's loopback policy. Everything else is the real verification.
#[derive(Clone)]
struct RedirectedJwks {
    inner: JwtVerifier,
    jwks_uri: Url,
}

impl JwksSource for RedirectedJwks {
    fn peek(&self, token: &SecretValue) -> Option<UnverifiedJwt> {
        self.inner.peek(token)
    }

    async fn verify_jwt(
        &self,
        p: &ProviderRow,
        cfg: &JwtConfig,
        token: &SecretValue,
        now: Timestamp,
    ) -> Result<VerifiedJwt, JwtRejection> {
        let cfg = JwtConfig {
            jwks_uri: self.jwks_uri.clone(),
            ..cfg.clone()
        };
        let p = ProviderRow {
            owner_org: None,
            ..p.clone()
        };
        self.inner.verify_jwt(&p, &cfg, token, now).await
    }
}

type Orch = LoginOrchestrator<
    PgLoginRepo,
    RedisSessionStore,
    TestClock,
    PgIdentityRepo,
    UlidGen,
    NoSsoWebhook,
>;
type Tokens = TokenAuth<
    PgIdentityRepo,
    RedirectedJwks,
    HttpIntrospector,
    Orch,
    StaticClientSecret,
    Gate<PgLicenseRepo, UlidGen>,
    TestClock,
>;
type Assertions = IdentityAssertions<PgIdentityRepo, RedirectedJwks, Orch, Teams>;
type TokenApi =
    ApiAuthenticator<CountingRepo, RedisLimiter, TestClock, UlidGen, NoExternalAuth, Tokens>;

struct JwtRig {
    fx: Fx,
    run: Running,
    idp: FakeIdp,
    repo: PgIdentityRepo,
    directory: IdentityDirectory<PgIdentityRepo>,
    api: TokenApi,
    keys: TestKeys,
    service: LicenseService<PgLicenseRepo, Ed25519Verifier, UlidGen>,
    evaluator: LicenseEvaluator<PgLicenseRepo, Ed25519Verifier>,
    assertions: Assertions,
    _redis: TestRedis,
}

fn mapping_audit() -> AuditEntry {
    AuditEntry {
        id: EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::System,
        actor_id: "test".to_owned(),
    }
}

impl JwtRig {
    /// No license is installed: every gated method is refused until `grant` runs.
    async fn new(case: &str) -> JwtRig {
        let fx = fixture(case).await;
        let run = start(&fx, case, AuthConfig::default()).await;
        let idp = FakeIdp::start(FakeClient {
            client_id: INTRO_CLIENT.to_owned(),
            secret: Some(INTRO_SECRET.to_owned()),
            redirect_uri: Url::parse("https://gw.example.test/cb").unwrap(),
            require_pkce: false,
        })
        .await
        .unwrap();
        let repo = PgIdentityRepo::new(&fx.h.pools);
        let directory = IdentityDirectory::load(repo.clone()).await.unwrap();
        let keys = TestKeys::load().unwrap();
        let license_repo = PgLicenseRepo::new(&fx.h.pools, Arc::new(UlidGen));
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
        let session_redis = TestRedis::new(&format!("{case}_sessions")).unwrap();
        let sessions = Sessions::new(
            Arc::new(PgLoginRepo::new(&fx.h.pools)),
            RedisSessionStore::new(
                connect(&session_redis).await,
                KeySpace::new(session_redis.prefix()),
            ),
            directory.clone(),
            fx.clock.clone(),
            Arc::new(litellm_infra_postgres::audit::PgAuditSink::new(&fx.h.pools)),
        );
        let sessions = Arc::new(sessions);
        let orchestrator =
            LoginOrchestrator::new(Arc::clone(&sessions), handle.clone(), UlidGen, NoSsoWebhook);
        let exchange_users = Arc::new(LoginOrchestrator::new(
            sessions,
            handle,
            UlidGen,
            NoSsoWebhook,
        ));
        let http = HttpClients::new(HttpConfig::default()).unwrap();
        let jwks = RedirectedJwks {
            inner: JwtVerifier::with_settings(
                http.clone(),
                JwtSettings {
                    platform_policy: loopback_policy(),
                    request_timeout: Duration::from_secs(5),
                    ..JwtSettings::default()
                },
            ),
            jwks_uri: Url::parse(&format!("{}/jwks", idp.issuer())).unwrap(),
        };
        let introspector = HttpIntrospector::with_settings(
            http,
            IntrospectionSettings {
                platform_policy: loopback_policy(),
                request_timeout: Duration::from_secs(5),
                ..IntrospectionSettings::default()
            },
        );
        let assertions = IdentityAssertions::new(
            directory.clone(),
            jwks.clone(),
            exchange_users,
            Teams(vec![TeamChoice {
                id: fx.team,
                name: "core".to_owned(),
            }]),
            Arc::new(gate.clone()),
        );
        let tokens = TokenAuth::new(
            directory.clone(),
            jwks,
            introspector,
            orchestrator,
            StaticClientSecret,
            gate,
            fx.clock.clone(),
        );
        let api = ApiAuthenticator::new(run.authenticator()).with_bearer(tokens);
        JwtRig {
            fx,
            run,
            idp,
            repo,
            directory,
            api,
            keys,
            service,
            evaluator,
            assertions,
            _redis: session_redis,
        }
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

    async fn grant(&self, features: &[&str], limits: Value) {
        let now = self.pg_now().await;
        let key = self.keys.key("lic-test-a").unwrap();
        let payload = serde_json::to_vec(&json!({
            "license_id": LicenseId::new(Ulid::new()).to_string(),
            "licensee": {"name": "Example Licensee", "contact": "ops@example.invalid"},
            "issued_at": (now - DAY).to_string(),
            "not_before": (now - DAY * 200).to_string(),
            "expires_at": (now + DAY * 100).to_string(),
            "grace_days": 14,
            "features": features,
            "limits": limits,
        }))
        .unwrap();
        let envelope = sign_license(&payload, &key.signer(), &key.trusted_key()).unwrap();
        self.service
            .import(&self.fx.h.root, &[envelope], &Ulid::new().to_string())
            .await
            .unwrap();
        self.evaluator.evaluate_once().await.unwrap();
    }

    fn now_s(&self) -> i64 {
        self.fx.clock.now().as_second()
    }

    fn advance(&self, seconds: i64) {
        self.fx.clock.advance(SignedDuration::from_secs(seconds));
    }

    fn issuer(&self) -> String {
        self.idp.issuer().to_string()
    }

    async fn provider_of(
        &self,
        owner: Option<OrgId>,
        kind: ProviderKind,
        config: Value,
        max_role: Role,
    ) -> IdentityProviderId {
        let id = IdentityProviderId::new(Ulid::new());
        let new = NewProvider {
            id,
            draft: ProviderDraft {
                owner_org: owner,
                name: format!("provider-{id}"),
                kind,
                enabled: true,
                mode: ProviderMode::Active,
                config,
                credential_id: None,
                aux_credential_id: None,
                max_role,
                role_sync: RoleSync::Sync,
                jit_enabled: false,
            },
            created_by_user: None,
            created_by_role: Some(Role::PlatformAdmin),
        };
        self.repo
            .create_provider(&mapping_audit(), &new, None)
            .await
            .unwrap();
        self.directory.reload().await.unwrap();
        id
    }

    /// A JWT provider of the local issuer; `extra` overrides or adds config keys.
    async fn jwt_provider(
        &self,
        owner: Option<OrgId>,
        claim_map: Value,
        extra: Value,
        max_role: Role,
    ) -> IdentityProviderId {
        let jwks = match owner {
            None => format!("{}/jwks", self.issuer()),
            Some(_) => "https://jwks.example.test/keys".to_owned(),
        };
        let mut config = json!({
            "issuer": self.issuer(), "audience": AUD, "jwks_uri": jwks, "claim_map": claim_map,
        });
        if let (Some(base), Some(more)) = (config.as_object_mut(), extra.as_object()) {
            base.extend(more.clone());
        }
        self.provider_of(owner, ProviderKind::Jwt, config, max_role)
            .await
    }

    fn introspection_config(&self, extra: &Value) -> Value {
        let mut config = json!({
            "endpoint": self.idp.introspection_url().to_string(), "client_id": INTRO_CLIENT,
            "user_field": "uid", "team_field": "tid",
        });
        if let (Some(base), Some(more)) = (config.as_object_mut(), extra.as_object()) {
            base.extend(more.clone());
        }
        config
    }

    async fn introspection_provider(&self) -> IdentityProviderId {
        self.provider_of(
            None,
            ProviderKind::Oauth2Introspection,
            self.introspection_config(&json!({})),
            Role::Member,
        )
        .await
    }

    async fn set_config(&self, provider: IdentityProviderId, config: Value) {
        sqlx::query!(
            "UPDATE identity_providers SET config = $2 WHERE id = $1",
            to_uuid(provider.ulid()),
            config
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
        self.directory.reload().await.unwrap();
    }

    async fn set_mode(&self, provider: IdentityProviderId, mode: &str) {
        sqlx::query!(
            "UPDATE identity_providers SET mode = $2 WHERE id = $1",
            to_uuid(provider.ulid()),
            mode
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
        self.directory.reload().await.unwrap();
    }

    /// Links `user` to the provider's `subject`, the state an earlier login leaves behind.
    async fn link(&self, provider: IdentityProviderId, user: UserId, subject: &str) {
        sqlx::query!(
            "INSERT INTO user_identities (id, user_id, provider_id, subject, channel, linked_by, last_login_at)
             VALUES ($1, $2, $3, $4, 'jwt', 'test', now())",
            to_uuid(Ulid::new()),
            to_uuid(user.ulid()),
            to_uuid(provider.ulid()),
            subject
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
    }

    /// A token of the local issuer as of the rig's clock; `extra` overrides or adds claims.
    fn claims(&self, extra: Value) -> Value {
        let now = self.now_s();
        let mut claims = json!({
            "iss": self.issuer(), "aud": AUD, "sub": "alice", "iat": now - 10, "exp": now + 3600,
        });
        if let (Some(base), Some(more)) = (claims.as_object_mut(), extra.as_object()) {
            base.extend(more.clone());
        }
        claims
    }

    fn jwt(&self, extra: Value) -> String {
        self.idp.mint_jwt(self.claims(extra), &Mint::default())
    }

    fn tampered(&self, extra: Value) -> String {
        let mint = Mint {
            tamper_signature: true,
            ..Mint::default()
        };
        self.idp.mint_jwt(self.claims(extra), &mint)
    }

    async fn inference(&self, token: &str) -> Result<Arc<Principal>, AuthError> {
        self.api
            .authenticate_inference(Some(&bearer(token)), &ctx([203, 0, 113, 9]))
            .await
    }

    async fn admin(&self, token: &str) -> Result<Actor, AuthError> {
        self.api
            .authenticate_admin(Some(&bearer(token)), &ctx([203, 0, 113, 9]))
            .await
    }

    fn introspect_active(&self, token: &str, extra: Value) {
        let mut body = json!({
            "active": true, "exp": self.now_s() + 3600, "uid": self.fx.owner.to_string(),
            "tid": self.fx.team.to_string(), "client_id": "svc-a",
        });
        if let (Some(base), Some(more)) = (body.as_object_mut(), extra.as_object()) {
            base.extend(more.clone());
        }
        self.idp.set_introspection(token, body);
    }

    async fn jwt_identities(&self) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "count!" FROM user_identities WHERE channel = 'jwt'"#
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    async fn stop(self) {
        self.run.stop().await;
    }
}

fn jwt_method(provider: IdentityProviderId) -> AuthMethod {
    AuthMethod::Jwt { provider }
}

#[tokio::test]
async fn jwt_principal_is_keyless_with_team_limits() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_keyless").await;
        rig.grant(&["jwt_auth"], json!({})).await;
        let provider = rig
            .jwt_provider(None, json!({"team_id": "team"}), json!({}), Role::Member)
            .await;
        rig.link(provider, rig.fx.owner, "alice").await;
        let (owner, team, org) = (rig.fx.owner, rig.fx.team, rig.fx.org);

        let token = rig.jwt(json!({"team": team.to_string()}));
        let p = rig.inference(&token).await.unwrap();

        assert_eq!(p.key, None);
        assert_eq!(p.via, jwt_method(provider));
        assert_eq!((p.user, p.team, p.org), (Some(owner), team, org));
        assert_eq!(p.scopes, BTreeSet::from([KeyScope::Inference]));
        assert!(p.facts.key.is_none(), "no key-level limits for a caller without a key");
        assert!(p.membership.is_some(), "the member's own limits apply");
        assert!(matches!(
            &p.subject.caller,
            Caller::External { user: Some(u), method, .. } if *u == owner && *method == jwt_method(provider)
        ));
        assert_eq!(p.subject.grants, member_grant(team));

        // The verdict is cached, but the entity is read again every time.
        assert!(rig.inference(&token).await.is_ok());
        sqlx::query!(
            "UPDATE users SET status = 'disabled' WHERE id = $1",
            to_uuid(owner.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            rig.inference(&token).await.map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn unregistered_user_and_team_follow_the_provider() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_unregistered").await;
        rig.grant(&["jwt_auth"], json!({})).await;
        let provider = rig
            .jwt_provider(None, json!({"team_id": "team"}), json!({}), Role::Member)
            .await;
        let team = rig.fx.team;

        assert_eq!(
            rig.inference(&rig.jwt(json!({"team": team.to_string()})))
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated),
            "a subject no identity row links is refused when the provider does not upsert"
        );

        rig.link(provider, rig.fx.owner, "alice").await;
        let ghost_team = TeamId::new(Ulid::new());
        assert_eq!(
            rig.inference(&rig.jwt(json!({"team": ghost_team.to_string()})))
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated),
            "a team that does not exist"
        );
        assert_eq!(
            rig.inference(&rig.jwt(json!({"team": "not-an-id"})))
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        let sole = rig.inference(&rig.jwt(json!({}))).await.unwrap();
        assert_eq!(
            sole.team, team,
            "without a team claim the user's only team applies"
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn org_provider_cannot_map_other_org_team_or_key() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_org_scope").await;
        rig.grant(&["jwt_auth", "jwt_key_mapping"], json!({})).await;
        let (org, team, owner) = (rig.fx.org, rig.fx.team, rig.fx.owner);

        let other_org = rig.fx.h.org("other").await;
        let other_team = rig.fx.h.team(other_org, "elsewhere").await;
        let other_user = rig.fx.h.user("other@example.test", None).await;
        let other_actor = rig
            .fx
            .h
            .member(other_user, other_org, Some(other_team), Role::Member)
            .await;
        let other_key = rig
            .fx
            .keys
            .create(
                &other_actor,
                request(other_team, OwnerRef::User(other_user)),
                "other-key",
                &body("other-key"),
            )
            .await
            .unwrap();
        let own_key = rig.fx.issue("own-key").await;

        let provider = rig
            .jwt_provider(Some(org), json!({"team_id": "team"}), json!({}), Role::Member)
            .await;
        rig.link(provider, owner, "alice").await;

        // The write path refuses a key outside the organization ...
        let foreign = JwtKeyMappingRow {
            id: JwtKeyMappingId::new(Ulid::new()),
            provider_id: provider,
            claim_name: "client_id".to_owned(),
            claim_value: "svc-other".to_owned(),
            key_id: other_key.key,
            created_by: "test".to_owned(),
            version: 1,
        };
        assert!(matches!(
            rig.repo
                .create_jwt_key_mapping(&mapping_audit(), &foreign, None)
                .await,
            Err(litellm_ports::identity::IdentityRepoError::Invalid(_))
        ));
        // ... and a row that got there anyway is still not honored at authentication.
        sqlx::query!(
            "INSERT INTO jwt_key_mappings (id, provider_id, claim_name, claim_value, key_id, created_by)
             VALUES ($1, $2, $3, $4, $5, 'test')",
            to_uuid(foreign.id.ulid()),
            to_uuid(provider.ulid()),
            foreign.claim_name,
            foreign.claim_value,
            to_uuid(other_key.key.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        let own = JwtKeyMappingRow {
            id: JwtKeyMappingId::new(Ulid::new()),
            claim_name: "client_id".to_owned(),
            claim_value: "svc-own".to_owned(),
            key_id: own_key.key,
            ..foreign.clone()
        };
        rig.repo
            .create_jwt_key_mapping(&mapping_audit(), &own, None)
            .await
            .unwrap();

        assert_eq!(
            rig.inference(&rig.jwt(json!({"client_id": "svc-other"})))
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated),
            "another organization's key"
        );
        let mapped = rig
            .inference(&rig.jwt(json!({"client_id": "svc-own"})))
            .await
            .unwrap();
        assert_eq!(mapped.key, Some(own_key.key), "the organization's own key");

        assert_eq!(
            rig.inference(&rig.jwt(json!({"team": other_team.to_string()})))
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated),
            "another organization's team"
        );
        let in_scope = rig
            .inference(&rig.jwt(json!({"team": team.to_string()})))
            .await
            .unwrap();
        assert_eq!((in_scope.team, in_scope.org), (team, org));
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn multi_tenant_issuer_requires_tenant_pin() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_tenant").await;
        rig.grant(&["jwt_auth"], json!({})).await;
        let provider = rig
            .jwt_provider(
                None,
                json!({"team_id": "team"}),
                json!({"tenant_claim": ["tid", "tenant-a"]}),
                Role::Member,
            )
            .await;
        rig.link(provider, rig.fx.owner, "alice").await;
        let team = rig.fx.team.to_string();

        assert!(
            rig.inference(&rig.jwt(json!({"team": team, "tid": "tenant-a"})))
                .await
                .is_ok()
        );
        for claims in [
            json!({"team": team, "tid": "tenant-b"}),
            json!({"team": team}),
        ] {
            assert_eq!(
                rig.inference(&rig.jwt(claims)).await.map(|_| ()),
                Err(AuthError::Unauthenticated)
            );
        }

        let unpinned = json!({
            "issuer": "https://login.microsoftonline.com/common/v2.0", "audience": AUD,
            "jwks_uri": "https://login.microsoftonline.com/common/discovery/v2.0/keys",
        });
        let org = ProviderScope::Org(rig.fx.org);
        assert!(validate_config(ProviderKind::Jwt, org, &unpinned).is_err());
        let mut pinned = unpinned;
        pinned["tenant_claim"] = json!(["tid", "tenant-a"]);
        assert!(validate_config(ProviderKind::Jwt, org, &pinned).is_ok());
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn jwt_key_mapping_uses_mapped_key_limits() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_key_map").await;
        rig.grant(&["jwt_auth", "jwt_key_mapping"], json!({})).await;
        let provider = rig
            .jwt_provider(None, json!({}), json!({}), Role::Member)
            .await;
        let issued = rig.fx.issue("mapped").await;
        let mapping = JwtKeyMappingRow {
            id: JwtKeyMappingId::new(Ulid::new()),
            provider_id: provider,
            claim_name: "client_id".to_owned(),
            claim_value: "svc-a".to_owned(),
            key_id: issued.key,
            created_by: "test".to_owned(),
            version: 1,
        };
        rig.repo
            .create_jwt_key_mapping(&mapping_audit(), &mapping, None)
            .await
            .unwrap();

        let token = rig.jwt(json!({"client_id": "svc-a"}));
        let p = rig.inference(&token).await.unwrap();
        assert_eq!(p.key, Some(issued.key));
        assert_eq!(p.via, jwt_method(provider));
        assert!(p.facts.key.is_some(), "the mapped key's own limits apply");
        assert_eq!(p.scopes, BTreeSet::from([KeyScope::Inference]));
        assert!(matches!(&p.subject.caller, Caller::Key { key, .. } if *key == issued.key));
        let actor = rig.admin(&token).await;
        assert!(matches!(
            actor.map(|a| a.subject.caller),
            Ok(Caller::Key { key, .. }) if key == issued.key
        ));

        assert_eq!(
            rig.inference(&rig.jwt(json!({"client_id": "svc-b"})))
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated),
            "an unmapped claim value selects nothing"
        );

        // The mapped key is read again every time: revoking it ends the access at once.
        sqlx::query!(
            "UPDATE api_keys SET state = 'revoked' WHERE id = $1",
            to_uuid(issued.key.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            rig.inference(&token).await.map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn exchange_assertions_are_judged_like_bearer_tokens_and_a_mapping_selects_the_key() {
    bounded(async {
        let rig = JwtRig::new("api_auth_exchange_assertions").await;
        let audiences = [AUD.to_owned()];
        let now = rig.fx.clock.now();
        let provider = rig
            .jwt_provider(None, json!({"team_id": "team"}), json!({}), Role::Member)
            .await;
        rig.link(provider, rig.fx.owner, "alice").await;
        let team = rig.fx.team.to_string();
        let token = |extra: Value| SecretValue::new(rig.jwt(extra));

        // Without the licence of the JWT authentication nothing is accepted.
        assert_eq!(
            rig.assertions
                .verify(&token(json!({"team": team})), Some(&audiences), now)
                .await
                .unwrap_err(),
            AssertionRefusal::Invalid
        );
        rig.grant(&["jwt_auth", "jwt_key_mapping"], json!({})).await;

        let verified = rig
            .assertions
            .verify(&token(json!({"team": team})), Some(&audiences), now)
            .await
            .unwrap();
        assert_eq!(
            (verified.provider, verified.subject.as_str()),
            (provider, "alice")
        );
        assert!(verified.expires_at > now);

        // An ID-JAG names an audience of the gateway's: a token for another one is refused, a
        // subject token of a token exchange leaves the audience to the provider.
        let elsewhere = ["https://other.example.test".to_owned()];
        assert_eq!(
            rig.assertions
                .verify(&token(json!({})), Some(&elsewhere), now)
                .await
                .unwrap_err(),
            AssertionRefusal::Invalid
        );
        assert!(
            rig.assertions
                .verify(&token(json!({})), None, now)
                .await
                .is_ok()
        );
        for refused in [
            SecretValue::new(rig.tampered(json!({}))),
            SecretValue::new("not-a-jwt"),
        ] {
            assert_eq!(
                rig.assertions
                    .verify(&refused, Some(&audiences), now)
                    .await
                    .unwrap_err(),
                AssertionRefusal::Invalid
            );
        }

        // Without a mapping the claims select the linked user and the team they name.
        assert!(rig.assertions.mapped(&verified).await.unwrap().is_none());
        let principal = rig.assertions.by_claims(&verified).await.unwrap().unwrap();
        assert_eq!(
            (principal.user, principal.team, principal.key),
            (rig.fx.owner, rig.fx.team, None)
        );
        let stranger = rig
            .assertions
            .verify(
                &token(json!({"sub": "mallory", "team": team})),
                Some(&audiences),
                now,
            )
            .await
            .unwrap();
        assert!(
            rig.assertions.by_claims(&stranger).await.unwrap().is_none(),
            "a subject nobody linked is no gateway user"
        );

        // A mapping row decides first: the principal is the mapped key's owner and team, and the
        // key rides along so its limits apply.
        let issued = rig.fx.issue("mapped").await;
        let mapping = JwtKeyMappingRow {
            id: JwtKeyMappingId::new(Ulid::new()),
            provider_id: provider,
            claim_name: "client_id".to_owned(),
            claim_value: "svc-a".to_owned(),
            key_id: issued.key,
            created_by: "test".to_owned(),
            version: 1,
        };
        rig.repo
            .create_jwt_key_mapping(&mapping_audit(), &mapping, None)
            .await
            .unwrap();
        let mapped_assertion = rig
            .assertions
            .verify(&token(json!({"client_id": "svc-a"})), Some(&audiences), now)
            .await
            .unwrap();
        let mapped = rig
            .assertions
            .mapped(&mapped_assertion)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            (mapped.user, mapped.team, mapped.key),
            (rig.fx.owner, rig.fx.team, Some(issued.key))
        );

        // A key that is revoked, like one blocked or expired, is refused, not replaced by the
        // claim user.
        sqlx::query!(
            "UPDATE api_keys SET state = 'revoked' WHERE id = $1",
            to_uuid(issued.key.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            rig.assertions
                .mapped(&mapped_assertion)
                .await
                .unwrap_err()
                .kind,
            OAuthErrorKind::InvalidGrant
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn jwt_verdict_is_cached_for_sixty_seconds() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_cache").await;
        rig.grant(&["jwt_auth", "jwt_key_mapping"], json!({})).await;
        let provider = rig
            .jwt_provider(None, json!({}), json!({}), Role::Member)
            .await;
        let issued = rig.fx.issue("mapped").await;
        let mapping = JwtKeyMappingRow {
            id: JwtKeyMappingId::new(Ulid::new()),
            provider_id: provider,
            claim_name: "client_id".to_owned(),
            claim_value: "svc-a".to_owned(),
            key_id: issued.key,
            created_by: "test".to_owned(),
            version: 1,
        };
        rig.repo
            .create_jwt_key_mapping(&mapping_audit(), &mapping, None)
            .await
            .unwrap();
        let token = rig.jwt(json!({"client_id": "svc-a"}));
        assert!(rig.inference(&token).await.is_ok());

        rig.repo
            .delete_jwt_key_mapping(&mapping_audit(), mapping.id, issued.key)
            .await
            .unwrap();
        rig.advance(59);
        assert!(
            rig.inference(&token).await.is_ok(),
            "the selection of a verified token is remembered"
        );
        rig.advance(2);
        assert_eq!(
            rig.inference(&token).await.map(|_| ()),
            Err(AuthError::Unauthenticated),
            "and forgotten after a minute: the mapping is gone"
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn format_match_but_invalid_never_falls_through() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_no_fallthrough").await;
        rig.grant(&["jwt_auth", "oauth2_introspection"], json!({}))
            .await;
        let provider = rig
            .jwt_provider(None, json!({"team_id": "team"}), json!({}), Role::Member)
            .await;
        rig.link(provider, rig.fx.owner, "alice").await;
        rig.introspection_provider().await;

        // The introspection endpoint would accept this very string; the JWT method must not ask.
        let forged = rig.tampered(json!({"team": rig.fx.team.to_string()}));
        rig.introspect_active(&forged, json!({}));
        assert_eq!(
            rig.inference(&forged).await.map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        assert_eq!(rig.idp.introspect_calls().len(), 0);

        // A token of an issuer no provider knows is not in the JWT format: introspection decides.
        let foreign = rig.idp.mint_jwt(
            rig.claims(json!({"iss": "https://other-issuer.example.test"})),
            &Mint::default(),
        );
        rig.introspect_active(&foreign, json!({}));
        assert!(rig.inference(&foreign).await.is_ok());
        assert_eq!(rig.idp.introspect_calls().len(), 1);

        // So is an opaque token.
        rig.introspect_active("opaque-token", json!({}));
        assert!(rig.inference("opaque-token").await.is_ok());
        assert_eq!(rig.idp.introspect_calls().len(), 2);

        // A known issuer with an audience no provider accepts is still the JWT method's: refused.
        let wrong_audience = rig.jwt(json!({"aud": "someone-else"}));
        rig.introspect_active(&wrong_audience, json!({}));
        assert_eq!(
            rig.inference(&wrong_audience).await.map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        assert_eq!(rig.idp.introspect_calls().len(), 2);
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn unlicensed_jwt_auth_blocks_but_virtual_keys_work() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_unlicensed").await;
        let provider = rig
            .jwt_provider(None, json!({"team_id": "team"}), json!({}), Role::Member)
            .await;
        rig.link(provider, rig.fx.owner, "alice").await;
        rig.introspection_provider().await;
        let issued = rig.fx.issue("k-1").await;

        let token = rig.jwt(json!({"team": rig.fx.team.to_string()}));
        assert_eq!(
            rig.inference(&token).await.map(|_| ()),
            Err(AuthError::LicenseRequired {
                feature: FeatureId::JwtAuth
            })
        );
        assert_eq!(rig.idp.jwks_hits(), 0, "an unlicensed method does no work");
        rig.introspect_active("opaque-token", json!({}));
        assert_eq!(
            rig.inference("opaque-token").await.map(|_| ()),
            Err(AuthError::LicenseRequired {
                feature: FeatureId::Oauth2Introspection
            })
        );
        assert_eq!(rig.idp.introspect_calls().len(), 0);

        let by_key = rig.inference(issued.secret.expose()).await.unwrap();
        assert_eq!(by_key.key, Some(issued.key));
        assert_eq!(by_key.via, AuthMethod::VirtualKey);
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn unlicensed_jwt_key_mapping_blocks_only_the_mapping() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_unlicensed_map").await;
        rig.grant(&["jwt_auth"], json!({})).await;
        let provider = rig
            .jwt_provider(None, json!({"team_id": "team"}), json!({}), Role::Member)
            .await;
        rig.link(provider, rig.fx.owner, "alice").await;
        let issued = rig.fx.issue("mapped").await;
        let mapping = JwtKeyMappingRow {
            id: JwtKeyMappingId::new(Ulid::new()),
            provider_id: provider,
            claim_name: "client_id".to_owned(),
            claim_value: "svc-a".to_owned(),
            key_id: issued.key,
            created_by: "test".to_owned(),
            version: 1,
        };
        rig.repo
            .create_jwt_key_mapping(&mapping_audit(), &mapping, None)
            .await
            .unwrap();

        assert_eq!(
            rig.inference(&rig.jwt(json!({"client_id": "svc-a"})))
                .await
                .map(|_| ()),
            Err(AuthError::LicenseRequired {
                feature: FeatureId::JwtKeyMapping
            })
        );
        let plain = rig
            .inference(&rig.jwt(json!({"team": rig.fx.team.to_string()})))
            .await
            .unwrap();
        assert_eq!(plain.key, None);
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn jwks_outage_is_503_and_bad_tokens_count_against_the_ip() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_outage").await;
        rig.grant(&["jwt_auth"], json!({})).await;
        let provider = rig
            .jwt_provider(None, json!({"team_id": "team"}), json!({}), Role::Member)
            .await;
        rig.link(provider, rig.fx.owner, "alice").await;
        let team = rig.fx.team.to_string();

        rig.idp.set_jwks_fault(Some(Fault::Status(500)));
        assert_eq!(
            rig.inference(&rig.jwt(json!({"team": team})))
                .await
                .map(|_| ()),
            Err(AuthError::Unavailable)
        );
        rig.idp.set_jwks_fault(None);
        rig.advance(61);

        let attacker = ctx([203, 0, 113, 77]);
        for n in 0..AuthConfig::default().fail_threshold {
            let forged = rig.tampered(json!({"team": team, "jti": n}));
            assert_eq!(
                rig.api
                    .authenticate_inference(Some(&bearer(&forged)), &attacker)
                    .await
                    .map(|_| ()),
                Err(AuthError::Unauthenticated),
                "failure {n}"
            );
        }
        let valid = rig.jwt(json!({"team": team}));
        let throttled = rig
            .api
            .authenticate_inference(Some(&bearer(&valid)), &attacker)
            .await;
        assert!(
            matches!(throttled, Err(AuthError::Throttled { .. })),
            "{throttled:?}"
        );
        assert!(
            rig.inference(&valid).await.is_ok(),
            "another source is unaffected"
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn shadow_jwt_provider_never_authenticates() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_shadow").await;
        rig.grant(&["jwt_auth"], json!({})).await;
        let provider = rig
            .jwt_provider(None, json!({"team_id": "team"}), json!({}), Role::Member)
            .await;
        rig.link(provider, rig.fx.owner, "alice").await;
        let token = rig.jwt(json!({"team": rig.fx.team.to_string()}));
        assert!(rig.inference(&token).await.is_ok());

        rig.set_mode(provider, "shadow").await;
        rig.advance(61);
        let hits = rig.idp.jwks_hits();
        assert_eq!(
            rig.inference(&token).await.map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        assert_eq!(
            rig.idp.jwks_hits(),
            hits,
            "a shadow provider is not even recognized"
        );

        rig.set_mode(provider, "active").await;
        assert!(rig.inference(&token).await.is_ok());
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn jwt_scopes_are_gated_and_intersect_the_roles() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_scopes").await;
        rig.grant(&["jwt_auth"], json!({})).await;
        let team = rig.fx.team.to_string();
        let claim_map = json!({"team_id": "team", "scopes": "scope"});
        let closed = rig
            .jwt_provider(None, claim_map, json!({}), Role::Member)
            .await;
        rig.link(closed, rig.fx.owner, "alice").await;
        let token = rig.jwt(json!({"team": team, "scope": "inference admin:write admin:read mcp bogus key:claim_self"}));

        let p = rig.inference(&token).await.unwrap();
        assert_eq!(
            p.scopes,
            BTreeSet::from([KeyScope::Inference, KeyScope::Mcp]),
            "admin scopes need allow_admin_scopes, key-specific scopes are never mapped"
        );
        let actor = rig.admin(&token).await.unwrap();
        assert_eq!(
            authorize(&actor.subject, &Action::Write(AdminResource::Organizations), &Target::default()),
            Decision::Deny(DenyReason::MissingKeyScope(KeyScope::AdminWrite))
        );

        rig.set_config(
            closed,
            json!({"issuer": rig.issuer(), "audience": AUD, "jwks_uri": format!("{}/jwks", rig.issuer()),
                   "claim_map": {"team_id": "team", "scopes": "scope"}, "allow_admin_scopes": true}),
        )
        .await;
        rig.advance(61);
        let p = rig.inference(&token).await.unwrap();
        assert!(p.scopes.contains(&KeyScope::AdminWrite) && p.scopes.contains(&KeyScope::AdminRead));
        assert!(!p.scopes.contains(&KeyScope::KeyClaimSelf));
        let actor = rig.admin(&token).await.unwrap();
        assert_eq!(
            authorize(&actor.subject, &Action::Write(AdminResource::Organizations), &Target::default()),
            Decision::Deny(DenyReason::NotPermitted),
            "the admin scope passes the gate, but a member's roles still decide: the two intersect"
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn jwt_roles_go_through_mappings_and_the_provider_ceiling() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_roles").await;
        rig.grant(&["jwt_auth"], json!({})).await;
        let (org, team) = (rig.fx.org, rig.fx.team);
        let provider = rig
            .jwt_provider(
                None,
                json!({"team_id": "team", "roles": "roles"}),
                json!({}),
                Role::Member,
            )
            .await;
        let erin = rig.fx.h.user("erin@example.test", None).await;
        rig.link(provider, erin, "erin").await;
        for (group, role) in [("g-member", Role::Member), ("g-admin", Role::TeamAdmin)] {
            let mapping = MappingRow {
                id: RoleMappingId::new(Ulid::new()),
                provider_id: provider,
                match_: MappingMatch::Group(group.to_owned()),
                target: MappingTarget::Team(org, team, role),
                confirm_platform_role: false,
                created_by_user: None,
            };
            rig.repo
                .create_mapping(&mapping_audit(), &mapping, None)
                .await
                .unwrap();
        }
        rig.directory.reload().await.unwrap();
        let claims = |roles: Value| {
            rig.jwt(json!({"sub": "erin", "team": team.to_string(), "roles": roles}))
        };

        assert_eq!(
            rig.inference(&claims(json!(["unmapped"])))
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated),
            "a role no mapping names grants nothing, so the user has no membership"
        );
        assert_eq!(
            rig.inference(&claims(json!(["g-admin"]))).await.map(|_| ()),
            Err(AuthError::Unauthenticated),
            "a mapping above the provider's max_role is dropped at evaluation"
        );
        let p = rig.inference(&claims(json!(["g-member"]))).await.unwrap();
        assert_eq!(p.user, Some(erin));
        assert_eq!(p.subject.grants, member_grant(team));
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn user_id_upsert_is_a_hard_limit_jit_with_no_verified_placeholder() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_upsert").await;
        rig.grant(&["jwt_auth"], json!({"max_idp_users": 1})).await;
        let team = rig.fx.team;
        let provider = rig
            .jwt_provider(
                None,
                json!({"email": "email"}),
                json!({"user_id_upsert": true, "unregistered_behavior": {"default_team": team.to_string()}}),
                Role::Member,
            )
            .await;

        let carol = rig
            .jwt(json!({"sub": "carol", "email": "carol@example.test", "email_verified": false}));
        let p = rig.inference(&carol).await.unwrap();
        assert_eq!((p.team, p.via), (team, jwt_method(provider)));
        assert!(p.membership.is_none(), "the default team is not a membership");
        let created = p.user.unwrap();
        let stored = sqlx::query_scalar!(
            "SELECT email FROM users WHERE id = $1",
            to_uuid(created.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert!(
            stored.ends_with(&format!("@{JIT_PLACEHOLDER_DOMAIN}")),
            "an unverified e-mail is never stored: {stored}"
        );

        assert_eq!(
            rig.inference(&rig.jwt(json!({"sub": "dave", "email": "dave@example.test", "email_verified": true})))
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated),
            "the license limit on idp users is hard"
        );
        assert_eq!(rig.jwt_identities().await, 1);

        assert_eq!(
            rig.inference(&rig.jwt(json!({"sub": "mallory", "email": "dev@example.test", "email_verified": true})))
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated),
            "an asserted e-mail never links, or takes over, an existing account"
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn introspection_active_and_cache() {
    bounded(async {
        let rig = JwtRig::new("api_auth_introspect").await;
        rig.grant(&["oauth2_introspection"], json!({})).await;
        let provider = rig.introspection_provider().await;
        let (owner, team) = (rig.fx.owner, rig.fx.team);
        rig.introspect_active("tok-a", json!({}));

        let p = rig.inference("tok-a").await.unwrap();
        assert_eq!((p.key, p.user, p.team), (None, Some(owner), team));
        assert_eq!(p.via, AuthMethod::Introspection { provider });
        assert_eq!(p.scopes, BTreeSet::from([KeyScope::Inference]));
        let calls = rig.idp.introspect_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].basic,
            Some((INTRO_CLIENT.to_owned(), INTRO_SECRET.to_owned()))
        );
        assert_eq!(
            calls[0].form.get("token").map(String::as_str),
            Some("tok-a")
        );
        assert_eq!(
            calls[0].form.get("token_type_hint").map(String::as_str),
            Some("access_token")
        );

        assert!(rig.inference("tok-a").await.is_ok());
        assert_eq!(
            rig.idp.introspect_calls().len(),
            1,
            "a positive answer is cached"
        );
        rig.introspect_active("tok-b", json!({}));
        assert!(rig.inference("tok-b").await.is_ok());
        assert_eq!(
            rig.idp.introspect_calls().len(),
            2,
            "the cache is keyed by the token"
        );

        rig.idp.revoke("tok-a");
        rig.advance(59);
        assert!(
            rig.inference("tok-a").await.is_ok(),
            "within a minute the cache still answers"
        );
        rig.advance(2);
        assert_eq!(
            rig.inference("tok-a").await.map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        assert_eq!(rig.idp.introspect_calls().len(), 3);
        assert_eq!(
            rig.inference("tok-a").await.map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        assert_eq!(
            rig.idp.introspect_calls().len(),
            3,
            "a negative answer is cached"
        );
        rig.advance(11);
        assert_eq!(
            rig.inference("tok-a").await.map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        assert_eq!(rig.idp.introspect_calls().len(), 4, "for ten seconds only");

        // The positive cache never outlives the token's own end.
        let soon = rig.now_s() + 30;
        rig.introspect_active("tok-soon", json!({"exp": soon}));
        assert!(rig.inference("tok-soon").await.is_ok());
        assert_eq!(rig.idp.introspect_calls().len(), 5);
        rig.advance(31);
        assert_eq!(
            rig.inference("tok-soon").await.map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        assert_eq!(rig.idp.introspect_calls().len(), 6);
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn introspection_endpoint_failure_is_503() {
    bounded(async {
        let rig = JwtRig::new("api_auth_introspect_down").await;
        rig.grant(&["oauth2_introspection"], json!({})).await;
        let provider = rig.introspection_provider().await;
        rig.introspect_active("tok-a", json!({}));

        for fault in [Fault::Status(500), Fault::Garbage, Fault::Oversize] {
            rig.idp.set_introspection_fault(Some(fault.clone()));
            assert_eq!(
                rig.inference("tok-a").await.map(|_| ()),
                Err(AuthError::Unavailable),
                "{fault:?}"
            );
        }
        rig.idp.set_introspection_fault(None);
        assert!(
            rig.inference("tok-a").await.is_ok(),
            "a failure is never cached"
        );
        rig.advance(61);

        rig.set_config(
            provider,
            rig.introspection_config(&json!({"endpoint": "http://127.0.0.1:1/introspect"})),
        )
        .await;
        assert_eq!(
            rig.inference("tok-a").await.map(|_| ()),
            Err(AuthError::Unavailable),
            "an endpoint nobody listens on fails closed"
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn introspection_role_field_is_not_trusted() {
    bounded(async {
        let rig = JwtRig::new("api_auth_introspect_role").await;
        rig.grant(&["oauth2_introspection"], json!({})).await;
        rig.introspection_provider().await;
        rig.introspect_active(
            "tok-a",
            json!({"role": "platform_admin", "roles": ["platform_admin"], "scope": "admin:write inference",
                   "is_admin": true, "groups": ["admins"]}),
        );

        let p = rig.inference("tok-a").await.unwrap();
        assert_eq!(p.scopes, BTreeSet::from([KeyScope::Inference]));
        assert_eq!(p.subject.grants, member_grant(rig.fx.team));
        let actor = rig.admin("tok-a").await.unwrap();
        assert!(!actor.subject.grants.iter().any(|g| g.scope == RoleScope::Platform));
        assert_eq!(
            authorize(&actor.subject, &Action::Write(AdminResource::Organizations), &Target::default()),
            Decision::Deny(DenyReason::MissingKeyScope(KeyScope::AdminWrite))
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn introspection_checks_what_it_is_configured_to_check() {
    bounded(async {
        let rig = JwtRig::new("api_auth_introspect_checks").await;
        rig.grant(&["oauth2_introspection"], json!({})).await;
        let provider = rig.introspection_provider().await;
        let ghost = UserId::new(Ulid::new()).to_string();
        rig.introspect_active("tok-inactive", json!({"active": false}));
        rig.introspect_active("tok-ghost", json!({"uid": ghost}));
        rig.introspect_active("tok-not-an-id", json!({"uid": "not-an-id"}));
        rig.introspect_active("tok-no-user", json!({"uid": null}));
        rig.introspect_active("tok-bad-team", json!({"tid": "not-an-id"}));
        rig.introspect_active("tok-a", json!({"aud": ["gateway-api"]}));
        for rejected in [
            "tok-inactive",
            "tok-ghost",
            "tok-not-an-id",
            "tok-no-user",
            "tok-bad-team",
        ] {
            assert_eq!(
                rig.inference(rejected).await.map(|_| ()),
                Err(AuthError::Unauthenticated),
                "{rejected}"
            );
        }
        assert!(rig.inference("tok-a").await.is_ok());

        rig.set_config(
            provider,
            rig.introspection_config(&json!({"expected_client_id": "svc-b"})),
        )
        .await;
        rig.introspect_active("tok-b", json!({"aud": ["gateway-api"]}));
        assert_eq!(
            rig.inference("tok-b").await.map(|_| ()),
            Err(AuthError::Unauthenticated),
            "another client's token"
        );
        rig.set_config(
            provider,
            rig.introspection_config(
                &json!({"expected_client_id": "svc-a", "expected_aud": "other-api"}),
            ),
        )
        .await;
        rig.introspect_active("tok-c", json!({"aud": ["gateway-api"]}));
        assert_eq!(
            rig.inference("tok-c").await.map(|_| ()),
            Err(AuthError::Unauthenticated),
            "a token for another audience"
        );
        rig.set_config(
            provider,
            rig.introspection_config(
                &json!({"expected_client_id": "svc-a", "expected_aud": "gateway-api"}),
            ),
        )
        .await;
        rig.introspect_active("tok-d", json!({"aud": ["gateway-api"]}));
        assert!(rig.inference("tok-d").await.is_ok());
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn tokens_never_reach_logs_or_errors() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_secrecy").await;
        rig.grant(&["jwt_auth", "oauth2_introspection"], json!({}))
            .await;
        let provider = rig
            .jwt_provider(None, json!({"team_id": "team"}), json!({}), Role::Member)
            .await;
        rig.link(provider, rig.fx.owner, "alice").await;
        rig.introspection_provider().await;
        let (logs, _guard) = crate::support::capture_logs();

        let forged = rig.tampered(json!({"team": rig.fx.team.to_string()}));
        let valid = rig.jwt(json!({"team": rig.fx.team.to_string()}));
        let opaque = "opaque-secret-credential-0123456789";
        rig.introspect_active(opaque, json!({}));
        let mut outcomes = vec![
            rig.inference(&forged).await.map(|_| ()),
            rig.inference(&valid).await.map(|_| ()),
            rig.inference(opaque).await.map(|_| ()),
        ];
        rig.idp.set_jwks_fault(Some(Fault::Status(500)));
        rig.advance(601);
        rig.idp.set_introspection_fault(Some(Fault::Status(500)));
        outcomes.push(
            rig.inference(&rig.jwt(json!({"jti": "x"})))
                .await
                .map(|_| ()),
        );
        outcomes.push(
            rig.inference("opaque-secret-credential-other")
                .await
                .map(|_| ()),
        );

        let text = logs.text();
        let shown = format!("{outcomes:?}");
        for token in [
            forged.as_str(),
            valid.as_str(),
            opaque,
            "opaque-secret-credential-other",
        ] {
            assert!(!text.contains(token) && !shown.contains(token));
            for part in token.split('.').filter(|p| p.len() > 20) {
                assert!(!text.contains(part) && !shown.contains(part));
            }
        }
        assert!(!text.contains(INTRO_SECRET));
        rig.stop().await;
    })
    .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn introspection_active_and_cache_keycloak() {
    let Some(admin) = litellm_test_suite::keycloak::KeycloakAdmin::connect(
        "app::identity::api_auth::introspection_active_and_cache_keycloak",
    )
    .unwrap() else {
        return;
    };
    let realm = admin.create_realm().await.unwrap();
    let client = realm
        .oidc_client(litellm_test_suite::keycloak::OidcClientSpec {
            client_id: "svc".to_owned(),
            redirect_uri: Url::parse("https://gw.example.test/cb").unwrap(),
            confidential: true,
            require_pkce: false,
        })
        .await
        .unwrap();
    let token = realm.service_account_token(&client).await.unwrap();
    let introspector = HttpIntrospector::with_settings(
        HttpClients::new(HttpConfig::default()).unwrap(),
        IntrospectionSettings {
            platform_policy: loopback_policy(),
            ..IntrospectionSettings::default()
        },
    );
    let cfg = litellm_domain::identity::provider::IntrospectionConfig {
        endpoint: Url::parse(&format!(
            "{}/protocol/openid-connect/token/introspect",
            realm.issuer
        ))
        .unwrap(),
        client_id: client.client_id.clone(),
        expected_client_id: None,
        expected_aud: None,
        user_field: "sub".to_owned(),
        team_field: "team".to_owned(),
    };
    let row = crate::infra_identity::webhook::provider_row(ProviderKind::Oauth2Introspection);
    let secret = client.secret.clone().unwrap();
    let live = introspector.introspect(&row, &cfg, &secret, &token).await;
    let bogus = introspector
        .introspect(&row, &cfg, &secret, &SecretValue::new("not-a-token"))
        .await;
    realm.delete().await.unwrap();
    assert!(live.unwrap().active);
    assert!(!bogus.unwrap().active);
}

fn org_jwt_config(rig: &JwtRig, extra: Value) -> Value {
    let mut config = json!({
        "issuer": rig.issuer(), "audience": AUD, "jwks_uri": "https://jwks.example.test/keys",
    });
    if let (Some(base), Some(more)) = (config.as_object_mut(), extra.as_object()) {
        base.extend(more.clone());
    }
    config
}

#[tokio::test]
async fn jwt_fallback_team_is_confined_to_the_provider_org() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_fallback_scope").await;
        rig.grant(&["jwt_auth"], json!({})).await;
        let org = rig.fx.org;
        let other_org = rig.fx.h.org("other").await;
        let other_team = rig.fx.h.team(other_org, "elsewhere").await;
        let bob = rig.fx.h.user("bob@example.test", None).await;
        rig.fx
            .h
            .member(bob, other_org, Some(other_team), Role::Member)
            .await;
        let provider = rig
            .jwt_provider(Some(org), json!({}), json!({}), Role::Member)
            .await;
        rig.link(provider, bob, "bob").await;
        rig.link(provider, rig.fx.owner, "alice").await;

        assert_eq!(
            rig.inference(&rig.jwt(json!({"sub": "bob"})))
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated),
            "the only team of a user of another organization is not this provider's to give"
        );
        let own = rig.inference(&rig.jwt(json!({}))).await.unwrap();
        assert_eq!((own.team, own.org), (rig.fx.team, org));

        let dave = rig.fx.h.user("dave@example.test", None).await;
        rig.fx
            .h
            .member(dave, org, Some(rig.fx.team), Role::Member)
            .await;
        rig.fx
            .h
            .member(dave, other_org, Some(other_team), Role::Member)
            .await;
        rig.link(provider, dave, "dave").await;
        let both = rig
            .inference(&rig.jwt(json!({"sub": "dave"})))
            .await
            .unwrap();
        assert_eq!(
            (both.team, both.org),
            (rig.fx.team, org),
            "memberships of other organizations do not make the user's team ambiguous"
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn default_team_outside_the_provider_org_is_refused() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_default_scope").await;
        rig.grant(&["jwt_auth"], json!({})).await;
        let org = rig.fx.org;
        let other_org = rig.fx.h.org("other").await;
        let other_team = rig.fx.h.team(other_org, "elsewhere").await;
        let carol = rig.fx.h.user("carol@example.test", None).await;
        let provider = rig
            .jwt_provider(
                Some(org),
                json!({}),
                json!({"unregistered_behavior": {"default_team": other_team.to_string()}}),
                Role::Member,
            )
            .await;
        rig.link(provider, carol, "carol").await;
        let token = rig.jwt(json!({"sub": "carol"}));

        assert_eq!(
            rig.inference(&token).await.map(|_| ()),
            Err(AuthError::Unauthenticated),
            "a default team of another organization"
        );
        rig.set_config(
            provider,
            org_jwt_config(
                &rig,
                json!({"unregistered_behavior": {"default_team": rig.fx.team.to_string()}}),
            ),
        )
        .await;
        let p = rig.inference(&token).await.unwrap();
        assert_eq!((p.team, p.org, p.user), (rig.fx.team, org, Some(carol)));
        assert!(p.membership.is_none());
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn verdict_cache_is_dropped_when_the_directory_is_rebuilt() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_cache_generation").await;
        rig.grant(&["jwt_auth"], json!({})).await;
        let claim_map = json!({"team_id": "team", "scopes": "scope"});
        let provider = rig
            .jwt_provider(
                None,
                claim_map.clone(),
                json!({"allow_admin_scopes": true}),
                Role::Member,
            )
            .await;
        rig.link(provider, rig.fx.owner, "alice").await;
        let token = rig.jwt(json!({"team": rig.fx.team.to_string(), "scope": "admin:write"}));

        let before = rig.inference(&token).await.unwrap();
        assert!(before.scopes.contains(&KeyScope::AdminWrite));

        rig.set_config(
            provider,
            json!({"issuer": rig.issuer(), "audience": AUD, "jwks_uri": format!("{}/jwks", rig.issuer()),
                   "claim_map": claim_map, "allow_admin_scopes": false}),
        )
        .await;
        let after = rig.inference(&token).await.unwrap();
        assert!(
            !after.scopes.contains(&KeyScope::AdminWrite),
            "the same token is judged again under the rebuilt directory, inside the cache window"
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_removed_issuer_does_not_keep_its_jwt_verdict() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_cache_method").await;
        rig.grant(&["jwt_auth", "oauth2_introspection"], json!({}))
            .await;
        let provider = rig
            .jwt_provider(None, json!({"team_id": "team"}), json!({}), Role::Member)
            .await;
        rig.link(provider, rig.fx.owner, "alice").await;
        rig.introspection_provider().await;
        let token = rig.jwt(json!({"team": rig.fx.team.to_string()}));
        assert!(rig.inference(&token).await.is_ok());

        rig.set_mode(provider, "shadow").await;
        assert_eq!(
            rig.inference(&token).await.map(|_| ()),
            Err(AuthError::Unauthenticated),
            "with the issuer gone the token is an opaque one, and introspection has never seen it"
        );
        assert_eq!(rig.idp.introspect_calls().len(), 1);

        rig.set_mode(provider, "active").await;
        assert!(rig.inference(&token).await.is_ok());
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn no_bearer_and_no_external_methods_fail_closed() {
    let creds = bearer("any-credential");
    assert!(!NoBearerAuth.recognizes(&creds));
    assert_eq!(
        NoBearerAuth.select(&creds).await.map(|_| ()),
        Err(AuthError::Unauthenticated)
    );
    assert_eq!(
        NoExternalAuth
            .webhook(&creds, &ctx([203, 0, 113, 9]))
            .await
            .map(|_| ()),
        Err(AuthError::Unauthenticated)
    );
}

#[tokio::test]
async fn a_shared_authenticator_answers_like_the_one_it_wraps() {
    bounded(async {
        let fx = fixture("api_auth_arc").await;
        let issued = fx.issue("k-1").await;
        let run = start(&fx, "api_auth_arc", AuthConfig::default()).await;
        let api = Arc::new(ApiAuthenticator::new(run.authenticator()));
        let creds = Credentials::Bearer(issued.secret.clone());
        let here = ctx([203, 0, 113, 9]);

        let principal = api
            .authenticate_inference(Some(&creds), &here)
            .await
            .unwrap();
        assert_eq!(principal.key, Some(issued.key));
        let actor = api.authenticate_admin(Some(&creds), &here).await.unwrap();
        assert!(matches!(actor.subject.caller, Caller::Key { key, .. } if key == issued.key));
        assert_eq!(
            api.authenticate_inference(None, &here).await.map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        run.stop().await;
    })
    .await;
}

#[tokio::test]
async fn fallback_after_keys_asks_the_webhook_only_after_the_key_is_refused() {
    bounded(async {
        let fx = fixture("api_auth_wh_fallback").await;
        let issued = fx.issue("k-1").await;
        let (owner, team) = (fx.owner, fx.team);
        let rig = Rig::new(
            fx,
            "api_auth_wh_fallback",
            json!({"mode": "fallback_after_keys"}),
            vec![("cred-user", Reply::Signed(allow_user(owner, team, 30)))],
        )
        .await;

        let by_key = rig.inference(issued.secret.expose()).await.unwrap();
        assert_eq!(by_key.via, AuthMethod::VirtualKey);
        assert_eq!(rig.peer_calls(), 0, "a valid key never reaches the webhook");

        let provider = rig.webhook;
        let by_hook = rig.inference("cred-user").await.unwrap();
        assert_eq!(by_hook.user, Some(owner));
        assert_eq!(by_hook.via, AuthMethod::Webhook { provider });
        let admin = rig.admin("cred-user").await.unwrap();
        assert!(matches!(admin.subject.caller, Caller::External { .. }));

        assert_eq!(
            rig.inference("cred-unknown-to-the-peer").await.map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        assert_eq!(
            rig.admin("cred-unknown-to-the-peer").await.map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        rig.stop().await;
    })
    .await;
}

async fn map_groups(rig: &JwtRig, provider: IdentityProviderId, groups: &[&str]) {
    for group in groups {
        let mapping = MappingRow {
            id: RoleMappingId::new(Ulid::new()),
            provider_id: provider,
            match_: MappingMatch::Group((*group).to_owned()),
            target: MappingTarget::Team(rig.fx.org, rig.fx.team, Role::Member),
            confirm_platform_role: false,
            created_by_user: None,
        };
        rig.repo
            .create_mapping(&mapping_audit(), &mapping, None)
            .await
            .unwrap();
    }
    rig.directory.reload().await.unwrap();
}

#[tokio::test]
async fn role_claims_of_every_scalar_shape_are_matched_as_text_and_other_shapes_are_ignored() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_claim_shapes").await;
        rig.grant(&["jwt_auth"], json!({})).await;
        let team = rig.fx.team;
        let provider = rig
            .jwt_provider(
                None,
                json!({"team_id": "team", "roles": "roles"}),
                json!({}),
                Role::Member,
            )
            .await;
        let erin = rig.fx.h.user("erin@example.test", None).await;
        rig.link(provider, erin, "erin").await;
        map_groups(&rig, provider, &["true", "42", "2.5", "g-text"]).await;
        let token = |roles: Value| {
            rig.jwt(json!({"sub": "erin", "team": team.to_string(), "roles": roles}))
        };

        for ignored in [
            json!([null, {"nested": "g-text"}, ["g-text"]]),
            json!(null),
            json!({"role": "g-text"}),
        ] {
            assert_eq!(
                rig.inference(&token(ignored.clone())).await.map(|_| ()),
                Err(AuthError::Unauthenticated),
                "{ignored}"
            );
        }
        for matched in [
            json!([true]),
            json!([42]),
            json!([2.5]),
            json!(["unmapped", null, 42]),
            json!(true),
            json!(42),
            json!("g-text"),
        ] {
            let principal = rig.inference(&token(matched.clone())).await.unwrap();
            assert_eq!(principal.user, Some(erin), "{matched}");
            assert_eq!(principal.subject.grants, member_grant(team), "{matched}");
        }
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
async fn email_verified_as_text_is_honored_only_when_it_says_true() {
    bounded(async {
        let rig = JwtRig::new("api_auth_jwt_email_verified_text").await;
        rig.grant(&["jwt_auth"], json!({})).await;
        let team = rig.fx.team;
        rig.jwt_provider(
            None,
            json!({"email": "email"}),
            json!({"user_id_upsert": true, "unregistered_behavior": {"default_team": team.to_string()}}),
            Role::Member,
        )
        .await;

        for (sub, verified, kept) in [
            ("hana", json!("true"), true),
            ("ivan", json!("false"), false),
            ("judy", json!("yes"), false),
            ("kate", json!(1), false),
        ] {
            let address = format!("{sub}@example.test");
            let token = rig.jwt(json!({"sub": sub, "email": address, "email_verified": verified}));
            let user = rig.inference(&token).await.unwrap().user.unwrap();
            let stored = sqlx::query_scalar!(
                "SELECT email FROM users WHERE id = $1",
                to_uuid(user.ulid())
            )
            .fetch_one(&rig.fx.h.pool)
            .await
            .unwrap();
            if kept {
                assert_eq!(stored, address, "{verified}");
            } else {
                assert!(
                    stored.ends_with(&format!("@{JIT_PLACEHOLDER_DOMAIN}")),
                    "{verified}: {stored}"
                );
            }
        }
        rig.stop().await;
    })
    .await;
}

fn mcp_ctx() -> RequestContext {
    RequestContext {
        route: "/mcp".to_owned(),
        ..ctx([203, 0, 113, 9])
    }
}

fn header_map(pairs: &[(&str, &str)]) -> http::HeaderMap {
    pairs
        .iter()
        .map(|(name, value)| {
            (
                http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
                http::HeaderValue::from_str(value).unwrap(),
            )
        })
        .collect()
}

fn names(read: &ApiCredentials) -> Vec<&str> {
    let mut names: Vec<&str> = read.consumed.iter().map(http::HeaderName::as_str).collect();
    names.sort_unstable();
    names
}

fn gateway_only(token: &SecretValue) -> ApiCredentials {
    ApiCredentials {
        gateway: Some(Credentials::Bearer(token.clone())),
        upstream: None,
        consumed: HashSet::new(),
    }
}

async fn scoped_key(fx: &Fx, idem: &str, scopes: &[KeyScope]) -> (ApiKeyId, SecretValue) {
    let mut req = request(fx.team, OwnerRef::User(fx.owner));
    req.scopes = scopes.iter().copied().collect();
    let issued = fx
        .keys
        .create(&fx.member, req, idem, &body(idem))
        .await
        .unwrap();
    (issued.key, issued.secret)
}

#[tokio::test]
async fn mcp_key_needs_mcp_scope_and_inference_only_key_is_forbidden() {
    bounded(async {
        let fx = fixture("api_auth_mcp_scope").await;
        let (inference_key, inference_secret) =
            scoped_key(&fx, "inf", &[KeyScope::Inference]).await;
        let (mcp_key, mcp_secret) = scoped_key(&fx, "mcp", &[KeyScope::Mcp]).await;
        let run = start(&fx, "api_auth_mcp_scope", AuthConfig::default()).await;
        let api = ApiAuthenticator::new(run.authenticator());
        let here = mcp_ctx();

        assert_eq!(
            api.authenticate_mcp(&gateway_only(&inference_secret), &here)
                .await
                .map(|_| ()),
            Err(AuthError::Forbidden)
        );
        let allowed = api
            .authenticate_mcp(&gateway_only(&mcp_secret), &here)
            .await
            .unwrap();
        assert_eq!(allowed.principal.key, Some(mcp_key));
        assert_ne!(Some(inference_key), allowed.principal.key);
        run.stop().await;
    })
    .await;
}

#[tokio::test]
async fn inference_key_without_mcp_scope_cannot_use_mcp_and_mcp_key_cannot_infer() {
    bounded(async {
        let fx = fixture("api_auth_mcp_both_ways").await;
        let (_, inference_only) = scoped_key(&fx, "inf", &[KeyScope::Inference]).await;
        let (_, mcp_only) = scoped_key(&fx, "mcp", &[KeyScope::Mcp]).await;
        let (both_key, both) = scoped_key(&fx, "both", &[KeyScope::Inference, KeyScope::Mcp]).await;
        let run = start(&fx, "api_auth_mcp_both_ways", AuthConfig::default()).await;
        let api = ApiAuthenticator::new(run.authenticator());
        let here = mcp_ctx();
        let infer = |secret: &SecretValue| {
            let creds = Credentials::Bearer(secret.clone());
            let api = &api;
            let here = &here;
            async move {
                api.authenticate_inference(Some(&creds), here)
                    .await
                    .map(|p| p.key)
            }
        };
        let use_mcp = |secret: &SecretValue| {
            let creds = gateway_only(secret);
            let api = &api;
            let here = &here;
            async move {
                api.authenticate_mcp(&creds, here)
                    .await
                    .map(|a| a.principal.key)
            }
        };

        // Each key is used for its own purpose first so that the principal is cached when the
        // other purpose is tried.
        assert!(infer(&inference_only).await.is_ok());
        assert_eq!(use_mcp(&inference_only).await, Err(AuthError::Forbidden));
        assert!(use_mcp(&mcp_only).await.is_ok());
        assert_eq!(infer(&mcp_only).await, Err(AuthError::Forbidden));
        assert_eq!(infer(&both).await, Ok(Some(both_key)));
        assert_eq!(use_mcp(&both).await, Ok(Some(both_key)));
        run.stop().await;
    })
    .await;
}

#[tokio::test]
async fn scope_denied_key_is_not_cached() {
    bounded(async {
        let fx = fixture("api_auth_mcp_not_cached").await;
        let (key, secret) = scoped_key(&fx, "inf", &[KeyScope::Inference]).await;
        let run = start(&fx, "api_auth_mcp_not_cached", AuthConfig::default()).await;
        let api = ApiAuthenticator::new(run.authenticator());
        let here = mcp_ctx();

        assert_eq!(
            api.authenticate_mcp(&gateway_only(&secret), &here)
                .await
                .map(|_| ()),
            Err(AuthError::Forbidden)
        );
        sqlx::query!(
            "UPDATE api_keys SET scopes = ARRAY['inference', 'mcp'] WHERE id = $1",
            to_uuid(key.ulid())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        let granted = api
            .authenticate_mcp(&gateway_only(&secret), &here)
            .await
            .unwrap();
        assert!(granted.principal.scopes.contains(&KeyScope::Mcp));
        run.stop().await;
    })
    .await;
}

#[tokio::test]
async fn entity_selected_by_an_external_method_needs_the_mcp_scope_too() {
    bounded(async {
        let fx = fixture("api_auth_mcp_selected").await;
        let (inference_key, _) = scoped_key(&fx, "inf", &[KeyScope::Inference]).await;
        let (mcp_key, _) = scoped_key(&fx, "mcp", &[KeyScope::Mcp]).await;
        let (owner, team) = (fx.owner, fx.team);
        let rig = Rig::new(
            fx,
            "api_auth_mcp_selected",
            json!({}),
            vec![
                (
                    "cred-inference-key",
                    Reply::Signed(allow_key(inference_key)),
                ),
                ("cred-mcp-key", Reply::Signed(allow_key(mcp_key))),
                ("cred-user", Reply::Signed(allow_user(owner, team, 30))),
            ],
        )
        .await;
        let here = mcp_ctx();
        let via = |token: &str| {
            let creds = gateway_only(&SecretValue::new(token));
            let api = &rig.api;
            let here = &here;
            async move {
                api.authenticate_mcp(&creds, here)
                    .await
                    .map(|a| a.principal.key)
            }
        };

        assert_eq!(via("cred-inference-key").await, Err(AuthError::Forbidden));
        assert_eq!(via("cred-mcp-key").await, Ok(Some(mcp_key)));
        assert_eq!(via("cred-user").await, Err(AuthError::Forbidden));
        assert!(rig.inference("cred-user").await.is_ok());
        rig.stop().await;
    })
    .await;
}

fn granted(entity: Selected, grant: OAuthGrantId) -> GrantedMcp {
    GrantedMcp {
        selection: Selection {
            method: AuthMethod::GatewayOAuth { grant },
            entity,
            scopes: BTreeSet::from([KeyScope::Mcp]),
            scope_org: None,
        },
        client_id: Some("client-1".to_owned()),
        upstream_credential: None,
        consumed: HashSet::new(),
    }
}

#[tokio::test]
async fn a_grant_for_a_key_carries_the_keys_standing_and_ends_with_the_key() {
    bounded(async {
        let fx = fixture("api_auth_granted_key").await;
        let (inference_key, _) = scoped_key(&fx, "inf", &[KeyScope::Inference]).await;
        let (key, secret) = scoped_key(&fx, "mcp", &[KeyScope::Mcp]).await;
        let run = start(&fx, "api_auth_granted_key", AuthConfig::default()).await;
        let api = ApiAuthenticator::new(run.authenticator());
        let here = mcp_ctx();
        let grant = OAuthGrantId::new(Ulid::new());

        // The grant is admitted as the key itself: same identity, limits, network controls and
        // admission settings as a call with the key's own secret, only the method differs.
        let own = api
            .authenticate_mcp(&gateway_only(&secret), &here)
            .await
            .unwrap();
        let via_grant = api
            .authenticate_granted_mcp(granted(Selected::Key(key), grant), &here)
            .await
            .unwrap();
        let (a, b) = (&own.principal, &via_grant.principal);
        assert_eq!(b.via, AuthMethod::GatewayOAuth { grant });
        assert_eq!(
            (a.key, a.org, a.team, a.user, a.project),
            (b.key, b.org, b.team, b.user, b.project)
        );
        assert_eq!(
            (&a.facts, &a.network, &a.key_admission, &a.scopes),
            (&b.facts, &b.network, &b.key_admission, &b.scopes)
        );
        assert_eq!(via_grant.client_id.as_deref(), Some("client-1"));

        // A key that holds no `mcp` scope cannot be reached through a grant either.
        assert_eq!(
            api.authenticate_granted_mcp(granted(Selected::Key(inference_key), grant), &here)
                .await
                .map(|_| ()),
            Err(AuthError::Forbidden)
        );

        // Revoking the key ends the grant at once; the next request is refused.
        sqlx::query!(
            "UPDATE api_keys SET state = 'revoked' WHERE id = $1",
            to_uuid(key.ulid())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            api.authenticate_granted_mcp(granted(Selected::Key(key), grant), &here)
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        run.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_grant_for_a_user_holds_only_the_mcp_scope_and_ends_with_the_user() {
    bounded(async {
        let fx = fixture("api_auth_granted_user").await;
        let (owner, team) = (fx.owner, fx.team);
        let run = start(&fx, "api_auth_granted_user", AuthConfig::default()).await;
        let api = ApiAuthenticator::new(run.authenticator());
        let here = mcp_ctx();
        let grant = OAuthGrantId::new(Ulid::new());
        let user = |team: TeamId| Selected::User {
            user: owner,
            team: Some(team),
            email: None,
        };

        let admitted = api
            .authenticate_granted_mcp(granted(user(team), grant), &here)
            .await
            .unwrap();
        let principal = &admitted.principal;
        assert_eq!(
            (principal.key, principal.user, principal.team),
            (None, Some(owner), team)
        );
        assert_eq!(principal.scopes, BTreeSet::from([KeyScope::Mcp]));
        assert_eq!(principal.via, AuthMethod::GatewayOAuth { grant });

        // A team the user is not a member of is not served from the grant's record alone.
        assert_eq!(
            api.authenticate_granted_mcp(granted(user(TeamId::new(Ulid::new())), grant), &here)
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated)
        );

        // A disabled user is refused on the next request.
        sqlx::query!(
            "UPDATE users SET status = 'disabled' WHERE id = $1",
            to_uuid(owner.ulid())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            api.authenticate_granted_mcp(granted(user(team), grant), &here)
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        run.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_bridge_envelope_alone_serves_a_user_of_one_team_and_refuses_a_user_of_several() {
    bounded(async {
        let fx = fixture("api_auth_envelope_team").await;
        let run = start(&fx, "api_auth_envelope_team", AuthConfig::default()).await;
        let api = ApiAuthenticator::new(run.authenticator());
        let here = mcp_ctx();
        let by_envelope = |user: UserId| GrantedMcp {
            selection: Selection {
                method: AuthMethod::BridgeEnvelope {
                    server: McpServerId::new(Ulid::new()),
                },
                entity: Selected::User {
                    user,
                    team: None,
                    email: None,
                },
                scopes: BTreeSet::from([KeyScope::Mcp]),
                scope_org: None,
            },
            client_id: None,
            upstream_credential: None,
            consumed: HashSet::new(),
        };
        let second = fx.h.team(fx.org, "second").await;
        let dave = fx.h.user("dave@example.test", None).await;
        fx.h.member(dave, fx.org, Some(fx.team), Role::Member).await;
        fx.h.member(dave, fx.org, Some(second), Role::Member).await;

        // The envelope names no team, so the user's only team is the one it is served for.
        let sole = api
            .authenticate_granted_mcp(by_envelope(fx.owner), &here)
            .await
            .unwrap();
        assert_eq!(
            (sole.principal.user, sole.principal.team),
            (Some(fx.owner), fx.team)
        );
        // A user of several teams is not guessed at: the envelope alone is refused and a gateway
        // credential has to accompany it.
        assert_eq!(
            api.authenticate_granted_mcp(by_envelope(dave), &here)
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        run.stop().await;
    })
    .await;
}

#[tokio::test]
async fn authenticate_mcp_carries_the_upstream_credential_and_the_consumed_headers() {
    bounded(async {
        let fx = fixture("api_auth_mcp_carry").await;
        let (_, secret) = scoped_key(&fx, "mcp", &[KeyScope::Mcp]).await;
        let run = start(&fx, "api_auth_mcp_carry", AuthConfig::default()).await;
        let api = ApiAuthenticator::new(run.authenticator());
        let token = secret.expose().to_owned();
        let upstream = "upstream-token";
        let headers = header_map(&[
            ("x-litellm-api-key", token.as_str()),
            ("authorization", &format!("Bearer {upstream}")),
        ]);
        let read = credentials_for(&headers, CredentialMode::OAuthDelegate).unwrap();

        let authenticated = api.authenticate_mcp(&read, &mcp_ctx()).await.unwrap();
        assert_eq!(
            authenticated
                .upstream_credential
                .as_ref()
                .map(SecretValue::expose),
            Some(upstream)
        );
        assert_eq!(authenticated.consumed, read.consumed);
        assert_eq!(
            api.authenticate_mcp(
                &ApiCredentials {
                    gateway: None,
                    upstream: None,
                    consumed: HashSet::new()
                },
                &mcp_ctx()
            )
            .await
            .map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        run.stop().await;
    })
    .await;
}

#[test]
fn standard_mode_credentials_for_equals_legacy_credentials() {
    let read = |pairs: &[(&str, &str)]| {
        credentials_for(&header_map(pairs), CredentialMode::Standard)
            .map(|r| (r.gateway, r.upstream))
    };
    let token = SecretValue::new("sk-token");
    assert_eq!(read(&[]), Ok((None, None)));
    assert_eq!(
        read(&[("authorization", "Bearer sk-token")]),
        Ok((Some(Credentials::Bearer(token.clone())), None))
    );
    assert_eq!(
        read(&[("x-api-key", "sk-token")]),
        Ok((Some(Credentials::XApiKey(token.clone())), None))
    );
    assert_eq!(
        read(&[("x-litellm-api-key", "sk-token")]),
        Ok((Some(Credentials::XLitellmApiKey(token.clone())), None))
    );
    assert_eq!(
        read(&[("x-goog-api-key", "sk-token")]),
        Ok((Some(Credentials::XGoogApiKey(token.clone())), None))
    );
    assert_eq!(
        read(&[
            ("x-litellm-api-key", "sk-token"),
            ("authorization", "bearer sk-token"),
            ("x-api-key", "sk-token"),
        ]),
        Ok((Some(Credentials::Bearer(token)), None))
    );
    for malformed in [
        ("authorization", "Basic c2stdG9rZW4="),
        ("authorization", "Bearer "),
        ("x-api-key", "  "),
    ] {
        assert_eq!(read(&[malformed]), Err(AuthError::Unauthenticated));
    }
}

#[test]
fn standard_mode_still_rejects_conflicting_key_headers() {
    for pair in [
        [("authorization", "Bearer one"), ("x-api-key", "two")],
        [("x-api-key", "one"), ("x-litellm-api-key", "two")],
        [("authorization", "Bearer one"), ("x-goog-api-key", "two")],
    ] {
        assert_eq!(
            credentials_for(&header_map(&pair), CredentialMode::Standard).map(|_| ()),
            Err(AuthError::Unauthenticated),
            "{pair:?}"
        );
    }
}

#[test]
fn oauth_delegate_returns_gateway_key_and_upstream_authorization_separately() {
    let headers = header_map(&[
        ("x-litellm-api-key", "sk-gateway"),
        ("authorization", "Bearer upstream-token"),
    ]);
    let read = credentials_for(&headers, CredentialMode::OAuthDelegate).unwrap();
    assert_eq!(
        read.gateway,
        Some(Credentials::XLitellmApiKey(SecretValue::new("sk-gateway")))
    );
    assert_eq!(
        read.upstream.as_ref().map(SecretValue::expose),
        Some("upstream-token")
    );

    let mirrored = header_map(&[
        ("x-litellm-api-key", "sk-gateway"),
        ("x-api-key", "sk-gateway"),
        ("authorization", "Bearer upstream-token"),
    ]);
    assert!(credentials_for(&mirrored, CredentialMode::OAuthDelegate).is_ok());
    for conflicting in [
        header_map(&[
            ("x-litellm-api-key", "sk-gateway"),
            ("x-api-key", "sk-other"),
            ("authorization", "Bearer upstream-token"),
        ]),
        header_map(&[
            ("x-litellm-api-key", "sk-gateway"),
            ("authorization", "Basic dXNlcjpwdw=="),
        ]),
    ] {
        assert_eq!(
            credentials_for(&conflicting, CredentialMode::OAuthDelegate).map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
    }
}

#[test]
fn oauth_delegate_without_litellm_key_never_treats_authorization_as_upstream() {
    let read = credentials_for(
        &header_map(&[("authorization", "Bearer sk-gateway")]),
        CredentialMode::OAuthDelegate,
    )
    .unwrap();
    assert_eq!(
        read.gateway,
        Some(Credentials::Bearer(SecretValue::new("sk-gateway")))
    );
    assert_eq!(read.upstream, None);
}

#[test]
fn consumed_lists_every_gateway_credential_header_in_both_modes() {
    let all = header_map(&[
        ("authorization", "Bearer sk-token"),
        ("x-api-key", "sk-token"),
        ("x-litellm-api-key", "sk-token"),
        ("x-goog-api-key", "sk-token"),
    ]);
    let standard = credentials_for(&all, CredentialMode::Standard).unwrap();
    assert_eq!(
        names(&standard),
        [
            "authorization",
            "cookie",
            "x-api-key",
            "x-goog-api-key",
            "x-litellm-api-key"
        ]
    );
    let only_bearer = credentials_for(
        &header_map(&[("authorization", "Bearer sk-token")]),
        CredentialMode::Standard,
    )
    .unwrap();
    assert_eq!(names(&only_bearer), ["authorization", "cookie"]);

    let delegate = credentials_for(
        &header_map(&[
            ("x-litellm-api-key", "sk-gateway"),
            ("authorization", "Bearer upstream"),
        ]),
        CredentialMode::OAuthDelegate,
    )
    .unwrap();
    assert_eq!(names(&delegate), ["x-litellm-api-key"]);
    let delegate_bearer = credentials_for(
        &header_map(&[("authorization", "Bearer sk-gateway")]),
        CredentialMode::OAuthDelegate,
    )
    .unwrap();
    assert_eq!(names(&delegate_bearer), ["authorization"]);
}

struct SystemBearer {
    key: ApiKeyId,
}

impl BearerAuthentication for SystemBearer {
    fn recognizes(&self, _: &Credentials) -> bool {
        true
    }

    async fn select(&self, _: &Credentials) -> Result<Selection, AuthError> {
        Ok(Selection::inference(
            AuthMethod::System,
            Selected::Key(self.key),
        ))
    }
}

#[tokio::test]
async fn a_system_method_selected_from_outside_is_unauthenticated_on_every_surface() {
    bounded(async {
        let fx = fixture("api_auth_system_method").await;
        let issued = fx.issue("k-1").await;
        let run = start(&fx, "api_auth_system_method", AuthConfig::default()).await;
        let plain = ApiAuthenticator::new(run.authenticator());
        let creds = Credentials::Bearer(issued.secret.clone());
        let control = plain
            .authenticate_inference(Some(&creds), &ctx([203, 0, 113, 9]))
            .await
            .unwrap();
        assert_eq!(control.via, AuthMethod::VirtualKey);
        let api = ApiAuthenticator::new(run.authenticator())
            .with_bearer(SystemBearer { key: issued.key });
        let creds = bearer("an-opaque-token");
        assert_eq!(
            api.authenticate_inference(Some(&creds), &ctx([203, 0, 113, 9]))
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        assert_eq!(
            api.authenticate_admin(Some(&creds), &ctx([203, 0, 113, 9]))
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        run.stop().await;
    })
    .await;
}

#[test]
fn auth_method_system_appears_only_where_the_gateway_builds_or_matches_it() {
    let root = litellm_test_suite::workspace_root();
    let allowed = [
        "crates/domain/src/authz.rs",
        "crates/app/src/auth/mod.rs",
        "crates/app/src/mcp/authz.rs",
        "crates/app/src/mcp/server_credentials.rs",
    ];
    let mut stack = vec![root.join("crates")];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                let source = std::fs::read_to_string(&path).unwrap();
                let relative = path
                    .strip_prefix(&root)
                    .unwrap()
                    .to_string_lossy()
                    .into_owned();
                assert!(
                    !source.contains("AuthMethod::System") || allowed.contains(&relative.as_str()),
                    "{relative}"
                );
            }
        }
    }
}

#[tokio::test]
async fn refused_gateway_credentials_count_against_the_source_ip_like_refused_keys() {
    use crate::app::oauth::admission::{admission, gateway, issue, mcp, seal};
    use crate::app::oauth::support::rig;
    use litellm_app::mcp::session::admit_behind_throttle;
    use litellm_domain::ids::McpServerId;
    use litellm_domain::mcp::session::RouteScope;

    bounded(async {
        let fx = fixture("api_auth_gateway_credential_throttle").await;
        let run = start(
            &fx,
            "api_auth_gateway_credential_throttle",
            AuthConfig::default(),
        )
        .await;
        let api = ApiAuthenticator::new(run.authenticator());
        let oauth = rig();
        let gate = admission(&oauth);
        let route = RouteScope::Aggregate;
        let revoked = issue(&oauth, None, mcp(), &route).await;
        assert!(
            oauth
                .grants
                .revoke_family(revoked.tokens.grant)
                .await
                .unwrap()
        );
        let (_, refresh_envelope) = seal(
            &oauth,
            McpServerId::new(Ulid::new()),
            "someone",
            Duration::from_secs(600),
        );
        let refused = [
            gateway(&revoked.tokens.access_token),
            gateway(&refresh_envelope),
        ];
        let attacker = ctx([203, 0, 113, 9]);
        for n in 1..=AuthConfig::default().fail_threshold {
            let creds = &refused[usize::try_from(n).unwrap() % refused.len()];
            assert_eq!(
                admit_behind_throttle(&api, &gate, creds, &attacker, &route)
                    .await
                    .unwrap_err(),
                AuthError::Unauthenticated,
                "refusal {n}"
            );
        }
        let live = issue(&oauth, None, mcp(), &route).await;
        let throttled = admit_behind_throttle(
            &api,
            &gate,
            &gateway(&live.tokens.access_token),
            &attacker,
            &route,
        )
        .await;
        assert!(
            matches!(throttled, Err(AuthError::Throttled { .. })),
            "{throttled:?}"
        );
        let key_guess = Credentials::Bearer(random_key());
        assert!(
            matches!(
                api.authenticate_inference(Some(&key_guess), &attacker)
                    .await,
                Err(AuthError::Throttled { .. })
            ),
            "the refusals and refused keys share the IP's counter"
        );
        // Another client behind the same proxy is still served.
        let neighbour = admit_behind_throttle(
            &api,
            &gate,
            &gateway(&live.tokens.access_token),
            &ctx([203, 0, 113, 10]),
            &route,
        )
        .await
        .unwrap();
        assert!(neighbour.granted.is_some());
        run.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_bridge_envelope_made_for_a_team_serves_that_team_until_the_membership_ends() {
    bounded(async {
        let fx = fixture("api_auth_envelope_chosen_team").await;
        let run = start(&fx, "api_auth_envelope_chosen_team", AuthConfig::default()).await;
        let api = ApiAuthenticator::new(run.authenticator());
        let here = mcp_ctx();
        let for_team = |user: UserId, team: TeamId| GrantedMcp {
            selection: Selection {
                method: AuthMethod::BridgeEnvelope {
                    server: McpServerId::new(Ulid::new()),
                },
                entity: Selected::User {
                    user,
                    team: Some(team),
                    email: None,
                },
                scopes: BTreeSet::from([KeyScope::Mcp]),
                scope_org: None,
            },
            client_id: None,
            upstream_credential: None,
            consumed: HashSet::new(),
        };
        let second = fx.h.team(fx.org, "second").await;
        let dave = fx.h.user("dave@example.test", None).await;
        fx.h.member(dave, fx.org, Some(fx.team), Role::Member).await;
        fx.h.member(dave, fx.org, Some(second), Role::Member).await;

        // The team the envelope was made for serves, though the user has two.
        let served = api
            .authenticate_granted_mcp(for_team(dave, second), &here)
            .await
            .unwrap();
        assert_eq!(
            (served.principal.user, served.principal.team),
            (Some(dave), second)
        );
        // A team the user never belonged to is refused.
        assert_eq!(
            api.authenticate_granted_mcp(for_team(dave, TeamId::new(Ulid::new())), &here)
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        // Once the membership ends the same envelope is refused on the next request.
        sqlx::query!(
            "DELETE FROM memberships WHERE user_id = $1 AND team_id = $2",
            to_uuid(dave.ulid()),
            to_uuid(second.ulid())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            api.authenticate_granted_mcp(for_team(dave, second), &here)
                .await
                .map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        run.stop().await;
    })
    .await;
}
