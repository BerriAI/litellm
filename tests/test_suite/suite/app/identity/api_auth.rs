//! The single API authentication entry (plan Tasks 9′ and 24, D3, R-7, R-8, design §8.21.8): the
//! virtual-key path counts the request context's client IP; the custom auth webhook and the
//! oauth2-proxy identity headers only ever select an existing entity, whose rows alone decide
//! what it may do. The webhook peer is a real local HTTP server speaking the signed protocol.

use std::collections::{BTreeMap, BTreeSet};
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::join_all;
use jiff::SignedDuration;
use litellm_api_http::client_ip::{TrustedProxies, request_context};
use litellm_app::UlidGen;
use litellm_app::admin::keys::OwnerRef;
use litellm_app::auth::{AuthConfig, AuthError, Credentials, Principal, RequestContext};
use litellm_app::identity::api_auth::{ApiAuthentication, ApiAuthenticator, IdentityAuth};
use litellm_app::identity::directory::IdentityDirectory;
use litellm_domain::authz::{
    Action, AdminResource, AuthMethod, Caller, Decision, DenyReason, KeyScope, Role, RoleGrant,
    RoleScope, Target, authorize,
};
use litellm_domain::identity::AuthSettings;
use litellm_domain::identity::mapping::RoleSync;
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::ids::{
    ApiKeyId, EventId, IdentityProviderId, ServiceAccountId, TeamId, UserId,
};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_identity::HttpWebhookClient;
use litellm_infra_postgres::identity::PgIdentityRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_redis::RedisLimiter;
use litellm_ports::identity::{
    DirectoryRows, IdentityRepo, NewProvider, ProviderDraft, ProviderMode,
};
use litellm_ports::tenancy::{Actor, AuditActorKind, AuditEntry, NewServiceAccount};
use litellm_test_suite::webhook_peer::{Reply, WebhookPeer};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use ulid::Ulid;

use crate::app::auth::{CountingRepo, Running, random_key, start};
use crate::app::keys::{Fx, TestClock, body, fixture, request};
use crate::infra_identity::webhook::{
    Redirected, SECRET, StaticSecrets, loopback_policy, provider_row,
};
use crate::support::bounded;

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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
