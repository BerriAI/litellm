//! A managed agent identity on the data plane's authentication chain (design §8.23.7): a token
//! whose application is bound to an agent acts as that agent in its owner's organization; every
//! other token is the inner chain's.
//!
//! D2 exception: the JWT verification is a typed stand-in that returns the claims of the token it
//! is given. The signature, audience, expiry and key-id rules are covered by
//! `app::agents::identity` against a scripted JWKS server; these cases cover the chain around it.

use std::collections::{BTreeMap, BTreeSet};
use std::net::IpAddr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use jiff::Timestamp;
use litellm_app::agents::identity::{ManagedIdentityVerifier, TrustedProviders};
use litellm_app::agents::managed_auth::ManagedAuth;
use litellm_app::auth::{
    ApiCredentials, AuthError, Credentials, Principal, RequestContext,
};
use litellm_app::identity::api_auth::{ApiAuthentication, McpAuthenticated};
use litellm_app::identity::directory::LoadedProvider;
use litellm_domain::authz::{KeyScope, Role};
use litellm_domain::identity::jwt::JwtRejection;
use litellm_domain::identity::mapping::RoleSync;
use litellm_domain::identity::provider::{
    JwtClaimMap, JwtConfig, ProviderConfig, ProviderKind, ProviderMode, Unregistered,
};
use litellm_domain::ids::{AgentId, IdentityProviderId, OrgId};
use litellm_domain::platform::agent::identity::IdentityBinding;
use litellm_domain::platform::agent::record::ExecutionMode;
use litellm_ports::agent_identity::{AgentIdentityError, AgentIdentityRepo, ManagedAgentRow};
use litellm_ports::identity::{JwksSource, ProviderRow, UnverifiedJwt, VerifiedJwt};
use litellm_ports::tenancy::Actor;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::Rig;
use crate::support::bounded;

const ISSUER: &str = "https://login.example.test/tenant-1/v2.0";
const AUDIENCE: &str = "gateway-api";
const TENANT: &str = "tenant-1";
const CLIENT: &str = "client-1";
const SP: &str = "sp-oid-1";

struct Providers(Option<OrgId>, Vec<Arc<LoadedProvider>>);

impl TrustedProviders for Providers {
    fn of(&self, owner: Option<OrgId>) -> Vec<Arc<LoadedProvider>> {
        if owner == self.0 {
            self.1.clone()
        } else {
            Vec::new()
        }
    }
}

/// Hands back the claims of the token it is given.
struct Claims;

impl JwksSource for Claims {
    fn peek(&self, token: &SecretValue) -> Option<UnverifiedJwt> {
        let claims = litellm_util::jws::unverified_payload(token.expose())?;
        Some(UnverifiedJwt {
            issuer: claims.get("iss")?.as_str()?.to_owned(),
            audiences: vec![claims.get("aud")?.as_str()?.to_owned()],
        })
    }

    async fn verify_jwt(
        &self,
        p: &ProviderRow,
        _: &JwtConfig,
        token: &SecretValue,
        _: Timestamp,
    ) -> Result<VerifiedJwt, JwtRejection> {
        let claims =
            litellm_util::jws::unverified_payload(token.expose()).ok_or(JwtRejection::Malformed)?;
        Ok(VerifiedJwt {
            provider: p.id,
            subject: SP.to_owned(),
            claims,
            expires_at: Timestamp::MAX,
        })
    }
}

struct Repo {
    row: Mutex<ManagedAgentRow>,
}

/// The repository the verifier owns while the test keeps its own handle on the same state.
struct SharedRepo(Arc<Repo>);

impl std::ops::Deref for SharedRepo {
    type Target = Repo;

    fn deref(&self) -> &Repo {
        &self.0
    }
}

impl AgentIdentityRepo for SharedRepo {
    async fn agent(&self, _: AgentId) -> Result<Option<ManagedAgentRow>, AgentIdentityError> {
        Ok(Some(self.row.lock().unwrap().clone()))
    }

    async fn agent_of_application(
        &self,
        issuer: &str,
        tenant: &str,
        client: &str,
    ) -> Result<Option<AgentId>, AgentIdentityError> {
        Ok((issuer == ISSUER && tenant == TENANT && client == CLIENT)
            .then(|| self.row.lock().unwrap().id))
    }

    async fn verified_subject(
        &self,
        _: &str,
        _: &str,
        _: &str,
    ) -> Result<bool, AgentIdentityError> {
        Ok(false)
    }

    async fn touch_authenticated(&self, _: AgentId, _: i64) -> Result<(), AgentIdentityError> {
        Ok(())
    }
}

#[derive(Default)]
struct Inner {
    inference: AtomicU32,
    admin: AtomicU32,
    mcp: AtomicU32,
}

impl ApiAuthentication for Inner {
    async fn authenticate_inference(
        &self,
        _: Option<&Credentials>,
        _: &RequestContext,
    ) -> Result<Arc<Principal>, AuthError> {
        self.inference.fetch_add(1, Ordering::SeqCst);
        Err(AuthError::Unauthenticated)
    }

    async fn authenticate_admin(
        &self,
        _: Option<&Credentials>,
        _: &RequestContext,
    ) -> Result<Actor, AuthError> {
        self.admin.fetch_add(1, Ordering::SeqCst);
        Err(AuthError::Unauthenticated)
    }

    async fn authenticate_mcp(
        &self,
        _: &ApiCredentials,
        _: &RequestContext,
    ) -> Result<McpAuthenticated, AuthError> {
        self.mcp.fetch_add(1, Ordering::SeqCst);
        Err(AuthError::Unauthenticated)
    }
}

fn token(claims: Value) -> Credentials {
    let part = |value: &Value| URL_SAFE_NO_PAD.encode(value.to_string());
    Credentials::Bearer(SecretValue::new(format!(
        "{}.{}.sig",
        part(&json!({"alg": "RS256", "kid": "k"})),
        part(&claims)
    )))
}

fn claims(client: &str) -> Value {
    json!({
        "iss": ISSUER, "aud": AUDIENCE, "tid": TENANT, "azp": client, "oid": SP, "sub": SP,
        "roles": ["Agent.Invoke"], "exp": 4_102_444_800_i64,
    })
}

fn ctx(route: &str) -> RequestContext {
    RequestContext {
        peer: IpAddr::from([10, 0, 0, 2]),
        client_ip: IpAddr::from([10, 0, 0, 9]),
        method: "POST".to_owned(),
        route: route.to_owned(),
        trusted_peer: false,
        identity_headers: BTreeMap::new(),
        webhook_headers: BTreeMap::new(),
    }
}

fn provider(owner: Option<OrgId>) -> Arc<LoadedProvider> {
    Arc::new(LoadedProvider {
        row: ProviderRow {
            id: IdentityProviderId::new(Ulid::new()),
            owner_org: owner,
            name: "entra".to_owned(),
            kind: ProviderKind::Jwt,
            enabled: true,
            mode: ProviderMode::Active,
            config: json!({}),
            credential_id: None,
            aux_credential_id: None,
            max_role: Role::Member,
            role_sync: RoleSync::Sync,
            jit_enabled: false,
            created_by_role: None,
            version: 1,
        },
        config: ProviderConfig::Jwt(JwtConfig {
            issuer: ISSUER.to_owned(),
            audience: AUDIENCE.to_owned(),
            jwks_uri: Url::parse("https://login.example.test/keys").unwrap(),
            tenant_claim: None,
            claim_map: JwtClaimMap::default(),
            max_token_lifetime_s: u32::MAX,
            unregistered_behavior: Unregistered::Reject,
            user_id_upsert: false,
            allow_admin_scopes: false,
            userinfo: None,
        }),
        mappings: Vec::new(),
    })
}

fn row(owner: Option<OrgId>) -> ManagedAgentRow {
    ManagedAgentRow {
        id: AgentId::new(Ulid::new()),
        owner,
        enabled: true,
        mode: ExecutionMode::Autonomous,
        identity_managed: true,
        binding: Some(IdentityBinding {
            active: true,
            issuer: ISSUER.to_owned(),
            tenant_id: TENANT.to_owned(),
            client_id: CLIENT.to_owned(),
            service_principal_id: Some(SP.to_owned()),
            required_roles: BTreeSet::from(["Agent.Invoke".to_owned()]),
            required_scopes: BTreeSet::new(),
            revision: 1,
        }),
    }
}

struct Chain {
    rig: Rig,
    org: OrgId,
    auth: ManagedAuth<Arc<Inner>, Providers, Claims, SharedRepo>,
    inner: Arc<Inner>,
    repo: Arc<Repo>,
}

async fn chain(case: &str, global: bool) -> Chain {
    let rig = Rig::open(case, Setup::default()).await;
    let org = rig.org();
    crate::app::subcall::mark_system(&rig, org).await;
    rig.bump_org(org).await;
    let mut rig = rig;
    rig.publish().await;
    let owner = (!global).then_some(org);
    let repo = Arc::new(Repo {
        row: Mutex::new(row(owner)),
    });
    let inner = Arc::new(Inner::default());
    let verifier = ManagedIdentityVerifier::new(
        Providers(owner, vec![provider(owner)]),
        Claims,
        SharedRepo(Arc::clone(&repo)),
    );
    let auth = ManagedAuth::new(
        Arc::clone(&inner),
        Arc::new(verifier),
        rig.svc.snapshot.clone(),
    );
    Chain {
        rig,
        org,
        auth,
        inner,
        repo,
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_managed_token_acts_as_its_agent_in_its_owners_organization() {
    bounded(async {
        let c = chain("managed_ok", false).await;
        let principal = c
            .auth
            .authenticate_inference(Some(&token(claims(CLIENT))), &ctx("/v1/chat/completions"))
            .await
            .unwrap();
        assert_eq!(principal.agent, Some(c.repo.row.lock().unwrap().id));
        assert_eq!(principal.org, c.org);
        assert_eq!(principal.scopes, BTreeSet::from([KeyScope::Inference]));
        assert_eq!(c.inner.inference.load(Ordering::SeqCst), 0);
        let mcp = c
            .auth
            .authenticate_mcp(
                &ApiCredentials {
                    gateway: Some(token(claims(CLIENT))),
                    upstream: None,
                    consumed: Default::default(),
                },
                &ctx("/mcp"),
            )
            .await
            .unwrap();
        assert_eq!(mcp.principal.scopes, BTreeSet::from([KeyScope::Mcp]));
        assert_eq!(mcp.principal.agent, principal.agent);
        c.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_managed_token_never_reaches_another_route_or_the_management_api() {
    bounded(async {
        let c = chain("managed_routes", false).await;
        let creds = token(claims(CLIENT));
        for route in ["/admin/v1/keys", "/v1/harness/sessions", "/v1/files"] {
            assert_eq!(
                c.auth
                    .authenticate_inference(Some(&creds), &ctx(route))
                    .await
                    .unwrap_err(),
                AuthError::Unauthenticated,
                "{route}"
            );
        }
        assert_eq!(
            c.auth
                .authenticate_admin(Some(&creds), &ctx("/admin/v1/keys"))
                .await
                .unwrap_err(),
            AuthError::Unauthenticated
        );
        assert_eq!(c.inner.admin.load(Ordering::SeqCst), 0, "never handed on");
        assert_eq!(c.inner.inference.load(Ordering::SeqCst), 0);
        c.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_unbound_disabled_stale_or_global_identity_is_401() {
    bounded(async {
        let c = chain("managed_refused", false).await;
        // A token of an application no agent is bound to is the inner chain's.
        let other = token(claims("another-client"));
        c.auth
            .authenticate_inference(Some(&other), &ctx("/v1/chat/completions"))
            .await
            .unwrap_err();
        assert_eq!(c.inner.inference.load(Ordering::SeqCst), 1);

        let creds = token(claims(CLIENT));
        let attempt = || async {
            c.auth
                .authenticate_inference(Some(&creds), &ctx("/v1/chat/completions"))
                .await
        };
        {
            let mut row = c.repo.row.lock().unwrap();
            row.enabled = false;
        }
        assert_eq!(attempt().await.unwrap_err(), AuthError::Unauthenticated);
        {
            let mut row = c.repo.row.lock().unwrap();
            row.enabled = true;
            row.binding.as_mut().unwrap().active = false;
        }
        assert_eq!(attempt().await.unwrap_err(), AuthError::Unauthenticated);
        {
            let mut row = c.repo.row.lock().unwrap();
            row.binding.as_mut().unwrap().active = true;
            row.binding.as_mut().unwrap().required_roles =
                BTreeSet::from(["Role.Missing".to_owned()]);
        }
        assert_eq!(attempt().await.unwrap_err(), AuthError::Unauthenticated);
        assert_eq!(
            c.inner.inference.load(Ordering::SeqCst),
            1,
            "a bound application is never handed on"
        );
        c.rig.close().await;

        let global = chain("managed_global", true).await;
        assert_eq!(
            global
                .auth
                .authenticate_inference(Some(&creds), &ctx("/v1/chat/completions"))
                .await
                .unwrap_err(),
            AuthError::Unauthenticated,
            "a gateway-wide agent has no organization to act in"
        );
        global.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_agent_keys_principal_carries_its_agent_and_an_ordinary_keys_does_not() {
    bounded(async {
        let rig = Rig::open("agent_key_principal", Setup::default()).await;
        let agent = Ulid::new();
        sqlx::query!(
            "INSERT INTO agents (id, owner_org, name, card, card_version, backend_kind, backend_url)
             VALUES ($1, $2, 'keyed', '{}'::jsonb, '1.0', 'a2a', 'https://agent.example.test')",
            litellm_infra_postgres::ids::to_uuid(agent),
            litellm_infra_postgres::ids::to_uuid(rig.org().ulid()),
        )
        .execute(rig.pg())
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE api_keys SET agent_id = $2 WHERE id = $1",
            litellm_infra_postgres::ids::to_uuid(rig.stack.key.key.ulid()),
            litellm_infra_postgres::ids::to_uuid(agent),
        )
        .execute(rig.pg())
        .await
        .unwrap();
        let keyed = crate::app::responses::principal(&rig, &rig.stack.key.secret).await;
        assert_eq!(keyed.agent, Some(AgentId::new(agent)));
        let member = crate::app::responses::member_key(&rig, "member@example.test").await;
        let ordinary = crate::app::responses::principal(&rig, &member).await;
        assert_eq!(ordinary.agent, None);
        assert_ne!(ordinary.key, keyed.key);
        rig.close().await;
    })
    .await;
}
