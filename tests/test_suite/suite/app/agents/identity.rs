//! Managed agent identities (design §8.23.7): a token is verified by the shared JWT verification
//! against the issuers the agent's owner scope trusts, then its claims are judged against the
//! agent's binding. JWKS are served by a local scripted provider; a live Entra run is debt in the
//! live acceptance register.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ipnet::IpNet;
use jiff::Timestamp;
use litellm_app::UlidGen;
use litellm_app::admin::failure::AdminFailure;
use litellm_app::agents::identity::{
    AgentIdentityAdmin, ManagedIdentityError, ManagedIdentityVerifier, TrustedProviders,
};
use litellm_app::identity::directory::LoadedProvider;
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::identity::jwt::JwtRejection;
use litellm_domain::identity::mapping::RoleSync;
use litellm_domain::identity::provider::{
    JwtClaimMap, JwtConfig, ProviderConfig, ProviderKind, ProviderMode, Unregistered,
};
use litellm_domain::ids::{AgentId, IdentityProviderId, OrgId, TeamId, UserId};
use litellm_domain::platform::agent::identity::{AgentSubject, IdentityBinding, IdentityDenied};
use litellm_domain::platform::agent::record::ExecutionMode;
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_identity::{JwtSettings, JwtVerifier};
use litellm_ports::agent_identity::{
    AgentIdentityAdminRepo, AgentIdentityError, AgentIdentityRepo, BindingDraft, BindingWriteError,
    ManagedAgentRow,
};
use litellm_ports::identity::ProviderRow;
use litellm_ports::tenancy::{Actor, AuditEntry};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use crate::support::bounded;
use crate::support::fake_idp::{FakeClient, FakeIdp, Mint, now_s};

const AUDIENCE: &str = "gateway-api";
const TENANT: &str = "tenant-1";
const CLIENT: &str = "client-1";
const SERVICE_PRINCIPAL: &str = "sp-oid-1";
const HUMAN: &str = "human-oid-1";

struct Providers(BTreeMap<Option<OrgId>, Vec<Arc<LoadedProvider>>>);

impl TrustedProviders for Providers {
    fn of(&self, owner: Option<OrgId>) -> Vec<Arc<LoadedProvider>> {
        self.0.get(&owner).cloned().unwrap_or_default()
    }
}

struct Repo {
    /// What each read of the agent answers, the last one repeating.
    reads: Mutex<Vec<ManagedAgentRow>>,
    subjects: BTreeSet<String>,
    touched: Mutex<u32>,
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
        let mut reads = self.reads.lock().unwrap();
        let row = if reads.len() > 1 {
            reads.remove(0)
        } else {
            reads[0].clone()
        };
        Ok(Some(row))
    }

    async fn agent_of_application(
        &self,
        _: &str,
        _: &str,
        _: &str,
    ) -> Result<Option<AgentId>, AgentIdentityError> {
        Ok(self.reads.lock().unwrap().first().map(|row| row.id))
    }

    async fn verified_subject(
        &self,
        _: &str,
        _: &str,
        oid: &str,
    ) -> Result<bool, AgentIdentityError> {
        Ok(self.subjects.contains(oid))
    }

    async fn touch_authenticated(&self, _: AgentId, _: i64) -> Result<(), AgentIdentityError> {
        *self.touched.lock().unwrap() += 1;
        Ok(())
    }
}

fn loopback() -> UrlPolicy {
    UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse::<IpNet>().unwrap()])
}

fn provider(idp: &FakeIdp, owner: Option<OrgId>) -> Arc<LoadedProvider> {
    let cfg = JwtConfig {
        issuer: idp.issuer().to_string(),
        audience: AUDIENCE.to_owned(),
        jwks_uri: Url::parse(&format!("{}/jwks", idp.issuer())).unwrap(),
        tenant_claim: None,
        claim_map: JwtClaimMap::default(),
        max_token_lifetime_s: 86_400,
        unregistered_behavior: Unregistered::Reject,
        user_id_upsert: false,
        allow_admin_scopes: false,
        userinfo: None,
    };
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
            jwks_refreshed_at: None,
        },
        config: ProviderConfig::Jwt(cfg),
        mappings: Vec::new(),
    })
}

fn row(owner: Option<OrgId>, issuer: &str, mode: ExecutionMode, revision: i64) -> ManagedAgentRow {
    ManagedAgentRow {
        id: AgentId::new(Ulid::new()),
        owner,
        owner_team: None,
        owner_user: None,
        enabled: true,
        mode,
        identity_managed: true,
        binding: Some(IdentityBinding {
            active: true,
            issuer: issuer.to_owned(),
            tenant_id: TENANT.to_owned(),
            client_id: CLIENT.to_owned(),
            service_principal_id: Some(SERVICE_PRINCIPAL.to_owned()),
            required_roles: BTreeSet::from(["Agent.Invoke".to_owned()]),
            required_scopes: BTreeSet::from(["user_impersonation".to_owned()]),
            revision,
        }),
    }
}

struct Env {
    idp: FakeIdp,
    verifier: ManagedIdentityVerifier<Providers, JwtVerifier, SharedRepo>,
    repo: Arc<Repo>,
    agent: AgentId,
}

async fn idp() -> FakeIdp {
    FakeIdp::start(FakeClient {
        client_id: "unused".to_owned(),
        secret: None,
        redirect_uri: Url::parse("https://gw.example.test/cb").unwrap(),
        require_pkce: false,
    })
    .await
    .unwrap()
}

/// An agent of `owner` whose scope trusts `trusted` (a map from owner to the providers of the
/// identity provider `idp`), reading `reads` in turn.
async fn env(
    owner: Option<OrgId>,
    mode: ExecutionMode,
    scopes: impl FnOnce(&FakeIdp) -> BTreeMap<Option<OrgId>, Vec<Arc<LoadedProvider>>>,
    reads: impl FnOnce(&str) -> Vec<ManagedAgentRow>,
    subjects: &[&str],
) -> Env {
    let idp = idp().await;
    let issuer = idp.issuer().to_string();
    let mut rows = reads(&issuer);
    for r in &mut rows {
        r.owner = owner;
        r.mode = mode;
    }
    let agent = rows[0].id;
    for r in &mut rows {
        r.id = agent;
    }
    let repo = Arc::new(Repo {
        reads: Mutex::new(rows),
        subjects: subjects.iter().map(|s| (*s).to_owned()).collect(),
        touched: Mutex::new(0),
    });
    let jwt = JwtVerifier::with_settings(
        HttpClients::new(HttpConfig::default()).unwrap(),
        JwtSettings {
            platform_policy: loopback(),
            request_timeout: Duration::from_secs(5),
            ..JwtSettings::default()
        },
    );
    let providers = Providers(scopes(&idp));
    Env {
        verifier: ManagedIdentityVerifier::new(providers, jwt, SharedRepo(Arc::clone(&repo))),
        idp,
        repo,
        agent,
    }
}

fn claims(env: &Env, extra: Value) -> Value {
    let now = now_s();
    let mut base = json!({
        "iss": env.idp.issuer().to_string(), "aud": AUDIENCE, "sub": SERVICE_PRINCIPAL,
        "iat": now, "exp": now + 3600, "tid": TENANT, "azp": CLIENT, "oid": SERVICE_PRINCIPAL,
        "roles": ["Agent.Invoke"],
    });
    for (key, value) in extra.as_object().unwrap() {
        if value.is_null() {
            base.as_object_mut().unwrap().remove(key);
        } else {
            base[key] = value.clone();
        }
    }
    base
}

fn token(env: &Env, claims: Value, mint: &Mint) -> SecretValue {
    SecretValue::new(env.idp.mint_jwt(claims, mint))
}

fn now() -> Timestamp {
    Timestamp::from_second(now_s()).unwrap()
}

fn platform(idp: &FakeIdp) -> BTreeMap<Option<OrgId>, Vec<Arc<LoadedProvider>>> {
    BTreeMap::from([(None, vec![provider(idp, None)])])
}

fn global(issuer: &str) -> Vec<ManagedAgentRow> {
    vec![row(None, issuer, ExecutionMode::Autonomous, 1)]
}

const CHAT: &str = "/v1/chat/completions";

#[tokio::test]
async fn a_global_agent_accepts_its_application_token_from_a_platform_issuer() {
    bounded(async {
        let env = env(None, ExecutionMode::Autonomous, platform, global, &[]).await;
        let token = token(&env, claims(&env, json!({})), &Mint::default());
        let caller = env
            .verifier
            .authenticate(env.agent, CHAT, &token, now())
            .await
            .unwrap();
        assert_eq!(caller.agent, env.agent);
        assert_eq!(
            caller.subject,
            AgentSubject::Application {
                oid: SERVICE_PRINCIPAL.to_owned()
            }
        );
        assert_eq!(*env.repo.touched.lock().unwrap(), 1);
    })
    .await;
}

#[tokio::test]
async fn an_org_agent_refuses_a_platform_issuers_token() {
    bounded(async {
        let org = OrgId::new(Ulid::new());
        let env = env(Some(org), ExecutionMode::Autonomous, platform, global, &[]).await;
        let token = token(&env, claims(&env, json!({})), &Mint::default());
        assert_eq!(
            env.verifier
                .authenticate(env.agent, CHAT, &token, now())
                .await,
            Err(ManagedIdentityError::Denied(
                IdentityDenied::UntrustedIssuer
            ))
        );
        assert_eq!(*env.repo.touched.lock().unwrap(), 0);
    })
    .await;
}

#[tokio::test]
async fn an_org_agent_refuses_another_orgs_issuer() {
    bounded(async {
        let org = OrgId::new(Ulid::new());
        let other = OrgId::new(Ulid::new());
        let env = env(
            Some(org),
            ExecutionMode::Autonomous,
            |idp| BTreeMap::from([(Some(other), vec![provider(idp, Some(other))])]),
            global,
            &[],
        )
        .await;
        let token = token(&env, claims(&env, json!({})), &Mint::default());
        assert_eq!(
            env.verifier
                .authenticate(env.agent, CHAT, &token, now())
                .await,
            Err(ManagedIdentityError::Denied(
                IdentityDenied::UntrustedIssuer
            ))
        );
    })
    .await;
}

#[tokio::test]
async fn a_global_agent_refuses_an_org_issuers_token() {
    bounded(async {
        let org = OrgId::new(Ulid::new());
        let env = env(
            None,
            ExecutionMode::Autonomous,
            |idp| BTreeMap::from([(Some(org), vec![provider(idp, Some(org))])]),
            global,
            &[],
        )
        .await;
        let token = token(&env, claims(&env, json!({})), &Mint::default());
        assert_eq!(
            env.verifier
                .authenticate(env.agent, CHAT, &token, now())
                .await,
            Err(ManagedIdentityError::Denied(
                IdentityDenied::UntrustedIssuer
            ))
        );
    })
    .await;
}

#[tokio::test]
async fn an_expired_wrong_audience_or_unknown_kid_token_is_refused() {
    bounded(async {
        let env = env(None, ExecutionMode::Autonomous, platform, global, &[]).await;
        let expired = token(
            &env,
            claims(&env, json!({"iat": now_s() - 7200, "exp": now_s() - 3600})),
            &Mint::default(),
        );
        assert!(matches!(
            env.verifier
                .authenticate(env.agent, CHAT, &expired, now())
                .await,
            Err(ManagedIdentityError::Token(_))
        ));
        let audience = token(
            &env,
            claims(&env, json!({"aud": "another-gateway"})),
            &Mint::default(),
        );
        assert_eq!(
            env.verifier
                .authenticate(env.agent, CHAT, &audience, now())
                .await,
            Err(ManagedIdentityError::Denied(
                IdentityDenied::UntrustedIssuer
            ))
        );
        let ghost = token(
            &env,
            claims(&env, json!({})),
            &Mint {
                kid: Some(Some("ghost".to_owned())),
                ..Mint::default()
            },
        );
        assert_eq!(
            env.verifier
                .authenticate(env.agent, CHAT, &ghost, now())
                .await,
            Err(ManagedIdentityError::Token(JwtRejection::UnknownKid))
        );
        assert_eq!(*env.repo.touched.lock().unwrap(), 0);
    })
    .await;
}

#[tokio::test]
async fn the_route_allowlist_refuses_every_other_route_before_anything_is_read() {
    bounded(async {
        let env = env(None, ExecutionMode::Autonomous, platform, global, &[]).await;
        let token = token(&env, claims(&env, json!({})), &Mint::default());
        for path in [
            "/admin/v1/keys",
            "/admin/v1/billing-operations",
            "/v1/harness/sessions",
            "/v1/files",
            "/v1/chat/completionsX",
        ] {
            assert_eq!(
                env.verifier
                    .authenticate(env.agent, path, &token, now())
                    .await,
                Err(ManagedIdentityError::RouteNotAllowed),
                "{path}"
            );
        }
        for path in [
            CHAT,
            "/v1/messages",
            "/mcp",
            "/a2a/agent/message/send",
            "/v1/a2a/agent",
        ] {
            assert!(
                env.verifier
                    .authenticate(env.agent, path, &token, now())
                    .await
                    .is_ok(),
                "{path}"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn a_token_that_contradicts_the_binding_is_refused() {
    bounded(async {
        let env = env(None, ExecutionMode::Autonomous, platform, global, &[]).await;
        for (case, extra, denied) in [
            (
                "tenant",
                json!({"tid": "other"}),
                IdentityDenied::ApplicationMismatch,
            ),
            (
                "client",
                json!({"azp": "other"}),
                IdentityDenied::ApplicationMismatch,
            ),
            (
                "oid",
                json!({"oid": "someone-else"}),
                IdentityDenied::ApplicationContradiction,
            ),
            ("no oid", json!({"oid": null}), IdentityDenied::NoSubject),
            ("roles", json!({"roles": []}), IdentityDenied::MissingRoles),
            (
                "native",
                json!({"xms_sub_fct": "3 13"}),
                IdentityDenied::NativeAgentUser,
            ),
            (
                "delegated",
                json!({"scp": "user_impersonation"}),
                IdentityDenied::DelegatedContradiction,
            ),
        ] {
            let token = token(&env, claims(&env, extra), &Mint::default());
            assert_eq!(
                env.verifier
                    .authenticate(env.agent, CHAT, &token, now())
                    .await,
                Err(ManagedIdentityError::Denied(denied)),
                "{case}"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn a_delegated_token_needs_the_scopes_and_a_verified_subject() {
    bounded(async {
        let delegated = |claims: Value| {
            let mut c = claims;
            c["oid"] = json!(HUMAN);
            c["scp"] = json!("user_impersonation");
            c["roles"] = Value::Null;
            c
        };
        let unverified = env(None, ExecutionMode::Delegated, platform, global, &[]).await;
        let token_a = token(
            &unverified,
            delegated(claims(&unverified, json!({}))),
            &Mint::default(),
        );
        assert_eq!(
            unverified
                .verifier
                .authenticate(unverified.agent, CHAT, &token_a, now())
                .await,
            Err(ManagedIdentityError::Denied(
                IdentityDenied::UnverifiedSubject
            ))
        );
        let verified = env(None, ExecutionMode::Delegated, platform, global, &[HUMAN]).await;
        let token_b = token(
            &verified,
            delegated(claims(&verified, json!({}))),
            &Mint::default(),
        );
        assert_eq!(
            verified
                .verifier
                .authenticate(verified.agent, CHAT, &token_b, now())
                .await
                .unwrap()
                .subject,
            AgentSubject::Delegated {
                oid: HUMAN.to_owned()
            }
        );
        let mut narrow = delegated(claims(&verified, json!({})));
        narrow["scp"] = json!("something_else");
        let token_c = token(&verified, narrow, &Mint::default());
        assert_eq!(
            verified
                .verifier
                .authenticate(verified.agent, CHAT, &token_c, now())
                .await,
            Err(ManagedIdentityError::Denied(IdentityDenied::MissingScopes))
        );
        // An application token is refused for a delegated agent.
        let app = token(&verified, claims(&verified, json!({})), &Mint::default());
        assert_eq!(
            verified
                .verifier
                .authenticate(verified.agent, CHAT, &app, now())
                .await,
            Err(ManagedIdentityError::Denied(
                IdentityDenied::ApplicationContradiction
            ))
        );
    })
    .await;
}

#[tokio::test]
async fn a_rebound_or_disabled_or_unmanaged_agent_is_refused() {
    bounded(async {
        // The binding is rewritten while the token is judged.
        let stale = env(
            None,
            ExecutionMode::Autonomous,
            platform,
            |issuer| {
                vec![
                    row(None, issuer, ExecutionMode::Autonomous, 1),
                    row(None, issuer, ExecutionMode::Autonomous, 2),
                ]
            },
            &[],
        )
        .await;
        let token_a = token(&stale, claims(&stale, json!({})), &Mint::default());
        assert_eq!(
            stale
                .verifier
                .authenticate(stale.agent, CHAT, &token_a, now())
                .await,
            Err(ManagedIdentityError::Denied(IdentityDenied::StaleRevision))
        );
        assert_eq!(*stale.repo.touched.lock().unwrap(), 0);

        for (case, edit) in [
            (
                "disabled",
                Box::new(|r: &mut ManagedAgentRow| r.enabled = false)
                    as Box<dyn Fn(&mut ManagedAgentRow)>,
            ),
            (
                "unmanaged",
                Box::new(|r: &mut ManagedAgentRow| r.identity_managed = false),
            ),
            (
                "unbound",
                Box::new(|r: &mut ManagedAgentRow| r.binding = None),
            ),
        ] {
            let blocked = env(
                None,
                ExecutionMode::Autonomous,
                platform,
                |issuer| {
                    let mut r = row(None, issuer, ExecutionMode::Autonomous, 1);
                    edit(&mut r);
                    vec![r]
                },
                &[],
            )
            .await;
            let t = token(&blocked, claims(&blocked, json!({})), &Mint::default());
            assert_eq!(
                blocked
                    .verifier
                    .authenticate(blocked.agent, CHAT, &t, now())
                    .await,
                Err(ManagedIdentityError::NotManaged),
                "{case}"
            );
        }
        let inactive = env(
            None,
            ExecutionMode::Autonomous,
            platform,
            |issuer| {
                let mut r = row(None, issuer, ExecutionMode::Autonomous, 1);
                r.binding.as_mut().unwrap().active = false;
                vec![r]
            },
            &[],
        )
        .await;
        let t = token(&inactive, claims(&inactive, json!({})), &Mint::default());
        assert_eq!(
            inactive
                .verifier
                .authenticate(inactive.agent, CHAT, &t, now())
                .await,
            Err(ManagedIdentityError::Denied(IdentityDenied::Inactive))
        );
    })
    .await;
}

/// The identity writes of these tests never reach storage.
struct NoWrites;

impl AgentIdentityAdminRepo for NoWrites {
    async fn bind(
        &self,
        _: &AuditEntry,
        _: AgentId,
        _: Option<OrgId>,
        _: &BindingDraft,
    ) -> Result<i64, BindingWriteError> {
        panic!("an identity write reached storage")
    }

    async fn unbind(
        &self,
        _: &AuditEntry,
        _: AgentId,
        _: Option<OrgId>,
    ) -> Result<(), BindingWriteError> {
        panic!("an identity write reached storage")
    }
}

fn admin_actor(user: UserId, role: Role, scope: RoleScope) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant { role, scope }],
        },
        audit_id: "identity-reader".to_owned(),
    }
}

#[tokio::test]
async fn agent_identity_status_is_readable_exactly_when_the_agent_is() {
    let (org, team, other_team) = (
        OrgId::new(Ulid::new()),
        TeamId::new(Ulid::new()),
        TeamId::new(Ulid::new()),
    );
    let (owner, someone) = (UserId::new(Ulid::new()), UserId::new(Ulid::new()));
    let reads = |owner_team, owner_user| {
        let mut definition = row(Some(org), "https://issuer.example", ExecutionMode::Delegated, 1);
        definition.owner_team = owner_team;
        definition.owner_user = owner_user;
        definition
    };
    let admin_of = |definition: ManagedAgentRow| {
        AgentIdentityAdmin::new(
            Providers(BTreeMap::new()),
            SharedRepo(Arc::new(Repo {
                reads: Mutex::new(vec![definition]),
                subjects: BTreeSet::new(),
                touched: Mutex::new(0),
            })),
            NoWrites,
            UlidGen,
        )
    };
    let team_admin = admin_actor(someone, Role::TeamAdmin, RoleScope::Team(team));
    let other_team_admin = admin_actor(someone, Role::TeamAdmin, RoleScope::Team(other_team));
    let member = admin_actor(owner, Role::Member, RoleScope::Team(team));
    let other_member = admin_actor(someone, Role::Member, RoleScope::Team(team));
    let org_admin = admin_actor(someone, Role::OrgAdmin, RoleScope::Org(org));
    for (case, definition, readers, strangers) in [
        (
            "team-owned",
            reads(Some(team), None),
            vec![&team_admin, &org_admin],
            vec![&other_team_admin, &member],
        ),
        (
            "user-owned",
            reads(Some(team), Some(owner)),
            vec![&team_admin, &member, &org_admin],
            vec![&other_team_admin, &other_member],
        ),
    ] {
        let id = definition.id;
        let identities = admin_of(definition);
        for reader in readers {
            assert!(
                identities.status(reader, id).await.is_ok(),
                "{case}: {:?} reads the identity of a definition it reads",
                reader.subject.grants[0].role
            );
        }
        for stranger in strangers {
            assert_eq!(
                identities.status(stranger, id).await,
                Err(AdminFailure::NotFound),
                "{case}: {:?} cannot read the definition, so its identity is 404",
                stranger.subject.grants[0].role
            );
        }
        let draft = BindingDraft {
            provider: "entra".to_owned(),
            issuer: "https://issuer.example".to_owned(),
            tenant_id: TENANT.to_owned(),
            client_id: CLIENT.to_owned(),
            service_principal_id: None,
            required_roles: Vec::new(),
            required_scopes: Vec::new(),
        };
        assert_eq!(
            identities.bind(&team_admin, id, draft).await,
            Err(AdminFailure::Forbidden),
            "{case}: binding an identity stays with the organization"
        );
    }
}
