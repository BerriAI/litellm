//! The OAuth relay of a server draft (design §8.10.15) over in-memory stores and a fake upstream:
//! who may use it, which client a flow runs as, how long an ephemeral client lives, what the
//! callback attaches, and what is never stored or shown.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::future::join_all;
use litellm_app::mcp::draft_oauth::{
    ClientRequest, DraftAuthorize, DraftCallbacks, DraftOAuth, DraftOAuthConfig, DraftOAuthError,
    DraftOAuthFlows, DraftSource, UserActor,
};
use litellm_app::mcp::server_ops::{DraftContents, DraftOAuthToken};
use litellm_app::mcp::servers::ServerAdminError;
use litellm_app::oauth::OAuthConfig;
use litellm_app::oauth::authorize::UpstreamResult;
use litellm_domain::authz::{Caller, Subject};
use litellm_domain::ids::{McpServerId, OrgId, UserId};
use litellm_domain::mcp::auth::UpstreamAuth;
use litellm_domain::mcp::server::{
    ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, UpstreamTransport, Visibility,
};
use litellm_domain::oauth::redirect::RedirectPolicy;
use litellm_ports::mcp::{
    CredentialUser, CredentialUsers, LockHolder, TokenLock, TokenLockError, UserCredentialError,
};
use litellm_ports::mcp_server_ops::{
    DraftGrant, DraftOAuthClient, DraftUpstream, FlowClient, FlowTarget, RelayFault,
    UpstreamClient, UpstreamRegistration,
};
use litellm_ports::sessions::FlowKind;
use litellm_ports::tenancy::Actor;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use crate::app::oauth::support::{MemFlows, TestClock, shared_keys};

const BASE: &str = "https://gw.example.com";
const MINTED_SECRET: &str = "minted-secret-9f2";
const RETURN_TO: &str = "/ui/mcp-servers/new";
/// The console page an upstream sends a draft's authorization back to.
const CONSOLE_CALLBACK: &str = "https://gw.example.com/ui/mcp/oauth/callback";

fn actor_of(user: UserId) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: Vec::new(),
        },
        audit_id: format!("user:{user}"),
    }
}

struct StoredDraft {
    creator: UserId,
    owner_org: Option<OrgId>,
    client: Option<DraftOAuthClient>,
    token: Option<DraftOAuthToken>,
}

struct SavedServer {
    writer: UserId,
    owner_org: Option<OrgId>,
    client: Option<DraftOAuthClient>,
}

#[derive(Clone, Default)]
struct Drafts(
    Arc<Mutex<HashMap<String, StoredDraft>>>,
    Arc<Mutex<HashMap<McpServerId, SavedServer>>>,
);

impl Drafts {
    fn insert(&self, creator: UserId, owner_org: Option<OrgId>) -> String {
        let id = Ulid::new().to_string();
        self.0.lock().unwrap().insert(
            id.clone(),
            StoredDraft {
                creator,
                owner_org,
                client: None,
                token: None,
            },
        );
        id
    }

    fn client(&self, id: &str) -> Option<DraftOAuthClient> {
        self.0
            .lock()
            .unwrap()
            .get(id)
            .and_then(|d| d.client.clone())
    }

    fn token(&self, id: &str) -> Option<DraftOAuthToken> {
        self.0.lock().unwrap().get(id).and_then(|d| d.token.clone())
    }
}

fn creator_of(actor: &Actor) -> Option<UserId> {
    match actor.subject.caller {
        Caller::Session { user } => Some(user),
        _ => None,
    }
}

impl DraftSource for Drafts {
    async fn open(&self, actor: &Actor, id: &str) -> Result<DraftContents, ServerAdminError> {
        let guard = self.0.lock().unwrap();
        let draft = guard
            .get(id)
            .filter(|draft| Some(draft.creator) == creator_of(actor))
            .ok_or(ServerAdminError::NotFound)?;
        Ok(DraftContents {
            id: id.to_owned(),
            owner_org: draft.owner_org,
            body: json!({"draft": id}),
            oauth_client: draft.client.clone(),
            has_oauth_token: draft.token.is_some(),
        })
    }

    async fn attach(
        &self,
        actor: &Actor,
        id: &str,
        client: Option<DraftOAuthClient>,
        token: Option<DraftOAuthToken>,
    ) -> Result<(), ServerAdminError> {
        let mut guard = self.0.lock().unwrap();
        let draft = guard
            .get_mut(id)
            .filter(|draft| Some(draft.creator) == creator_of(actor))
            .ok_or(ServerAdminError::NotFound)?;
        if client.is_some() {
            draft.client = client;
        }
        if token.is_some() {
            draft.token = token;
        }
        Ok(())
    }

    async fn server_target(
        &self,
        actor: &Actor,
        id: McpServerId,
    ) -> Result<McpServerDef, ServerAdminError> {
        let guard = self.1.lock().unwrap();
        let server = guard.get(&id).ok_or(ServerAdminError::NotFound)?;
        if Some(server.writer) != creator_of(actor) {
            return Err(ServerAdminError::Forbidden);
        }
        if server.client.is_some() {
            return Err(ServerAdminError::OauthClientExists);
        }
        Ok(definition(server.owner_org))
    }

    async fn store_server_client(
        &self,
        _: &Actor,
        id: McpServerId,
        client: DraftOAuthClient,
    ) -> Result<(), ServerAdminError> {
        let mut guard = self.1.lock().unwrap();
        let server = guard.get_mut(&id).ok_or(ServerAdminError::NotFound)?;
        server.client = Some(client);
        Ok(())
    }
}

#[derive(Clone)]
pub(crate) struct Seen {
    pub(crate) user: UserId,
    pub(crate) org: OrgId,
    pub(crate) client_id: String,
    secret: Option<String>,
    auth_method: Option<String>,
    pub(crate) redirect: String,
    scopes: Vec<String>,
}

struct Redeemed {
    state: String,
    client_id: String,
    user: UserId,
}

#[derive(Default)]
pub(crate) struct UpstreamState {
    pub(crate) registrations: Mutex<Vec<UpstreamRegistration>>,
    pub(crate) authorizations: Mutex<Vec<Seen>>,
    redeems: Mutex<Vec<Redeemed>>,
    minted: AtomicU32,
    states: AtomicU32,
    with_secret: Mutex<bool>,
    register_fault: Mutex<Option<RelayFault>>,
    redeem_fault: Mutex<Option<RelayFault>>,
    register_delay: Mutex<Duration>,
}

#[derive(Clone, Default)]
pub(crate) struct Upstream(pub(crate) Arc<UpstreamState>);

fn issuer() -> Url {
    Url::parse("https://idp.example").unwrap()
}

impl DraftUpstream for Upstream {
    async fn issuer(&self, _: &McpServerDef) -> Result<Url, RelayFault> {
        Ok(issuer())
    }

    async fn register(
        &self,
        _: &McpServerDef,
        request: &UpstreamRegistration,
    ) -> Result<UpstreamClient, RelayFault> {
        self.0.registrations.lock().unwrap().push(request.clone());
        let delay = *self.0.register_delay.lock().unwrap();
        tokio::time::sleep(delay).await;
        if let Some(fault) = self.0.register_fault.lock().unwrap().clone() {
            return Err(fault);
        }
        let n = self.0.minted.fetch_add(1, Ordering::SeqCst) + 1;
        let secret = (*self.0.with_secret.lock().unwrap()).then(|| SecretValue::new(MINTED_SECRET));
        Ok(UpstreamClient {
            issuer: issuer(),
            token_endpoint: Url::parse("https://idp.example/token").unwrap(),
            client_id: format!("minted-{n}"),
            token_endpoint_auth_method: Some(
                if secret.is_some() {
                    "client_secret_basic"
                } else {
                    "none"
                }
                .to_owned(),
            ),
            client_secret: secret,
            redirect_uris: request.redirect_uris.clone(),
            secret_expires_at: None,
        })
    }

    async fn authorize(
        &self,
        target: &FlowTarget<'_>,
        client: &FlowClient<'_>,
        redirect: &Url,
        scopes: &[String],
    ) -> Result<Url, RelayFault> {
        self.0.authorizations.lock().unwrap().push(Seen {
            user: target.user,
            org: target.org,
            client_id: client.client_id.to_owned(),
            secret: client.secret.map(|s| s.expose().to_owned()),
            auth_method: client.auth_method.map(str::to_owned),
            redirect: redirect.to_string(),
            scopes: scopes.to_vec(),
        });
        let n = self.0.states.fetch_add(1, Ordering::SeqCst) + 1;
        let mut url = Url::parse("https://idp.example/authorize").unwrap();
        url.query_pairs_mut()
            .append_pair("client_id", client.client_id)
            .append_pair("state", &format!("upstream-state-{n}"));
        Ok(url)
    }

    async fn redeem(
        &self,
        target: &FlowTarget<'_>,
        client: &FlowClient<'_>,
        _code: &str,
        state: &str,
        _issuer: Option<&str>,
    ) -> Result<DraftGrant, RelayFault> {
        self.0.redeems.lock().unwrap().push(Redeemed {
            state: state.to_owned(),
            client_id: client.client_id.to_owned(),
            user: target.user,
        });
        if let Some(fault) = self.0.redeem_fault.lock().unwrap().clone() {
            return Err(fault);
        }
        Ok(DraftGrant {
            access: SecretValue::new("draft-access-token"),
            expires_at: jiff::Timestamp::from_second(1_800_003_600).unwrap(),
            scopes: vec!["mcp.read".to_owned()],
        })
    }
}

#[derive(Clone)]
pub(crate) struct Users {
    pub(crate) org: OrgId,
}

impl CredentialUsers for Users {
    async fn resolve(&self, user: UserId) -> Result<Option<CredentialUser>, UserCredentialError> {
        Ok(Some(CredentialUser {
            id: user,
            org: self.org,
            email: Some("creator@example.com".to_owned()),
        }))
    }
}

pub(crate) struct Actors;

impl UserActor for Actors {
    async fn actor(&self, user: UserId) -> Option<Actor> {
        Some(actor_of(user))
    }
}

#[derive(Clone, Default)]
pub(crate) struct Lock(Arc<Mutex<HashSet<String>>>);

impl TokenLock for Lock {
    async fn try_acquire(
        &self,
        key: &str,
        _: Duration,
    ) -> Result<Option<LockHolder>, TokenLockError> {
        Ok(self
            .0
            .lock()
            .unwrap()
            .insert(key.to_owned())
            .then(|| LockHolder::new("holder".to_owned())))
    }

    async fn release(&self, key: &str, _: &LockHolder) -> Result<bool, TokenLockError> {
        Ok(self.0.lock().unwrap().remove(key))
    }
}

type Service =
    DraftOAuth<Drafts, Upstream, MemFlows, Lock, Users, Actors, litellm_app::oauth::SharedKeys>;

/// The audit port at the boundary of the relay: the rows it is asked to write.
#[derive(Clone, Default)]
struct RecordingAudit(Arc<Mutex<Vec<litellm_ports::audit::AuditEntry>>>);

impl litellm_ports::audit::AuditSink for RecordingAudit {
    fn record(
        &self,
        entry: litellm_ports::audit::AuditEntry,
    ) -> futures_util::future::BoxFuture<'_, Result<(), litellm_ports::audit::AuditError>> {
        self.0.lock().unwrap().push(entry);
        Box::pin(async { Ok(()) })
    }
}

impl RecordingAudit {
    fn rows(&self) -> Vec<(&'static str, String, String)> {
        self.0
            .lock()
            .unwrap()
            .iter()
            .map(|row| (row.action, row.target_id.clone(), row.actor_id.clone()))
            .collect()
    }
}

struct World {
    service: Service,
    audited: RecordingAudit,
    drafts: Drafts,
    upstream: Upstream,
    flows: MemFlows,
    clock: TestClock,
    org: OrgId,
    creator: UserId,
    other: UserId,
}

fn definition(owner_org: Option<OrgId>) -> McpServerDef {
    McpServerDef {
        owner_org,
        name: "draft_server".to_owned(),
        alias: None,
        short_prefix: None,
        transport: UpstreamTransport::Http,
        url: Some(Url::parse("https://mcp.example.com/mcp").unwrap()),
        protocol: ProtocolPin::Auto,
        stdio_spec: None,
        openapi_spec: None,
        auth: UpstreamAuth::OauthDelegate { dcr_bridge: false },
        static_headers: BTreeMap::new(),
        forward_headers: Vec::new(),
        visibility: Visibility::Granted,
        network_exposure: NetworkExposure::Public,
        approval_status: ApprovalStatus::Active,
    }
}

fn world() -> World {
    world_with(true)
}

/// The world of the relay tests; `console_served` says whether the gateway serves the console whose
/// page a draft's authorization comes back to.
fn world_with(console_served: bool) -> World {
    let drafts = Drafts::default();
    let audited = RecordingAudit::default();
    let upstream = Upstream::default();
    let flows = MemFlows::default();
    let clock = TestClock::new();
    let org = OrgId::new(Ulid::new());
    let base = Url::parse(BASE).unwrap();
    let oauth = Arc::new(
        OAuthConfig::new(
            base.clone(),
            RedirectPolicy {
                gateway_origin: base,
                trusted_https: Vec::new(),
                native_callbacks: Vec::new(),
            },
        )
        .with_console_served(console_served),
    );
    let service = DraftOAuth::new(
        drafts.clone(),
        upstream.clone(),
        flows.clone(),
        Lock::default(),
        Users { org },
        Actors,
        shared_keys(),
        Arc::new(|body: &Value| {
            let owner = body
                .get("owner_org")
                .and_then(Value::as_str)
                .and_then(|raw| raw.parse::<OrgId>().ok());
            Some(definition(owner))
        }),
        Arc::new(clock.clone()),
        oauth,
        DraftOAuthConfig {
            ephemeral_ttl: Duration::from_secs(600),
            state_ttl: Duration::from_secs(600),
            lock_ttl: Duration::from_secs(5),
            lock_poll: Duration::from_millis(10),
        },
        Arc::new(audited.clone()),
    );
    World {
        service,
        audited,
        drafts,
        upstream,
        flows,
        clock,
        org,
        creator: UserId::new(Ulid::new()),
        other: UserId::new(Ulid::new()),
    }
}

fn authorize_request(client_id: Option<&str>) -> DraftAuthorize {
    DraftAuthorize {
        client_id: client_id.map(str::to_owned),
        scopes: vec!["mcp.read".to_owned()],
        return_to: RETURN_TO.to_owned(),
    }
}

fn state_of(url: &Url) -> String {
    url.query_pairs()
        .find(|(name, _)| name == "state")
        .map(|(_, value)| value.into_owned())
        .unwrap()
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle.as_bytes())
}

#[tokio::test]
async fn a_clientless_authorization_mints_one_ephemeral_client_until_it_expires() {
    let w = world();
    *w.upstream.0.with_secret.lock().unwrap() = true;
    let id = w.drafts.insert(w.creator, None);
    let actor = actor_of(w.creator);
    let def = definition(None);
    for _ in 0..2 {
        w.service
            .authorize(&actor, &id, &def, authorize_request(None))
            .await
            .unwrap();
    }
    let registrations = w.upstream.0.registrations.lock().unwrap().clone();
    assert_eq!(registrations.len(), 1, "a reload reuses the minted client");
    assert_eq!(
        registrations[0].redirect_uris,
        [CONSOLE_CALLBACK],
        "an ephemeral client only runs the draft flow"
    );
    assert_eq!(registrations[0].token_endpoint_auth_method, "none");
    assert_eq!(registrations[0].client_name, "draft_server");
    let seen = w.upstream.0.authorizations.lock().unwrap().clone();
    assert!(seen.iter().all(|s| s.client_id == "minted-1"));
    assert_eq!(seen[0].redirect, CONSOLE_CALLBACK);
    assert_eq!(seen[0].scopes, ["mcp.read"]);
    assert_eq!(seen[0].secret.as_deref(), Some(MINTED_SECRET));
    assert!(
        w.drafts.client(&id).is_none(),
        "an ephemeral client is never attached to the draft"
    );
    assert!(
        w.flows
            .dump()
            .iter()
            .all(|stored| !contains(stored, MINTED_SECRET) && !contains(stored, "minted-1")),
        "a parked client is sealed"
    );

    w.clock.advance(Duration::from_secs(601));
    w.service
        .authorize(&actor, &id, &def, authorize_request(None))
        .await
        .unwrap();
    assert_eq!(w.upstream.0.registrations.lock().unwrap().len(), 2);
    let seen = w.upstream.0.authorizations.lock().unwrap().clone();
    assert_eq!(seen.last().unwrap().client_id, "minted-2");
}

#[tokio::test]
async fn concurrent_clientless_authorizations_register_one_client() {
    let w = world();
    *w.upstream.0.register_delay.lock().unwrap() = Duration::from_millis(60);
    let id = w.drafts.insert(w.creator, None);
    let actor = actor_of(w.creator);
    let def = definition(None);
    let results = join_all((0..5).map(|_| {
        w.service
            .authorize(&actor, &id, &def, authorize_request(None))
    }))
    .await;
    assert!(results.iter().all(Result::is_ok), "{results:?}");
    assert_eq!(w.upstream.0.registrations.lock().unwrap().len(), 1);
    let seen = w.upstream.0.authorizations.lock().unwrap().clone();
    assert_eq!(seen.len(), 5);
    assert!(seen.iter().all(|s| s.client_id == "minted-1"));
}

#[tokio::test]
async fn a_registered_client_is_attached_to_the_draft_and_its_secret_never_shown() {
    let w = world();
    *w.upstream.0.with_secret.lock().unwrap() = true;
    let id = w.drafts.insert(w.creator, None);
    let actor = actor_of(w.creator);
    let def = definition(None);
    let view = w
        .service
        .register(
            &actor,
            &id,
            &def,
            ClientRequest {
                client_name: Some("Console".to_owned()),
                token_endpoint_auth_method: Some("client_secret_basic".to_owned()),
                application_type: Some("web".to_owned()),
            },
        )
        .await
        .unwrap();
    assert_eq!(view.client_id, "minted-1");
    assert!(view.has_secret);
    assert!(!format!("{view:?}").contains(MINTED_SECRET));
    let request = w.upstream.0.registrations.lock().unwrap()[0].clone();
    assert_eq!(request.client_name, "Console");
    assert_eq!(request.token_endpoint_auth_method, "client_secret_basic");
    assert_eq!(request.application_type.as_deref(), Some("web"));
    assert_eq!(
        request.redirect_uris,
        [CONSOLE_CALLBACK.to_owned(), format!("{BASE}/callback")],
        "the draft flow's page, and the gateway's callback for the saved server's users"
    );
    let attached = w.drafts.client(&id).unwrap();
    assert_eq!(attached.client_id, "minted-1");
    assert_eq!(attached.issuer, "https://idp.example/");
    let held = attached
        .client_secret
        .expect("a confidential client's secret travels with the draft to its promotion");
    assert_eq!(held.secret.expose(), MINTED_SECRET);
    assert_eq!(held.token_endpoint.as_str(), "https://idp.example/token");
    assert!(
        w.flows
            .dump()
            .iter()
            .all(|stored| !contains(stored, MINTED_SECRET)),
        "the secret is sealed"
    );

    w.service
        .authorize(&actor, &id, &def, authorize_request(None))
        .await
        .unwrap();
    let seen = w.upstream.0.authorizations.lock().unwrap().clone();
    assert_eq!(seen[0].client_id, "minted-1");
    assert_eq!(seen[0].secret.as_deref(), Some(MINTED_SECRET));
    assert_eq!(seen[0].auth_method.as_deref(), Some("client_secret_basic"));
    assert_eq!(
        w.upstream.0.registrations.lock().unwrap().len(),
        1,
        "the draft's own client is used, nothing is minted"
    );
}

#[tokio::test]
async fn a_registration_the_authorization_server_refuses_attaches_nothing() {
    let w = world();
    *w.upstream.0.register_fault.lock().unwrap() = Some(RelayFault::Rejected {
        code: "invalid_redirect_uri".to_owned(),
        description: None,
    });
    let id = w.drafts.insert(w.creator, None);
    let refused = w
        .service
        .register(
            &actor_of(w.creator),
            &id,
            &definition(None),
            ClientRequest::default(),
        )
        .await;
    assert_eq!(
        refused.unwrap_err(),
        DraftOAuthError::Upstream(RelayFault::Rejected {
            code: "invalid_redirect_uri".to_owned(),
            description: None
        })
    );
    assert!(w.drafts.client(&id).is_none());
    assert_eq!(w.flows.holds(FlowKind::McpDraft), 0);
    for (method, application_type) in [(Some("private_key_jwt"), None), (None, Some("desktop"))] {
        let invalid = w
            .service
            .register(
                &actor_of(w.creator),
                &id,
                &definition(None),
                ClientRequest {
                    client_name: None,
                    token_endpoint_auth_method: method.map(str::to_owned),
                    application_type: application_type.map(str::to_owned),
                },
            )
            .await;
        assert!(
            matches!(invalid, Err(DraftOAuthError::Invalid(_))),
            "{invalid:?}"
        );
    }
    assert_eq!(
        w.upstream.0.registrations.lock().unwrap().len(),
        1,
        "an invalid request goes nowhere"
    );
}

#[tokio::test]
async fn another_user_cannot_use_a_drafts_relay() {
    let w = world();
    let id = w.drafts.insert(w.creator, None);
    let def = definition(None);
    let intruder = actor_of(w.other);
    assert_eq!(
        w.service
            .register(&intruder, &id, &def, ClientRequest::default())
            .await
            .unwrap_err(),
        DraftOAuthError::NotFound
    );
    assert_eq!(
        w.service
            .authorize(&intruder, &id, &def, authorize_request(Some("any")))
            .await
            .unwrap_err(),
        DraftOAuthError::NotFound
    );
    assert!(w.upstream.0.registrations.lock().unwrap().is_empty());
    assert!(w.upstream.0.authorizations.lock().unwrap().is_empty());

    // The state the creator's flow parked is no one else's to continue.
    let started = w
        .service
        .authorize(
            &actor_of(w.creator),
            &id,
            &def,
            authorize_request(Some("c")),
        )
        .await
        .unwrap();
    let state = state_of(&started);
    let hijack = w
        .service
        .callback(
            w.other,
            UpstreamResult::Code {
                code: "code",
                state: &state,
                issuer: Some("https://idp.example"),
            },
        )
        .await;
    assert!(hijack.is_err(), "{hijack:?}");
    assert!(w.upstream.0.redeems.lock().unwrap().is_empty());
    assert!(w.drafts.token(&id).is_none());
}

#[tokio::test]
async fn the_callback_attaches_the_token_to_the_draft_and_the_state_is_single_use() {
    let w = world();
    let id = w.drafts.insert(w.creator, None);
    let def = definition(None);
    let started = w
        .service
        .authorize(&actor_of(w.creator), &id, &def, authorize_request(None))
        .await
        .unwrap();
    let state = state_of(&started);
    let result = || UpstreamResult::Code {
        code: "upstream-code",
        state: &state,
        issuer: Some("https://idp.example"),
    };
    let to = w
        .service
        .callback(w.creator, result())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(to, format!("{RETURN_TO}?mcp_draft_oauth=connected"));
    let token = w.drafts.token(&id).unwrap();
    assert_eq!(token.secret.expose(), "draft-access-token");
    assert_eq!(token.scopes, ["mcp.read"]);
    assert_eq!(token.issuer.as_deref(), Some("https://idp.example/"));
    {
        let redeems = w.upstream.0.redeems.lock().unwrap();
        assert_eq!(redeems.len(), 1);
        assert_eq!(redeems[0].user, w.creator);
        assert_eq!(redeems[0].client_id, "minted-1");
        assert_eq!(redeems[0].state, state);
    }
    assert!(
        w.drafts.client(&id).is_none(),
        "the token is attached, the ephemeral client is not"
    );
    let replay = w.service.callback(w.creator, result()).await.unwrap();
    assert!(replay.is_none(), "a used state belongs to no flow");
    assert_eq!(w.upstream.0.redeems.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn a_denied_failed_or_late_callback_attaches_nothing() {
    let w = world();
    let id = w.drafts.insert(w.creator, None);
    let def = definition(None);
    let actor = actor_of(w.creator);
    let start = || async {
        state_of(
            &w.service
                .authorize(&actor, &id, &def, authorize_request(Some("c")))
                .await
                .unwrap(),
        )
    };

    let state = start().await;
    let denied = w
        .service
        .callback(w.creator, UpstreamResult::Denied { state: &state })
        .await
        .unwrap()
        .unwrap();
    assert_eq!(denied, format!("{RETURN_TO}?mcp_draft_oauth=denied"));

    *w.upstream.0.redeem_fault.lock().unwrap() = Some(RelayFault::Unavailable);
    let state = start().await;
    let failed = w
        .service
        .callback(
            w.creator,
            UpstreamResult::Code {
                code: "c",
                state: &state,
                issuer: None,
            },
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(failed, format!("{RETURN_TO}?mcp_draft_oauth=failed"));

    *w.upstream.0.redeem_fault.lock().unwrap() = None;
    let state = start().await;
    w.clock.advance(Duration::from_secs(601));
    let late = w
        .service
        .callback(
            w.creator,
            UpstreamResult::Code {
                code: "c",
                state: &state,
                issuer: None,
            },
        )
        .await;
    assert!(late.is_err(), "{late:?}");
    assert!(w.drafts.token(&id).is_none());
}

#[tokio::test]
async fn an_organizations_draft_runs_only_as_a_client_of_its_own() {
    let w = world();
    let org = OrgId::new(Ulid::new());
    let id = w.drafts.insert(w.creator, Some(org));
    let actor = actor_of(w.creator);
    let def = definition(Some(org));

    // The definition must be the draft's own: a platform definition cannot ride an
    // organization's draft.
    let smuggled = w
        .service
        .authorize(&actor, &id, &definition(None), authorize_request(None))
        .await;
    assert!(matches!(smuggled, Err(DraftOAuthError::Invalid(_))));
    assert!(w.upstream.0.authorizations.lock().unwrap().is_empty());

    w.service
        .authorize(&actor, &id, &def, authorize_request(None))
        .await
        .unwrap();
    w.service
        .authorize(&actor, &id, &def, authorize_request(Some("own-client")))
        .await
        .unwrap();
    let seen = w.upstream.0.authorizations.lock().unwrap().clone();
    let clients: Vec<&str> = seen.iter().map(|s| s.client_id.as_str()).collect();
    assert_eq!(
        clients,
        ["minted-1", "own-client"],
        "an ephemeral client of the draft, then the client the creator named, nothing else"
    );
    assert!(seen.iter().all(|s| s.user == w.creator && s.org == w.org));
    assert_eq!(seen[1].auth_method.as_deref(), Some("none"));
    assert!(seen[1].secret.is_none());
}

#[tokio::test]
async fn the_return_address_must_be_a_path_of_the_console() {
    let w = world();
    let id = w.drafts.insert(w.creator, None);
    let actor = actor_of(w.creator);
    let def = definition(None);
    for bad in [
        "https://evil.example/x",
        "//evil.example/x",
        "relative/path",
        "/ok#fragment",
        "/back\\slash",
        "/line\nbreak",
        "",
    ] {
        let refused = w
            .service
            .authorize(
                &actor,
                &id,
                &def,
                DraftAuthorize {
                    client_id: Some("c".to_owned()),
                    scopes: Vec::new(),
                    return_to: bad.to_owned(),
                },
            )
            .await;
        assert!(
            matches!(refused, Err(DraftOAuthError::Invalid(_))),
            "{bad:?}: {refused:?}"
        );
    }
    assert!(w.upstream.0.authorizations.lock().unwrap().is_empty());
    assert_eq!(w.flows.holds(FlowKind::OAuthFlow), 0);
    let with_query = w
        .service
        .authorize(
            &actor,
            &id,
            &def,
            DraftAuthorize {
                client_id: Some("c".to_owned()),
                scopes: Vec::new(),
                return_to: "/ui/servers?tab=oauth".to_owned(),
            },
        )
        .await
        .unwrap();
    let to = w
        .service
        .callback(
            w.creator,
            UpstreamResult::Denied {
                state: &state_of(&with_query),
            },
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(to, "/ui/servers?tab=oauth&mcp_draft_oauth=denied");
}

#[tokio::test]
async fn without_a_registration_endpoint_a_clientless_authorization_has_no_client() {
    let w = world();
    *w.upstream.0.register_fault.lock().unwrap() = Some(RelayFault::NoRegistration);
    let id = w.drafts.insert(w.creator, None);
    let actor = actor_of(w.creator);
    let def = definition(None);
    assert_eq!(
        w.service
            .authorize(&actor, &id, &def, authorize_request(None))
            .await
            .unwrap_err(),
        DraftOAuthError::NoClient
    );
    assert!(w.upstream.0.authorizations.lock().unwrap().is_empty());
    w.service
        .authorize(&actor, &id, &def, authorize_request(Some("supplied")))
        .await
        .unwrap();
    let seen = w.upstream.0.authorizations.lock().unwrap().clone();
    assert_eq!(seen[0].client_id, "supplied");
}

#[tokio::test]
async fn a_draft_that_does_not_exist_is_not_found_and_a_foreign_state_is_not_a_draft_flow() {
    let w = world();
    let missing = Ulid::new().to_string();
    assert_eq!(
        w.service
            .authorize(
                &actor_of(w.creator),
                &missing,
                &definition(None),
                authorize_request(Some("c")),
            )
            .await
            .unwrap_err(),
        DraftOAuthError::NotFound
    );
    let foreign = w
        .service
        .callback(
            w.creator,
            UpstreamResult::Code {
                code: "c",
                state: "a-state-another-flow-parked",
                issuer: None,
            },
        )
        .await
        .unwrap();
    assert!(foreign.is_none());
}

#[test]
fn a_promoted_client_keeps_its_registered_method_and_never_one_that_contradicts_its_secret() {
    use litellm_app::mcp::server_ops::promoted_method;
    use litellm_domain::mcp::auth::ClientAuthMethod as Method;
    assert_eq!(promoted_method(None, false), Ok(Method::None));
    assert_eq!(promoted_method(None, true), Ok(Method::ClientSecretBasic));
    assert_eq!(
        promoted_method(Some("client_secret_post"), true),
        Ok(Method::ClientSecretPost)
    );
    assert_eq!(promoted_method(Some("none"), false), Ok(Method::None));
    for (name, has_secret) in [
        ("none", true),
        ("client_secret_basic", false),
        ("client_secret_post", false),
        ("private_key_jwt", true),
        ("tls_client_auth", false),
    ] {
        assert_eq!(
            promoted_method(Some(name), has_secret),
            Err(ServerAdminError::DraftClientUnusable),
            "{name} with secret {has_secret}"
        );
    }
}

impl Drafts {
    fn save_server(&self, writer: UserId, owner_org: Option<OrgId>) -> McpServerId {
        let id = McpServerId::new(Ulid::new());
        self.1.lock().unwrap().insert(
            id,
            SavedServer {
                writer,
                owner_org,
                client: None,
            },
        );
        id
    }

    fn server_client(&self, id: McpServerId) -> Option<DraftOAuthClient> {
        self.1
            .lock()
            .unwrap()
            .get(&id)
            .and_then(|s| s.client.clone())
    }
}

#[tokio::test]
async fn a_saved_servers_client_is_registered_and_stored_like_a_promoted_drafts() {
    let w = world();
    *w.upstream.0.with_secret.lock().unwrap() = true;
    let server = w.drafts.save_server(w.creator, Some(w.org));
    let view = w
        .service
        .register_saved(&actor_of(w.creator), server, ClientRequest::default())
        .await
        .unwrap();
    assert!(view.has_secret);
    assert!(!format!("{view:?}").contains(MINTED_SECRET));
    let stored = w.drafts.server_client(server).unwrap();
    assert_eq!(stored.client_id, view.client_id);
    let held = stored.client_secret.expect("the secret goes to the store");
    assert_eq!(held.secret.expose(), MINTED_SECRET);
    assert_eq!(
        w.upstream.0.registrations.lock().unwrap()[0].redirect_uris,
        [format!("{BASE}/callback")],
        "the redirect is the gateway's own callback"
    );
    assert!(
        w.flows.dump().iter().all(|s| !contains(s, MINTED_SECRET)),
        "nothing of the flow store holds the secret"
    );
}

#[tokio::test]
async fn nothing_is_registered_upstream_for_a_server_the_caller_cannot_write_or_that_has_a_client()
{
    let w = world();
    let server = w.drafts.save_server(w.creator, None);
    let refused = w
        .service
        .register_saved(&actor_of(w.other), server, ClientRequest::default())
        .await;
    assert_eq!(refused.unwrap_err(), DraftOAuthError::Forbidden);
    let missing = w
        .service
        .register_saved(
            &actor_of(w.creator),
            McpServerId::new(Ulid::new()),
            ClientRequest::default(),
        )
        .await;
    assert_eq!(missing.unwrap_err(), DraftOAuthError::NotFound);
    assert!(w.upstream.0.registrations.lock().unwrap().is_empty());

    w.service
        .register_saved(&actor_of(w.creator), server, ClientRequest::default())
        .await
        .unwrap();
    let again = w
        .service
        .register_saved(&actor_of(w.creator), server, ClientRequest::default())
        .await;
    assert_eq!(again.unwrap_err(), DraftOAuthError::AlreadyRegistered);
    assert_eq!(
        w.upstream.0.registrations.lock().unwrap().len(),
        1,
        "a second registration never reaches the upstream"
    );
}

#[tokio::test]
async fn each_relay_step_that_succeeds_writes_one_audit_row_and_a_refused_one_writes_none() {
    let w = world();
    *w.upstream.0.with_secret.lock().unwrap() = true;
    let id = w.drafts.insert(w.creator, None);
    let def = definition(None);
    let intruder = actor_of(w.other);
    assert!(
        w.service
            .register(&intruder, &id, &def, ClientRequest::default())
            .await
            .is_err()
    );
    assert!(
        w.service
            .authorize(&intruder, &id, &def, authorize_request(Some("c")))
            .await
            .is_err()
    );
    assert!(w.audited.rows().is_empty(), "a refused step writes no row");

    let creator = actor_of(w.creator);
    w.service
        .register(&creator, &id, &def, ClientRequest::default())
        .await
        .unwrap();
    w.service
        .authorize(&creator, &id, &def, authorize_request(None))
        .await
        .unwrap();
    assert_eq!(
        w.audited.rows(),
        [
            (
                "mcp_server_draft.oauth_register",
                id.clone(),
                creator.audit_id.clone()
            ),
            (
                "mcp_server_draft.oauth_authorize",
                id.clone(),
                creator.audit_id.clone()
            ),
        ]
    );
    let rows = w.audited.0.lock().unwrap().clone();
    assert!(rows.iter().all(|row| row.target_kind == "mcp_server_draft"));
    assert!(
        rows.iter()
            .all(|row| !row.details.to_string().contains(MINTED_SECRET)),
        "no secret is audited"
    );
}

#[tokio::test]
async fn an_authorization_sends_the_configured_console_callback_and_the_callback_still_redeems_once()
 {
    let w = world();
    let id = w.drafts.insert(w.creator, None);
    let def = definition(None);
    let actor = actor_of(w.creator);
    let started = w
        .service
        .authorize(&actor, &id, &def, authorize_request(Some("supplied")))
        .await
        .unwrap();
    let seen = w.upstream.0.authorizations.lock().unwrap().clone();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].redirect, CONSOLE_CALLBACK);
    // The console page hands the code to the gateway's `/callback`, where the parked flow is
    // checked as before: the state redeems once, and a replay belongs to no flow.
    let state = state_of(&started);
    let result = || UpstreamResult::Code {
        code: "upstream-code",
        state: &state,
        issuer: Some("https://idp.example"),
    };
    let to = w.service.callback(w.creator, result()).await.unwrap();
    assert_eq!(
        to.as_deref(),
        Some(format!("{RETURN_TO}?mcp_draft_oauth=connected").as_str())
    );
    assert!(
        w.service
            .callback(w.creator, result())
            .await
            .unwrap()
            .is_none()
    );
    assert_eq!(w.upstream.0.redeems.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn without_a_served_console_a_draft_authorization_or_registration_is_refused_before_the_upstream()
 {
    let w = world_with(false);
    let id = w.drafts.insert(w.creator, None);
    let def = definition(None);
    let actor = actor_of(w.creator);
    for client_id in [None, Some("supplied")] {
        assert_eq!(
            w.service
                .authorize(&actor, &id, &def, authorize_request(client_id))
                .await
                .unwrap_err(),
            DraftOAuthError::NoConsoleCallback
        );
    }
    assert_eq!(
        w.service
            .register(&actor, &id, &def, ClientRequest::default())
            .await
            .unwrap_err(),
        DraftOAuthError::NoConsoleCallback
    );
    assert!(w.upstream.0.registrations.lock().unwrap().is_empty());
    assert!(w.upstream.0.authorizations.lock().unwrap().is_empty());
    assert!(w.flows.dump().is_empty(), "no flow is parked");
    assert!(w.drafts.client(&id).is_none());
    // A saved server's registration does not need the console: it registers the gateway's own
    // callback.
    let server = w.drafts.save_server(w.creator, Some(w.org));
    w.service
        .register_saved(&actor, server, ClientRequest::default())
        .await
        .unwrap();
    assert_eq!(
        w.upstream.0.registrations.lock().unwrap()[0].redirect_uris,
        [format!("{BASE}/callback")]
    );
}

#[test]
fn the_draft_callback_comes_from_the_external_base_and_only_when_the_console_is_served() {
    let config = |base: &str| {
        let base = Url::parse(base).unwrap();
        OAuthConfig::new(
            base.clone(),
            RedirectPolicy {
                gateway_origin: base,
                trusted_https: Vec::new(),
                native_callbacks: Vec::new(),
            },
        )
    };
    assert_eq!(config(BASE).draft_callback_url(), None);
    assert_eq!(
        config(BASE).with_console_served(true).draft_callback_url(),
        Some(CONSOLE_CALLBACK.to_owned())
    );
    assert_eq!(
        config("https://gw.example.com/gateway/")
            .with_console_served(true)
            .draft_callback_url()
            .as_deref(),
        Some("https://gw.example.com/gateway/ui/mcp/oauth/callback")
    );
}
