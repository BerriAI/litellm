//! `McpGateway::authenticate` over the real key authentication (PostgreSQL, Redis) and the real MCP
//! authorizer, which reads the snapshot loaded from the same database (design §8.10.9 E-JWT-2, user
//! ruling 19, user ruling 85): the agent of an MCP session is the agent the authenticated key acts
//! as and never a value of the request; its permission layer narrows what the session reaches, an
//! agent without a permission row gets no session, and a `jwt_signer` token for the session names
//! the agent as the outermost actor with the gateway nested under it. The catalog and the call
//! pipeline are not reached by an authentication: their slots refuse every call, and what the
//! catalog lists for a principal is covered by the catalog suite.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::net::IpAddr;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::{HeaderMap, HeaderName, HeaderValue};
use jiff::{SignedDuration, Timestamp};
use litellm_app::UlidGen;
use litellm_app::admin::keys::OwnerRef;
use litellm_app::auth::{ApiCredentials, AuthConfig, AuthError, Credentials, RequestContext};
use litellm_app::identity::api_auth::ApiAuthenticator;
use litellm_app::mcp::McpPrincipal;
use litellm_app::mcp::authz::{ManagementMode, McpAuthorizer, McpAuthzConfig, McpDenied};
use litellm_app::mcp::call::{McpCallError, ToolCallOutcome, ToolCallRequest};
use litellm_app::mcp::catalog::{CatalogError, ItemPage, ToolPage};
use litellm_app::mcp::continuation::ContinuationSealer;
use litellm_app::mcp::features::{FeatureError, ProxyIds, ToolCatalog, ToolInvoker, ToolSearch};
use litellm_app::mcp::session::{
    CatalogLists, McpAccessError, McpFlows, McpGateway, ToolSearchPresentation,
};
use litellm_domain::authz::KeyScope;
use litellm_domain::ids::{AgentId, McpServerId};
use litellm_domain::mcp::auth::UpstreamAuth;
use litellm_domain::mcp::exposure::ClientAllowlist;
use litellm_domain::mcp::permission::McpPermissionSet;
use litellm_domain::mcp::server::{
    ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, UpstreamTransport, Visibility,
};
use litellm_domain::mcp::session::RouteScope;
use litellm_infra_mcp::JwtSigner;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::mcp::McpRepo;
use litellm_infra_postgres::revision::bump;
use litellm_ports::clock::Clock;
use litellm_ports::config::ConfigScope;
use litellm_ports::keys::Issued;
use litellm_ports::mcp::ClientKey;
use litellm_ports::secrets::{EnvelopeError, SubkeyPurpose, SubkeySource};
use litellm_util::jws::Jws;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;
use zeroize::Zeroizing;

use super::authz::put_permissions;
use crate::app::auth::{Running, random_key, start};
use crate::app::keys::{Fx, body, fixture, request};
use crate::support::bounded;

const ISSUER: &str = "https://gateway.example.test";
const AUDIENCE: &str = "https://mcp.example.test";
const AGENT_HEADERS: [&str; 3] = ["x-litellm-agent-id", "x-agent-id", "x-jwt-act"];

/// The catalog and call pipeline slots of the gateway. An authentication reaches neither, so every
/// call refuses.
struct NotReached;

impl CatalogLists for NotReached {
    fn tools<'a>(
        &'a self,
        _: &'a McpPrincipal,
        _: &'a RouteScope,
        _: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ToolPage, CatalogError>> {
        Box::pin(async { Err(CatalogError::UnknownScope) })
    }

    fn prompts<'a>(
        &'a self,
        _: &'a McpPrincipal,
        _: &'a RouteScope,
        _: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, CatalogError>> {
        Box::pin(async { Err(CatalogError::UnknownScope) })
    }

    fn resources<'a>(
        &'a self,
        _: &'a McpPrincipal,
        _: &'a RouteScope,
        _: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, CatalogError>> {
        Box::pin(async { Err(CatalogError::UnknownScope) })
    }

    fn resource_templates<'a>(
        &'a self,
        _: &'a McpPrincipal,
        _: &'a RouteScope,
        _: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, CatalogError>> {
        Box::pin(async { Err(CatalogError::UnknownScope) })
    }
}

impl ToolCatalog for NotReached {
    fn all_tools<'a>(
        &'a self,
        _: &'a McpPrincipal,
        _: &'a RouteScope,
    ) -> BoxFuture<'a, Result<Vec<litellm_app::mcp::catalog::CatalogTool>, FeatureError>> {
        Box::pin(async { Err(FeatureError::Catalog) })
    }
}

impl ToolInvoker for NotReached {
    fn invoke<'a>(
        &'a self,
        _: &'a McpPrincipal,
        _: &'a RouteScope,
        _: ToolCallRequest,
        _: CancellationToken,
    ) -> BoxFuture<'a, Result<ToolCallOutcome, McpCallError>> {
        Box::pin(async { Err(McpCallError::UnknownTool) })
    }
}

/// The key ring of the continuation sealer and the proxy ids: one fixed key.
struct Ring;

impl SubkeySource for Ring {
    fn subkeys(&self, _: SubkeyPurpose) -> Result<Vec<Zeroizing<[u8; 32]>>, EnvelopeError> {
        Ok(vec![Zeroizing::new([7u8; 32])])
    }
}

/// The keys of the rig, all owned by the fixture's member in its team.
struct Keys {
    /// An MCP key that acts as `agent`.
    agent: Issued,
    /// An MCP key that acts as `agent` and expires an hour after the rig opens.
    expiring_agent: Issued,
    /// An MCP key of the member itself.
    plain: Issued,
    /// A key for inference only.
    inference_only: Issued,
}

/// The gateway over the fixture's database: two platform servers every key sees (`a`, `b`) and the
/// organization's agent `agent`, which no permission row names yet.
struct Rig {
    gateway: Arc<dyn McpFlows>,
    keys: Keys,
    a: McpServerId,
    b: McpServerId,
    agent: AgentId,
    run: Running,
    fx: Fx,
}

async fn insert_server(fx: &Fx, name: &str) -> McpServerId {
    let server = Ulid::new();
    sqlx::query!(
        "INSERT INTO mcp_servers (id, name, transport, url, auth, visibility)
         VALUES ($1, $2, 'http', $3, '{\"kind\":\"none\"}'::jsonb, 'all_keys')",
        to_uuid(server),
        name,
        format!("{AUDIENCE}/{name}")
    )
    .execute(&fx.h.pool)
    .await
    .unwrap();
    McpServerId::new(server)
}

async fn insert_agent(fx: &Fx) -> AgentId {
    let agent = Ulid::new();
    sqlx::query!(
        "INSERT INTO agents (id, owner_org, name, card, card_version, backend_kind, backend_url)
             VALUES ($1, $2, 'keyed', '{}'::jsonb, '1.0', 'a2a', 'https://agent.example.test')",
        to_uuid(agent),
        to_uuid(fx.org.ulid()),
    )
    .execute(&fx.h.pool)
    .await
    .unwrap();
    AgentId::new(agent)
}

async fn issue(fx: &Fx, idem: &str, scopes: &[KeyScope], expires_at: Option<Timestamp>) -> Issued {
    let mut req = request(fx.team, OwnerRef::User(fx.owner));
    req.scopes = scopes.iter().copied().collect();
    req.expires_at = expires_at;
    fx.keys
        .create(&fx.member, req, idem, &body(idem))
        .await
        .unwrap()
}

/// Makes `key` an agent key of `agent` (`api_keys.agent_id`, design §8.23.7).
async fn act_as(fx: &Fx, key: &Issued, agent: AgentId) {
    sqlx::query!(
        "UPDATE api_keys SET agent_id = $2 WHERE id = $1",
        to_uuid(key.key.ulid()),
        to_uuid(agent.ulid()),
    )
    .execute(&fx.h.pool)
    .await
    .unwrap();
}

impl Rig {
    async fn open(case: &str) -> Rig {
        let fx = fixture(case).await;
        let a = insert_server(&fx, "agent_scope_a").await;
        let b = insert_server(&fx, "agent_scope_b").await;
        let agent = insert_agent(&fx).await;
        let expires = fx
            .clock
            .now()
            .checked_add(SignedDuration::from_hours(1))
            .unwrap();
        let keys = Keys {
            agent: issue(&fx, "agent", &[KeyScope::Mcp], None).await,
            expiring_agent: issue(&fx, "expiring", &[KeyScope::Mcp], Some(expires)).await,
            plain: issue(&fx, "plain", &[KeyScope::Mcp], None).await,
            inference_only: issue(&fx, "inference", &[KeyScope::Inference], None).await,
        };
        act_as(&fx, &keys.agent, agent).await;
        act_as(&fx, &keys.expiring_agent, agent).await;
        let run = start(&fx, case, AuthConfig::default()).await;
        let authorizer = Arc::new(McpAuthorizer::new(
            run.handle.clone(),
            McpRepo::new(&fx.h.pools),
            McpAuthzConfig {
                internal_cidrs: Vec::new(),
                allowlist: ClientAllowlist::default(),
                client_header: HeaderName::from_static("x-mcp-client-id"),
                management_mode: ManagementMode::Restricted,
            },
        ));
        let (catalog, invoker) = (Arc::new(NotReached), Arc::new(NotReached));
        let search = Arc::new(ToolSearch::new(
            Arc::clone(&catalog),
            Arc::clone(&invoker),
            Arc::new(ProxyIds::from_source(&Ring).unwrap()),
        ));
        let gateway: Arc<dyn McpFlows> = Arc::new(McpGateway::new(
            Arc::new(ApiAuthenticator::new(run.authenticator())),
            authorizer,
            catalog,
            invoker,
            search,
            ToolSearchPresentation::default(),
            ContinuationSealer::new(Ring),
        ));
        Rig {
            gateway,
            keys,
            a,
            b,
            agent,
            run,
            fx,
        }
    }

    /// One MCP request on the aggregate route from `client` with `creds` and `headers`.
    async fn authenticate(
        &self,
        creds: ApiCredentials,
        client: [u8; 4],
        headers: &HeaderMap,
    ) -> Result<McpPrincipal, McpAccessError> {
        self.gateway
            .authenticate(creds, &ctx(client), &RouteScope::Aggregate, headers)
            .await
    }

    async fn layer(&self, subject: AgentId, servers: &[McpServerId]) {
        put_permissions(
            &self.fx.h.pool,
            "agent",
            subject.ulid(),
            &McpPermissionSet {
                servers: Some(servers.iter().copied().collect()),
                ..McpPermissionSet::default()
            },
        )
        .await;
    }

    /// Has the reloader confirm the snapshot at the fixture clock's now (a revision bump makes it
    /// reload). Once the clock moves past the config deadline every authentication is `NotReady`
    /// until a reload confirms the snapshot again.
    async fn reconfirm(&mut self) {
        let mut tx = self.fx.h.pool.begin().await.unwrap();
        bump(&mut tx, &ConfigScope::Global).await.unwrap();
        tx.commit().await.unwrap();
        self.run.caught_up(&self.fx).await;
    }

    async fn close(self) {
        self.run.stop().await;
    }
}

fn ctx(client: [u8; 4]) -> RequestContext {
    RequestContext {
        peer: IpAddr::from(client),
        client_ip: IpAddr::from(client),
        method: "POST".to_owned(),
        route: "/mcp".to_owned(),
        trusted_peer: false,
        identity_headers: BTreeMap::new(),
        webhook_headers: BTreeMap::new(),
    }
}

fn bearer(key: &Issued) -> ApiCredentials {
    secret(&key.secret)
}

fn secret(secret: &SecretValue) -> ApiCredentials {
    ApiCredentials {
        gateway: Some(Credentials::Bearer(secret.clone())),
        upstream: None,
        consumed: HashSet::new(),
    }
}

/// A request that names `agent` in every header a client could try to set the agent with.
fn naming(agent: AgentId) -> HeaderMap {
    let value = HeaderValue::from_str(&agent.to_string()).unwrap();
    AGENT_HEADERS
        .iter()
        .map(|name| (HeaderName::from_static(name), value.clone()))
        .collect()
}

fn rsa_pem() -> String {
    use rsa::pkcs8::{EncodePrivateKey, LineEnding};
    rsa::RsaPrivateKey::new(&mut rsa::rand_core::OsRng, 2048)
        .unwrap()
        .to_pkcs8_pem(LineEnding::LF)
        .unwrap()
        .to_string()
}

fn signer_server() -> McpServerDef {
    McpServerDef {
        owner_org: None,
        name: "signed".to_owned(),
        alias: None,
        short_prefix: None,
        transport: UpstreamTransport::Http,
        url: Some(Url::parse(AUDIENCE).unwrap()),
        protocol: ProtocolPin::Auto,
        stdio_spec: None,
        openapi_spec: None,
        auth: UpstreamAuth::JwtSigner {
            issuer: ISSUER.to_owned(),
            audience: AUDIENCE.to_owned(),
            ttl_secs: 60,
        },
        static_headers: BTreeMap::new(),
        forward_headers: Vec::new(),
        visibility: Visibility::AllKeys,
        network_exposure: NetworkExposure::Public,
        approval_status: ApprovalStatus::Active,
    }
}

/// The `act` claim of the token the `jwt_signer` signing point issues for the session of
/// `principal`: its subject is the authenticated user and its agent the session's (E-JWT-1/2).
fn act_of(principal: &McpPrincipal, clock: Arc<dyn Clock>) -> Value {
    let user = principal.principal.user.unwrap();
    let token = JwtSigner::new(clock, Arc::new(UlidGen))
        .sign(
            &signer_server(),
            &ClientKey {
                pem: SecretValue::new(rsa_pem()),
                kid: Some("gateway-rigs".to_owned()),
            },
            &user.to_string(),
            principal.agent,
        )
        .unwrap();
    let claims = Jws::parse(token.expose()).unwrap().claims;
    assert_eq!(
        claims["sub"],
        user.to_string(),
        "the subject stays the user"
    );
    claims["act"].clone()
}

#[tokio::test]
async fn an_agent_keys_session_is_narrowed_to_its_agent_layer_and_signs_as_the_outermost_actor() {
    bounded(async {
        let rig = Rig::open("gateway_auth_agent_layer").await;
        rig.layer(rig.agent, &[rig.a]).await;
        let clock: Arc<dyn Clock> = Arc::new(rig.fx.clock.clone());

        let session = rig
            .authenticate(
                bearer(&rig.keys.agent),
                [203, 0, 113, 10],
                &HeaderMap::new(),
            )
            .await
            .unwrap();
        assert_eq!(session.agent, Some(rig.agent), "the agent of the key");
        assert_eq!(session.principal.agent, Some(rig.agent));
        assert_eq!(
            session.access.servers,
            BTreeSet::from([rig.a]),
            "the agent layer narrows what the session reaches"
        );
        assert_eq!(
            act_of(&session, Arc::clone(&clock)),
            json!({"sub": rig.agent.to_string(), "act": {"sub": ISSUER}}),
            "RFC 8693: the agent is the outermost actor, the gateway nested under it"
        );

        let own = rig
            .authenticate(
                bearer(&rig.keys.plain),
                [203, 0, 113, 11],
                &HeaderMap::new(),
            )
            .await
            .unwrap();
        assert_eq!(own.agent, None, "a key of its own runs no agent session");
        assert_eq!(own.access.servers, BTreeSet::from([rig.a, rig.b]));
        assert_eq!(act_of(&own, clock), json!({"sub": ISSUER}));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_agent_key_whose_agent_has_no_permission_row_gets_no_session_until_one_exists() {
    bounded(async {
        let rig = Rig::open("gateway_auth_agent_unknown").await;

        assert_eq!(
            rig.authenticate(
                bearer(&rig.keys.agent),
                [203, 0, 113, 20],
                &HeaderMap::new()
            )
            .await
            .map(|session| session.agent),
            Err(McpAccessError::Denied(McpDenied::UnknownAgent)),
            "an agent without a permission row reaches nothing (E-P7T18-4)"
        );
        let own = rig
            .authenticate(
                bearer(&rig.keys.plain),
                [203, 0, 113, 21],
                &HeaderMap::new(),
            )
            .await
            .unwrap();
        assert_eq!(own.agent, None, "the member's own key is not refused");

        rig.layer(rig.agent, &[rig.b]).await;
        let session = rig
            .authenticate(
                bearer(&rig.keys.agent),
                [203, 0, 113, 22],
                &HeaderMap::new(),
            )
            .await
            .unwrap();
        assert_eq!(session.agent, Some(rig.agent));
        assert_eq!(session.access.servers, BTreeSet::from([rig.b]));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn agent_headers_on_a_request_never_set_or_replace_the_session_agent() {
    bounded(async {
        let rig = Rig::open("gateway_auth_agent_headers").await;
        let forged = AgentId::new(Ulid::new());
        rig.layer(rig.agent, &[rig.a]).await;
        rig.layer(forged, &[rig.b]).await;
        let clock: Arc<dyn Clock> = Arc::new(rig.fx.clock.clone());

        let own = rig
            .authenticate(bearer(&rig.keys.plain), [203, 0, 113, 30], &naming(forged))
            .await
            .unwrap();
        assert_eq!(own.agent, None, "a header never names the agent");
        assert_eq!(
            own.access.servers,
            BTreeSet::from([rig.a, rig.b]),
            "no agent layer is applied for a header"
        );
        assert_eq!(act_of(&own, Arc::clone(&clock)), json!({"sub": ISSUER}));

        let session = rig
            .authenticate(bearer(&rig.keys.agent), [203, 0, 113, 31], &naming(forged))
            .await
            .unwrap();
        assert_eq!(session.agent, Some(rig.agent), "a header never replaces it");
        assert_eq!(session.access.servers, BTreeSet::from([rig.a]));
        assert_eq!(
            act_of(&session, clock),
            json!({"sub": rig.agent.to_string(), "act": {"sub": ISSUER}})
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_missing_unknown_expired_or_inference_only_credential_gets_no_mcp_session() {
    bounded(async {
        let mut rig = Rig::open("gateway_auth_refusals").await;
        rig.layer(rig.agent, &[rig.a]).await;
        let none = HeaderMap::new();

        let missing = ApiCredentials {
            gateway: None,
            upstream: None,
            consumed: HashSet::new(),
        };
        assert_eq!(
            rig.authenticate(missing, [203, 0, 113, 40], &none)
                .await
                .map(|session| session.agent),
            Err(McpAccessError::Auth(AuthError::Unauthenticated))
        );
        assert_eq!(
            rig.authenticate(secret(&random_key()), [203, 0, 113, 41], &none)
                .await
                .map(|session| session.agent),
            Err(McpAccessError::Auth(AuthError::Unauthenticated))
        );
        assert_eq!(
            rig.authenticate(bearer(&rig.keys.inference_only), [203, 0, 113, 42], &none)
                .await
                .map(|session| session.agent),
            Err(McpAccessError::Auth(AuthError::Forbidden)),
            "a key for another surface is no MCP credential"
        );

        let before = rig
            .authenticate(bearer(&rig.keys.expiring_agent), [203, 0, 113, 43], &none)
            .await
            .unwrap();
        assert_eq!(before.agent, Some(rig.agent), "usable until it expires");
        rig.fx.clock.advance(SignedDuration::from_hours(2));
        // The snapshot was confirmed two hours ago: confirmed again, the refusal is the key's expiry.
        rig.reconfirm().await;
        assert_eq!(
            rig.authenticate(bearer(&rig.keys.expiring_agent), [203, 0, 113, 44], &none)
                .await
                .map(|session| session.agent),
            Err(McpAccessError::Auth(AuthError::Unauthenticated)),
            "an expired agent key opens no agent session"
        );
        rig.close().await;
    })
    .await;
}
