//! The authorization server routes (design §8.10.12, plan P7 Tasks 25 to 28): the real router and
//! the real use cases over in-memory stores. What is tested here is the transport: which base the
//! metadata names, the status and cache headers, the error body form, the per address limit and
//! the shape of every protected resource document.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::ConnectInfo;
use futures_util::future::BoxFuture;
use http::header::{CACHE_CONTROL, CONTENT_TYPE};
use http::request::Parts;
use http::{HeaderMap, Request, StatusCode};
use http_body_util::BodyExt;
use litellm_api_http::admin::error::AdminError;
use litellm_api_http::admin::extract::{AdminAuthority, AdminCaller};
use litellm_api_http::client_ip::{TrustedProxies, request_context};
use litellm_api_http::mcp::public::{IpLimiter, PublicRateLimit};
use litellm_api_http::oauth::{introspect_router, router};
use litellm_api_http::session::{CookieConfig, PublicEdge};
use litellm_app::OsSecretRng;
use litellm_app::admin::Actor;
use litellm_app::auth::{AuthError, RequestContext};
use litellm_app::identity::sessions::{SessionError, SessionFlows};
use litellm_app::oauth::authorize::{ResourceAuth, ResourceDirectory, TeamChoice};
use litellm_app::oauth::byok::{ByokServers, ByokTarget};
use litellm_app::oauth::exchange::{
    AssertionRefusal, AssertionVerifier, ExchangeApp, ExchangeService, IdentityExchange, Principal,
    PrincipalDirectory, VerifiedAssertion,
};
use litellm_app::oauth::{OAuthConfig, OAuthError, OAuthServer, UpstreamSigningKeys};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{McpServerId, OrgId, TeamId, UserId};
use litellm_domain::mcp::session::RouteScope;
use litellm_domain::oauth::redirect::RedirectPolicy;
use litellm_ports::media::{DocumentFetcher, FetchError, FetchScope, FetchedDocument};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tower::ServiceExt;
use ulid::Ulid;
use url::Url;

use litellm_app::oauth::grants::NewGrant;
use litellm_domain::oauth::client::RegistrationRequest;
use litellm_domain::oauth::grant::GrantKind;

use crate::app::oauth::support::{
    BASE, MemClients, MemFlows, MemGrants, REDIRECT, Rig, Teams, Upstream, rig, scopes_of,
    shared_keys,
};

const PEER: [u8; 4] = [203, 0, 113, 9];
const UPSTREAM_DOC: &str = "https://upstream.example.test/.well-known/oauth-protected-resource";

/// Four shapes of resource: the aggregate and `files` authenticate at the gateway, `relay` has
/// its own per server issuer, `upstream` hands the client to the upstream's authorization server.
#[derive(Clone)]
struct Directory;

impl Directory {
    fn named(scope: &RouteScope) -> bool {
        match scope {
            RouteScope::Aggregate => true,
            RouteScope::Server(name) => {
                ["files", "relay", "upstream", "private-relay"].contains(&name.as_str())
            }
            RouteScope::Toolset(name) => ["reports", "secret"].contains(&name.as_str()),
            RouteScope::Proxy => false,
        }
    }
}

impl ResourceDirectory for Directory {
    /// The organization of the signed in user owns `private-relay` and `secret`: a user with no
    /// team does not see them, and they answer like a name nobody uses.
    fn exists(&self, scope: &RouteScope, teams: &[TeamId]) -> bool {
        Directory::named(scope) && (self.public(scope) || !teams.is_empty())
    }

    fn public(&self, scope: &RouteScope) -> bool {
        match scope {
            RouteScope::Server(name) => name != "private-relay" && Directory::named(scope),
            RouteScope::Toolset(name) => name != "secret" && Directory::named(scope),
            _ => Directory::named(scope),
        }
    }

    fn auth(&self, scope: &RouteScope) -> ResourceAuth {
        match scope {
            RouteScope::Server(name) if name == "relay" || name == "private-relay" => {
                ResourceAuth::Relay
            }
            RouteScope::Server(name) if name == "upstream" => ResourceAuth::Passthrough {
                metadata: Url::parse(UPSTREAM_DOC).unwrap(),
                org: None,
            },
            _ => ResourceAuth::Gateway,
        }
    }
}

struct UpstreamDocs;

impl DocumentFetcher for UpstreamDocs {
    fn fetch<'a>(
        &'a self,
        _: FetchScope,
        url: &'a Url,
        _: u64,
    ) -> BoxFuture<'a, Result<FetchedDocument, FetchError>> {
        Box::pin(async move {
            if url.as_str() != UPSTREAM_DOC {
                return Err(FetchError::Refused);
            }
            Ok(FetchedDocument {
                content_type: Some("application/json".to_owned()),
                data: Bytes::from(
                    json!({
                        "resource": "https://upstream.example.test/mcp",
                        "authorization_servers": ["https://idp.example.test"],
                        "scopes_supported": ["read"],
                    })
                    .to_string(),
                ),
            })
        })
    }
}

/// No login session exists: every browser step answers as unauthenticated.
struct NoSessions;

impl SessionFlows for NoSessions {
    async fn authenticate(
        &self,
        _: &SecretValue,
        _: Option<&SecretValue>,
        _: Option<&SecretValue>,
        _: bool,
        _: &RequestContext,
    ) -> Result<Actor, AuthError> {
        Err(AuthError::Unauthenticated)
    }

    async fn logout(&self, _: &SecretValue) -> Result<Option<Url>, SessionError> {
        Ok(None)
    }
}

/// A gateway credential is any `authorization` header; `x-actor` picks the roles and `x-user`
/// the user.
#[derive(Clone)]
struct HeaderAuthority(TrustedProxies);

impl AdminAuthority for HeaderAuthority {
    async fn authenticate(&self, parts: &Parts) -> Result<AdminCaller, AdminError> {
        if !parts.headers.contains_key("authorization") {
            return Err(AdminError::from(AuthError::Unauthenticated));
        }
        let peer = parts
            .extensions
            .get::<ConnectInfo<SocketAddr>>()
            .map(|connected| connected.0)
            .unwrap();
        let user = parts
            .headers
            .get("x-user")
            .and_then(|v| v.to_str().ok())
            .and_then(|raw| raw.parse::<UserId>().ok())
            .unwrap_or_else(|| UserId::new(Ulid::new()));
        let role = match parts.headers.get("x-actor").and_then(|v| v.to_str().ok()) {
            Some("platform") => RoleGrant {
                role: Role::PlatformAdmin,
                scope: RoleScope::Platform,
            },
            _ => RoleGrant {
                role: Role::Member,
                scope: RoleScope::Org(OrgId::new(Ulid::new())),
            },
        };
        Ok(AdminCaller {
            actor: Actor {
                subject: Subject {
                    caller: Caller::Session { user },
                    grants: vec![role],
                },
                audit_id: "suite".to_owned(),
            },
            ctx: request_context(parts, peer, &self.0, "/introspect", &[], &[]),
        })
    }
}

/// No server takes a user key here: the BYOK routes are judged on their transport.
#[derive(Clone)]
struct NoByok;

impl ByokServers for NoByok {
    async fn target(&self, _: UserId, _: McpServerId) -> Result<Option<ByokTarget>, OAuthError> {
        Ok(None)
    }

    async fn store_key(&self, _: UserId, _: McpServerId, _: SecretValue) -> Result<(), OAuthError> {
        Err(OAuthError::server_error())
    }
}

type Server = OAuthServer<MemClients, MemFlows, MemGrants, Teams, Upstream, Directory, NoByok>;

fn config(base: &str) -> Arc<OAuthConfig> {
    let base = Url::parse(base).unwrap();
    Arc::new(OAuthConfig::new(
        base.clone(),
        RedirectPolicy {
            gateway_origin: base,
            trusted_https: Vec::new(),
            native_callbacks: Vec::new(),
        },
    ))
}

fn bare_server(
    rig: &Rig,
    cfg: Arc<OAuthConfig>,
    exchange: Option<Arc<dyn IdentityExchange>>,
    teams: Vec<TeamChoice>,
) -> Server {
    OAuthServer::new(
        cfg,
        Arc::clone(&rig.registration),
        Arc::clone(&rig.grants),
        rig.flows.clone(),
        Teams(teams),
        rig.upstream.clone(),
        Directory,
        NoByok,
        exchange,
        Arc::clone(&rig.keys) as Arc<dyn litellm_ports::oauth::EnvelopeJws>,
        shared_keys(),
        Arc::new(OsSecretRng),
        Arc::new(rig.clock.clone()),
        Arc::new(UpstreamDocs),
        rig.keys.jwks().clone(),
    )
}

fn server(
    rig: &Rig,
    cfg: Arc<OAuthConfig>,
    exchange: Option<Arc<dyn IdentityExchange>>,
    teams: Vec<TeamChoice>,
) -> Arc<Server> {
    Arc::new(bare_server(rig, cfg, exchange, teams))
}

fn app_for(base: &str, limit: u32, trusted: &[&str]) -> (Router, Rig) {
    app_with(base, limit, trusted, NoSessions)
}

fn app_with<A: SessionFlows>(
    base: &str,
    limit: u32,
    trusted: &[&str],
    sessions: A,
) -> (Router, Rig) {
    app_over(rig(), base, limit, trusted, sessions, None)
}

fn app_over<A: SessionFlows>(
    rig: Rig,
    base: &str,
    limit: u32,
    trusted: &[&str],
    sessions: A,
    exchange: Option<Arc<dyn IdentityExchange>>,
) -> (Router, Rig) {
    app_over_teams(rig, base, limit, trusted, sessions, exchange, Vec::new())
}

fn app_over_teams<A: SessionFlows>(
    rig: Rig,
    base: &str,
    limit: u32,
    trusted: &[&str],
    sessions: A,
    exchange: Option<Arc<dyn IdentityExchange>>,
    teams: Vec<TeamChoice>,
) -> (Router, Rig) {
    app_built(rig, config(base), limit, trusted, sessions, exchange, teams)
}

fn app_built<A: SessionFlows>(
    rig: Rig,
    cfg: Arc<OAuthConfig>,
    limit: u32,
    trusted: &[&str],
    sessions: A,
    exchange: Option<Arc<dyn IdentityExchange>>,
    teams: Vec<TeamChoice>,
) -> (Router, Rig) {
    let service = server(&rig, cfg, exchange, teams);
    app_around(service, rig, limit, trusted, sessions)
}

fn app_around<A: SessionFlows>(
    service: Arc<Server>,
    rig: Rig,
    limit: u32,
    trusted: &[&str],
    sessions: A,
) -> (Router, Rig) {
    let proxies = TrustedProxies {
        cidrs: trusted.iter().map(|c| c.parse().unwrap()).collect(),
        xff_hops: 1,
    };
    let edge = PublicEdge {
        trusted_proxies: proxies.clone(),
        cookies: CookieConfig {
            secure: false,
            domain: None,
        },
    };
    let limiter = Arc::new(IpLimiter::new(
        PublicRateLimit {
            requests: limit,
            window: Duration::from_secs(60),
        },
        100,
    ));
    let app = router(
        Arc::clone(&service),
        Arc::new(sessions),
        Arc::clone(&limiter),
        edge.clone(),
    )
    .merge(introspect_router(
        service,
        HeaderAuthority(proxies),
        limiter,
        edge,
    ));
    (app, rig)
}

struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    body: Value,
    raw: Bytes,
}

async fn call(
    app: &Router,
    method: &str,
    path: &str,
    peer: [u8; 4],
    headers: &[(&str, &str)],
    body: Option<(&str, String)>,
) -> Reply {
    let mut builder = Request::builder()
        .method(method)
        .uri(path)
        .header("host", "gateway.test");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let body = match body {
        Some((content_type, text)) => {
            builder = builder.header("content-type", content_type);
            Body::from(text)
        }
        None => Body::empty(),
    };
    let mut request = builder.body(body).unwrap();
    request
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from((peer, 40_000))));
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    Reply {
        status,
        headers,
        body: serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        raw: bytes,
    }
}

async fn get(app: &Router, path: &str) -> Reply {
    call(app, "GET", path, PEER, &[], None).await
}

fn registration_body() -> (&'static str, String) {
    (
        "application/json",
        json!({"redirect_uris": ["http://127.0.0.1:7777/callback"]}).to_string(),
    )
}

#[tokio::test]
async fn metadata_endpoints_use_public_base_url_never_host_header() {
    let (app, _) = app_for(BASE, 100, &[]);
    for path in [
        "/.well-known/oauth-authorization-server",
        "/.well-known/openid-configuration",
        "/.well-known/oauth-protected-resource",
        "/.well-known/litellm-cli-auth",
    ] {
        let reply = call(
            &app,
            "GET",
            path,
            PEER,
            &[
                ("host", "evil.example.test"),
                ("x-forwarded-host", "evil.example.test"),
                ("x-forwarded-proto", "http"),
            ],
            None,
        )
        .await;
        assert_eq!(reply.status, StatusCode::OK, "{path}");
        assert!(!reply.body.to_string().contains("evil"), "{path}");
    }
    let doc = get(&app, "/.well-known/oauth-authorization-server")
        .await
        .body;
    assert_eq!(doc["issuer"], BASE);
    assert_eq!(doc["token_endpoint"], format!("{BASE}/token"));
    assert_eq!(doc["authorization_endpoint"], format!("{BASE}/authorize"));
    assert_eq!(doc["registration_endpoint"], format!("{BASE}/register"));
}

#[tokio::test]
async fn oauth_endpoints_return_503_without_public_base_url() {
    let (app, _) = app_for("unix:/gateway", 100, &[]);
    for path in [
        "/.well-known/oauth-authorization-server",
        "/.well-known/oauth-protected-resource",
        "/.well-known/litellm-cli-auth",
        "/oauth/client-metadata.json",
    ] {
        assert_eq!(
            get(&app, path).await.status,
            StatusCode::SERVICE_UNAVAILABLE,
            "{path}"
        );
    }
    for path in ["/register", "/token", "/oauth/device_authorization"] {
        let reply = call(
            &app,
            "POST",
            path,
            PEER,
            &[],
            Some(("application/json", "{}".to_owned())),
        )
        .await;
        assert_eq!(reply.status, StatusCode::SERVICE_UNAVAILABLE, "{path}");
    }
}

#[tokio::test]
async fn metadata_announces_only_s256_and_no_store_cache_headers() {
    let (app, _) = app_for(BASE, 100, &[]);
    let doc = get(&app, "/.well-known/oauth-authorization-server").await;
    assert_eq!(
        doc.body["code_challenge_methods_supported"],
        json!(["S256"])
    );
    assert_eq!(
        doc.body["token_endpoint_auth_methods_supported"],
        json!(["none"])
    );
    let cli = get(&app, "/.well-known/litellm-cli-auth").await;
    assert_eq!(
        cli.body["code_challenge_methods_supported"],
        json!(["S256"])
    );
    assert_eq!(cli.body["contract_version"], 1);
    for path in [
        "/.well-known/oauth-authorization-server",
        "/.well-known/oauth-protected-resource",
        "/.well-known/jwks.json",
        "/.well-known/litellm-cli-auth",
        "/oauth/client-metadata.json",
    ] {
        let reply = get(&app, path).await;
        assert_eq!(
            reply
                .headers
                .get(CACHE_CONTROL)
                .map(|v| v.to_str().unwrap()),
            Some("no-store"),
            "{path}"
        );
    }
    let error = call(
        &app,
        "POST",
        "/token",
        PEER,
        &[],
        Some(("application/x-www-form-urlencoded", String::new())),
    )
    .await;
    assert_eq!(
        error
            .headers
            .get(CACHE_CONTROL)
            .map(|v| v.to_str().unwrap()),
        Some("no-store")
    );
}

#[tokio::test]
async fn registration_is_ip_rate_limited() {
    let (app, _) = app_for(BASE, 2, &[]);
    for _ in 0..2 {
        let reply = call(
            &app,
            "POST",
            "/register",
            PEER,
            &[],
            Some(registration_body()),
        )
        .await;
        assert_eq!(reply.status, StatusCode::CREATED, "{}", reply.body);
        assert_eq!(reply.body["token_endpoint_auth_method"], "none");
        assert!(reply.body.get("client_secret").is_none());
    }
    let limited = call(
        &app,
        "POST",
        "/register",
        PEER,
        &[],
        Some(registration_body()),
    )
    .await;
    assert_eq!(limited.status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(limited.body["error"], "slow_down");
    // Another address has its own budget.
    let other = call(
        &app,
        "POST",
        "/register",
        [198, 51, 100, 7],
        &[],
        Some(registration_body()),
    )
    .await;
    assert_eq!(other.status, StatusCode::CREATED);
}

#[tokio::test]
async fn forwarded_headers_are_honored_only_from_trusted_proxies() {
    let (app, _) = app_for(BASE, 1, &["10.0.0.0/8"]);
    // A peer that is not a proxy is the client, whatever the header claims: both requests share
    // its one budget.
    let first = call(
        &app,
        "GET",
        "/.well-known/jwks.json",
        PEER,
        &[("x-forwarded-for", "198.51.100.1")],
        None,
    )
    .await;
    let second = call(
        &app,
        "GET",
        "/.well-known/jwks.json",
        PEER,
        &[("x-forwarded-for", "198.51.100.2")],
        None,
    )
    .await;
    assert_eq!(first.status, StatusCode::OK);
    assert_eq!(second.status, StatusCode::TOO_MANY_REQUESTS);
    // A trusted proxy's header names the client: two clients, two budgets, and the same client
    // behind it is limited.
    let proxy = [10, 0, 0, 1];
    let a = call(
        &app,
        "GET",
        "/.well-known/jwks.json",
        proxy,
        &[("x-forwarded-for", "198.51.100.1")],
        None,
    )
    .await;
    let b = call(
        &app,
        "GET",
        "/.well-known/jwks.json",
        proxy,
        &[("x-forwarded-for", "198.51.100.2")],
        None,
    )
    .await;
    let again = call(
        &app,
        "GET",
        "/.well-known/jwks.json",
        proxy,
        &[("x-forwarded-for", "198.51.100.1")],
        None,
    )
    .await;
    assert_eq!(a.status, StatusCode::OK);
    assert_eq!(b.status, StatusCode::OK);
    assert_eq!(again.status, StatusCode::TOO_MANY_REQUESTS);
}

#[tokio::test]
async fn oauth_error_bodies_follow_rfc6749_not_admin_envelope() {
    let (app, _) = app_for(BASE, 100, &[]);
    let form = "application/x-www-form-urlencoded";
    let missing_client = call(
        &app,
        "POST",
        "/token",
        PEER,
        &[],
        Some((form, "grant_type=authorization_code".to_owned())),
    )
    .await;
    assert_eq!(missing_client.status, StatusCode::UNAUTHORIZED);
    let unsupported = call(
        &app,
        "POST",
        "/token",
        PEER,
        &[],
        Some((form, "grant_type=password&client_id=x".to_owned())),
    )
    .await;
    assert_eq!(unsupported.body["error"], "unsupported_grant_type");
    for reply in [&missing_client, &unsupported] {
        let keys: Vec<&str> = reply
            .body
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert!(
            keys.iter()
                .all(|k| matches!(*k, "error" | "error_description")),
            "{keys:?}"
        );
        assert!(reply.body["error"].is_string());
    }
}

#[tokio::test]
async fn protected_resource_metadata_per_route_shape() {
    let (app, _) = app_for(BASE, 100, &[]);
    let aggregate = get(&app, "/.well-known/oauth-protected-resource")
        .await
        .body;
    assert_eq!(aggregate["resource"], format!("{BASE}/mcp"));
    assert_eq!(aggregate["authorization_servers"], json!([BASE]));

    let server_doc = get(&app, "/.well-known/oauth-protected-resource/files/mcp")
        .await
        .body;
    assert_eq!(server_doc["resource"], format!("{BASE}/files/mcp"));
    assert_eq!(server_doc["authorization_servers"], json!([BASE]));
    let legacy = get(&app, "/.well-known/oauth-protected-resource/mcp/files")
        .await
        .body;
    assert_eq!(legacy["resource"], format!("{BASE}/files/mcp"));

    let relay = get(&app, "/.well-known/oauth-protected-resource/relay/mcp")
        .await
        .body;
    assert_eq!(relay["resource"], format!("{BASE}/relay/mcp"));
    assert_eq!(
        relay["authorization_servers"],
        json!([format!("{BASE}/relay")])
    );

    // A passthrough server serves the upstream's document under the gateway's resource URL.
    let passthrough = get(&app, "/.well-known/oauth-protected-resource/upstream/mcp")
        .await
        .body;
    assert_eq!(passthrough["resource"], format!("{BASE}/upstream/mcp"));
    assert_eq!(
        passthrough["authorization_servers"],
        json!(["https://idp.example.test"])
    );
    assert_eq!(passthrough["scopes_supported"], json!(["read"]));

    let unknown = get(&app, "/.well-known/oauth-protected-resource/nope/mcp").await;
    assert!(unknown.status.is_client_error());
    assert_eq!(unknown.body["error"], "invalid_target");
    let foreign = get(&app, "/.well-known/oauth-protected-resource/files/other").await;
    assert_eq!(foreign.body["error"], "invalid_target");

    // The relay's own authorization server metadata names the per server endpoints; a server
    // that authenticates at the gateway has none.
    let relay_as = get(&app, "/.well-known/oauth-authorization-server/relay")
        .await
        .body;
    assert_eq!(relay_as["issuer"], format!("{BASE}/relay"));
    assert_eq!(
        relay_as["authorization_endpoint"],
        format!("{BASE}/relay/authorize")
    );
    assert_eq!(relay_as["token_endpoint"], format!("{BASE}/relay/token"));
    assert_eq!(
        get(&app, "/.well-known/oauth-authorization-server/files")
            .await
            .status,
        StatusCode::NOT_FOUND
    );
}

/// What an anonymous caller is told about a name: status, the headers that vary with the answer
/// and every byte of the body.
fn answer(reply: &Reply) -> (StatusCode, Option<String>, Bytes) {
    let cache = reply
        .headers
        .get(CACHE_CONTROL)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    (reply.status, cache, reply.raw.clone())
}

#[tokio::test]
async fn anonymous_metadata_does_not_tell_an_organization_name_from_an_unused_one() {
    let (app, _) = app_for(BASE, 100, &[]);
    for template in [
        "/.well-known/oauth-protected-resource/{}/mcp",
        "/.well-known/oauth-protected-resource/mcp/{}",
        "/.well-known/oauth-authorization-server/{}",
    ] {
        let private = get(&app, &template.replace("{}", "private-relay")).await;
        let missing = get(&app, &template.replace("{}", "no-such-server")).await;
        assert!(private.status.is_client_error(), "{template}");
        assert_eq!(answer(&private), answer(&missing), "{template}");
    }
    // The toolset form answers the same way for a toolset only an organization could own.
    let private = get(
        &app,
        "/.well-known/oauth-protected-resource/toolset/secret/mcp",
    )
    .await;
    let missing = get(
        &app,
        "/.well-known/oauth-protected-resource/toolset/nope/mcp",
    )
    .await;
    assert_eq!(answer(&private), answer(&missing));
    // A public relay server is still described.
    assert!(
        get(&app, "/.well-known/oauth-protected-resource/relay/mcp")
            .await
            .status
            .is_success()
    );
}

#[tokio::test]
async fn toolsets_are_served_as_gateway_protected_resources() {
    let (app, _) = app_for(BASE, 100, &[]);
    let doc = get(
        &app,
        "/.well-known/oauth-protected-resource/toolset/reports/mcp",
    )
    .await;
    assert!(doc.status.is_success());
    assert_eq!(doc.body["resource"], format!("{BASE}/toolset/reports/mcp"));
    assert_eq!(doc.body["authorization_servers"], json!([BASE]));
}

#[tokio::test]
async fn client_metadata_document_names_the_callback_and_needs_an_https_base() {
    let (app, _) = app_for(BASE, 100, &[]);
    let doc = get(&app, "/oauth/client-metadata.json").await.body;
    assert_eq!(
        doc["client_id"],
        format!("{BASE}/oauth/client-metadata.json")
    );
    assert_eq!(doc["redirect_uris"], json!([format!("{BASE}/callback")]));
    assert_eq!(doc["token_endpoint_auth_method"], "none");
    let (plain, _) = app_for("http://gateway.test", 100, &[]);
    assert_eq!(
        get(&plain, "/oauth/client-metadata.json").await.status,
        StatusCode::SERVICE_UNAVAILABLE
    );
}

#[tokio::test]
async fn jwks_endpoint_publishes_only_public_keys() {
    let (app, rig) = app_for(BASE, 100, &[]);
    let reply = get(&app, "/.well-known/jwks.json").await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(&reply.body, rig.keys.jwks());
    let text = reply.body.to_string();
    assert!(!text.contains("\"d\""), "{text}");
    assert_eq!(reply.body["keys"][0]["kty"], "OKP");
}

/// The signing key source: `shared` for the shared set, `servers` for the active signers' own
/// sets; `asked` records every server id that reached it.
#[derive(Default)]
struct SigningKeys {
    shared: Vec<Value>,
    servers: Vec<(McpServerId, Vec<Value>)>,
    asked: Arc<std::sync::Mutex<Vec<McpServerId>>>,
}

impl SigningKeys {
    fn shared(keys: Vec<Value>) -> SigningKeys {
        SigningKeys {
            shared: keys,
            ..SigningKeys::default()
        }
    }
}

impl UpstreamSigningKeys for SigningKeys {
    fn keys(&self) -> BoxFuture<'_, Vec<Value>> {
        Box::pin(async move { self.shared.clone() })
    }

    fn server_keys(&self, server: McpServerId) -> BoxFuture<'_, Option<Vec<Value>>> {
        Box::pin(async move {
            self.asked.lock().unwrap().push(server);
            self.servers
                .iter()
                .find(|(id, _)| *id == server)
                .map(|(_, keys)| keys.clone())
        })
    }
}

#[tokio::test]
async fn jwks_endpoint_publishes_the_upstream_signing_keys_beside_the_gateway_keys() {
    let rig = rig();
    let upstream_key = json!({"kty": "RSA", "n": "AQAB", "e": "AQAB", "kid": "upstream-1", "alg": "RS256", "use": "sig"});
    let shadowing =
        json!({"kty": "RSA", "n": "AQAB", "e": "AQAB", "kid": "k1", "alg": "RS256", "use": "sig"});
    let service = Arc::new(
        bare_server(&rig, config(BASE), None, Vec::new()).with_upstream_signing_keys(Arc::new(
            SigningKeys::shared(vec![upstream_key.clone(), shadowing]),
        )),
    );
    let (app, rig) = app_around(service, rig, 100, &[], NoSessions);
    let reply = get(&app, "/.well-known/jwks.json").await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(
        reply.body,
        json!({"keys": [rig.keys.jwks()["keys"][0].clone(), upstream_key]}),
        "the gateway key keeps its place and the signing key named k1 is not published"
    );
}

/// An app whose signing key source has the own set `keys` for `server` and `shared` for the
/// shared set; the returned list records the server ids that reached the source.
fn app_with_server_keys(
    server: McpServerId,
    keys: Vec<Value>,
    shared: Vec<Value>,
) -> (Router, Arc<std::sync::Mutex<Vec<McpServerId>>>) {
    let rig = rig();
    let source = SigningKeys {
        shared,
        servers: vec![(server, keys)],
        ..SigningKeys::default()
    };
    let asked = Arc::clone(&source.asked);
    let service = Arc::new(
        bare_server(&rig, config(BASE), None, Vec::new())
            .with_upstream_signing_keys(Arc::new(source)),
    );
    let (app, _) = app_around(service, rig, 100, &[], NoSessions);
    (app, asked)
}

fn rsa_jwk(kid: &str) -> Value {
    json!({"kty": "RSA", "n": "AQAB", "e": "AQAB", "kid": kid, "alg": "RS256", "use": "sig"})
}

#[tokio::test]
async fn a_signer_jwks_route_serves_that_servers_keys_to_a_caller_without_any_credential() {
    let server = McpServerId::new(Ulid::new());
    let keys = vec![
        rsa_jwk("org-current"),
        rsa_jwk("org-next"),
        rsa_jwk("org-retired"),
    ];
    let (app, asked) = app_with_server_keys(server, keys.clone(), Vec::new());
    let reply = get(
        &app,
        &format!("/.well-known/mcp-servers/{server}/jwks.json"),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(reply.body, json!({ "keys": keys }));
    assert_eq!(
        reply
            .headers
            .get(CACHE_CONTROL)
            .map(|v| v.to_str().unwrap()),
        Some("no-store")
    );
    assert_eq!(*asked.lock().unwrap(), [server]);
    // The organization's keys stay out of the shared set, which holds only the platform's keys.
    let shared = get(&app, "/.well-known/jwks.json").await;
    let text = shared.body.to_string();
    assert!(!text.contains("org-current"), "{text}");
}

#[tokio::test]
async fn every_refused_signer_jwks_request_gets_the_same_empty_404_and_a_malformed_id_asks_nobody()
{
    let server = McpServerId::new(Ulid::new());
    let (app, asked) = app_with_server_keys(server, vec![rsa_jwk("org-current")], Vec::new());
    let unknown = McpServerId::new(Ulid::new());
    let refused = [
        // A server the signing key source does not know as an active jwt_signer server: unknown,
        // not a jwt_signer, inactive or deleted all look like this to the route.
        format!("/.well-known/mcp-servers/{unknown}/jwks.json"),
        // Malformed ids.
        "/.well-known/mcp-servers/not-a-server/jwks.json".to_owned(),
        format!("/.well-known/mcp-servers/{server}0/jwks.json"),
        "/.well-known/mcp-servers/%FF%FE/jwks.json".to_owned(),
        "/.well-known/mcp-servers/..%2Fjwks.json/jwks.json".to_owned(),
    ];
    let mut replies = Vec::new();
    for path in &refused {
        replies.push((path, get(&app, path).await));
        // A credential on the request changes nothing: the route has no principal.
        replies.push((
            path,
            call(
                &app,
                "GET",
                path,
                PEER,
                &[("authorization", "Bearer sk-anything")],
                None,
            )
            .await,
        ));
    }
    let first = &replies[0].1;
    assert_eq!(
        first
            .headers
            .get(CACHE_CONTROL)
            .map(|v| v.to_str().unwrap()),
        Some("no-store")
    );
    assert!(first.headers.get(CONTENT_TYPE).is_none());
    for (path, reply) in &replies {
        assert_eq!(reply.status, StatusCode::NOT_FOUND, "{path}");
        assert!(reply.raw.is_empty(), "{path}: {:?}", reply.raw);
        assert_eq!(reply.headers, first.headers, "{path}");
    }
    // Only the well-formed unknown id reached the source; a malformed one never did.
    assert_eq!(*asked.lock().unwrap(), [unknown, unknown]);
}

#[tokio::test]
async fn without_an_authorization_server_the_signer_jwks_route_is_unavailable() {
    let app = litellm_api_http::oauth::unconfigured_router();
    let server = McpServerId::new(Ulid::new());
    let reply = get(
        &app,
        &format!("/.well-known/mcp-servers/{server}/jwks.json"),
    )
    .await;
    assert_eq!(reply.status, StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn introspect_route_needs_a_credential_and_hides_other_users_tokens() {
    let (app, rig) = app_for(BASE, 100, &[]);
    let client = rig
        .registration
        .register(RegistrationRequest {
            redirect_uris: vec![REDIRECT.to_owned()],
            client_name: None,
            software_id: None,
        })
        .await
        .unwrap();
    let record = rig
        .registration
        .resolve_client(&client.client_id.to_string())
        .await
        .unwrap();
    let alice = UserId::new(Ulid::new());
    let issued = rig
        .grants
        .issue(NewGrant {
            user: alice,
            client: &record,
            team: rig.team,
            key: None,
            kind: GrantKind::Mcp,
            scopes: scopes_of(&["mcp"]),
            audience: Url::parse(&format!("{BASE}/mcp")).unwrap(),
        })
        .await
        .unwrap();
    let form = "application/x-www-form-urlencoded";
    let body = || Some((form, format!("token={}", issued.access_token.expose())));
    let alice_text = alice.to_string();

    let anonymous = call(&app, "POST", "/introspect", PEER, &[], body()).await;
    assert_eq!(anonymous.status, StatusCode::UNAUTHORIZED);
    assert_eq!(anonymous.body["error"], "invalid_client");

    let own = call(
        &app,
        "POST",
        "/introspect",
        PEER,
        &[("authorization", "Bearer key"), ("x-user", &alice_text)],
        body(),
    )
    .await;
    assert_eq!(own.status, StatusCode::OK);
    assert_eq!(own.body["active"], true);
    assert_eq!(own.body["sub"], alice_text);
    assert_eq!(own.body["scope"], "mcp");
    assert!(!own.body.to_string().contains(issued.access_token.expose()));

    // Another user learns nothing, not even that the token exists.
    let other = call(
        &app,
        "POST",
        "/introspect",
        PEER,
        &[("authorization", "Bearer key")],
        body(),
    )
    .await;
    assert_eq!(other.body, json!({"active": false}));

    let admin = call(
        &app,
        "POST",
        "/introspect",
        PEER,
        &[("authorization", "Bearer key"), ("x-actor", "platform")],
        body(),
    )
    .await;
    assert_eq!(admin.body["active"], true);
    assert_eq!(admin.body["sub"], alice_text);

    let unknown = call(
        &app,
        "POST",
        "/introspect",
        PEER,
        &[("authorization", "Bearer key"), ("x-actor", "platform")],
        Some((form, "token=not-a-token".to_owned())),
    )
    .await;
    assert_eq!(unknown.body, json!({"active": false}));
}

#[tokio::test]
async fn byok_metadata_and_routes_are_their_own_authorization_server() {
    let (app, _) = app_for(BASE, 100, &[]);
    let issuer = format!("{BASE}/v1/mcp/oauth");
    let doc = get(&app, "/.well-known/oauth-authorization-server/v1/mcp/oauth").await;
    assert_eq!(doc.status, StatusCode::OK);
    assert_eq!(doc.body["issuer"], issuer);
    assert_eq!(
        doc.body["authorization_endpoint"],
        format!("{issuer}/authorize")
    );
    assert_eq!(doc.body["token_endpoint"], format!("{issuer}/token"));
    assert_eq!(
        doc.body["code_challenge_methods_supported"],
        json!(["S256"])
    );
    assert_eq!(
        doc.body["grant_types_supported"],
        json!(["authorization_code"])
    );
    let resource = get(&app, "/v1/mcp/oauth/protected-resource").await;
    assert_eq!(resource.body["resource"], issuer);
    assert_eq!(resource.body["authorization_servers"], json!([issuer]));
}

/// Design A.2 g14 (`/.well-known/oauth-authorization-server/{root_path:path}/v1/mcp/oauth`, after
/// the reference's `byok_prefixed_authorization_server_metadata`): behind a root path, the BYOK
/// document is published under that root, which is the path of `public_base_url` and never comes
/// from the request, and names the rooted issuer. Any other root answers 404, as an unknown
/// server name does.
#[tokio::test]
async fn byok_metadata_under_the_public_base_root_path_names_the_rooted_issuer_and_another_root_is_404()
 {
    let base = format!("{BASE}/litellm");
    let (app, _) = app_for(&base, 100, &[]);
    let issuer = format!("{base}/v1/mcp/oauth");
    let doc = get(
        &app,
        "/.well-known/oauth-authorization-server/litellm/v1/mcp/oauth",
    )
    .await;
    assert_eq!(doc.status, StatusCode::OK, "{}", doc.body);
    assert_eq!(doc.body["issuer"], issuer);
    assert_eq!(
        doc.body["authorization_endpoint"],
        format!("{issuer}/authorize")
    );
    assert_eq!(doc.body["token_endpoint"], format!("{issuer}/token"));
    assert_eq!(
        doc.body["code_challenge_methods_supported"],
        json!(["S256"])
    );
    assert_eq!(
        doc.body["grant_types_supported"],
        json!(["authorization_code"])
    );
    for other in ["other", "litellm/extra", "litellmx"] {
        let path = format!("/.well-known/oauth-authorization-server/{other}/v1/mcp/oauth");
        let refused = get(&app, &path).await;
        let nobody = get(
            &app,
            "/.well-known/oauth-authorization-server/nobody-uses-this",
        )
        .await;
        assert_eq!(refused.status, StatusCode::NOT_FOUND, "{path}");
        assert_eq!(answer(&refused), answer(&nobody), "{path}");
    }
    // The unrooted form keeps its answer.
    let bare = get(&app, "/.well-known/oauth-authorization-server/v1/mcp/oauth").await;
    assert_eq!(bare.status, StatusCode::OK);
    assert_eq!(bare.body["issuer"], issuer);

    // A base without a path has no root: the rooted form is an unknown name.
    let (rootless, _) = app_for(BASE, 100, &[]);
    let path = "/.well-known/oauth-authorization-server/litellm/v1/mcp/oauth";
    let refused = get(&rootless, path).await;
    let nobody = get(
        &rootless,
        "/.well-known/oauth-authorization-server/nobody-uses-this",
    )
    .await;
    assert_eq!(refused.status, StatusCode::NOT_FOUND, "{path}");
    assert_eq!(answer(&refused), answer(&nobody), "{path}");
}

#[tokio::test]
async fn byok_flow_requires_a_login_session_and_answers_token_errors_as_rfc6749() {
    let (app, _) = app_for(BASE, 100, &[]);
    let query = format!(
        "server_id={}&client_id=c&redirect_uri=http%3A%2F%2F127.0.0.1%3A7777%2Fcallback&code_challenge={}&code_challenge_method=S256",
        McpServerId::new(Ulid::new()),
        "a".repeat(43)
    );
    let page = call(
        &app,
        "GET",
        &format!("/v1/mcp/oauth/authorize?{query}"),
        PEER,
        &[],
        None,
    )
    .await;
    assert_eq!(page.status, StatusCode::SEE_OTHER);
    let location = page.headers.get("location").unwrap().to_str().unwrap();
    assert!(location.starts_with("/login?return_to="), "{location}");
    // Without a session a key is never accepted, whatever the form says.
    let form = "application/x-www-form-urlencoded";
    let submitted = call(
        &app,
        "POST",
        "/v1/mcp/oauth/authorize",
        PEER,
        &[],
        Some((form, format!("{query}&csrf=x&api_key=sk-secret-value"))),
    )
    .await;
    assert_eq!(submitted.status, StatusCode::FORBIDDEN);
    assert!(!submitted.headers.contains_key("location"));
    let wrong_grant = call(
        &app,
        "POST",
        "/v1/mcp/oauth/token",
        PEER,
        &[],
        Some((form, "grant_type=password&client_id=c".to_owned())),
    )
    .await;
    assert_eq!(wrong_grant.body["error"], "unsupported_grant_type");
    let missing = call(
        &app,
        "POST",
        "/v1/mcp/oauth/token",
        PEER,
        &[],
        Some((form, "grant_type=authorization_code".to_owned())),
    )
    .await;
    assert_eq!(missing.body["error"], "invalid_request");
}

/// Every session cookie is the login of one user.
struct LoggedIn(UserId);

impl SessionFlows for LoggedIn {
    async fn authenticate(
        &self,
        _: &SecretValue,
        _: Option<&SecretValue>,
        _: Option<&SecretValue>,
        _: bool,
        _: &RequestContext,
    ) -> Result<Actor, AuthError> {
        Ok(Actor {
            subject: Subject {
                caller: Caller::Session { user: self.0 },
                grants: vec![RoleGrant {
                    role: Role::Member,
                    scope: RoleScope::Org(OrgId::new(Ulid::new())),
                }],
            },
            audit_id: "suite".to_owned(),
        })
    }

    async fn logout(&self, _: &SecretValue) -> Result<Option<Url>, SessionError> {
        Ok(None)
    }
}

const SESSION: (&str, &str) = ("cookie", "litellm_session=s1");
const BRIDGE_VERIFIER: &str = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";

fn location(reply: &Reply) -> Url {
    Url::parse(BASE)
        .unwrap()
        .join(reply.headers.get("location").unwrap().to_str().unwrap())
        .unwrap()
}

fn query(url: &Url, name: &str) -> Option<String> {
    url.query_pairs()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.into_owned())
}

#[tokio::test]
async fn bridged_server_authorizes_through_its_own_routes_and_answers_with_envelopes() {
    let user = UserId::new(Ulid::new());
    let (app, rig) = app_with(BASE, 100, &[], LoggedIn(user));
    *rig.upstream.bridge.lock().unwrap() =
        Some(("relay".to_owned(), McpServerId::new(Ulid::new())));
    let registered = call(
        &app,
        "POST",
        "/register",
        PEER,
        &[],
        Some(registration_body()),
    )
    .await;
    let client = registered.body["client_id"].as_str().unwrap().to_owned();
    let challenge = litellm_domain::oauth::pkce::challenge_s256(BRIDGE_VERIFIER);
    let authorize = format!(
        "/relay/authorize?response_type=code&client_id={client}&redirect_uri=http%3A%2F%2F127.0.0.1%3A7777%2Fcallback&state=client-state&code_challenge={challenge}&code_challenge_method=S256"
    );

    // Anonymous: the login redirect, as for any other name.
    let anonymous = get(&app, &authorize).await;
    assert!(location(&anonymous).path().starts_with("/login"));

    // Signed in: the upstream's authorization page, and no gateway connection flow cookie.
    let to_upstream = call(&app, "GET", &authorize, PEER, &[SESSION], None).await;
    assert_eq!(to_upstream.status, StatusCode::SEE_OTHER);
    assert!(to_upstream.headers.get("set-cookie").is_none());
    let upstream = location(&to_upstream);
    assert_eq!(upstream.host_str(), Some("idp.example.test"));
    let state = query(&upstream, "state").unwrap();

    // The upstream's answer reaches the gateway callback, which hands a bridge code to the client.
    let callback =
        format!("/callback?code=upstream-code&state={state}&iss=https%3A%2F%2Fidp.example.test");
    let stranger = get(&app, &callback).await;
    assert_eq!(
        stranger.status,
        StatusCode::FORBIDDEN,
        "no session, no continuation"
    );
    let back = call(&app, "GET", &callback, PEER, &[SESSION], None).await;
    assert_eq!(back.status, StatusCode::SEE_OTHER);
    let back = location(&back);
    assert_eq!(back.host_str(), Some("127.0.0.1"));
    assert_eq!(query(&back, "state").as_deref(), Some("client-state"));
    let code = query(&back, "code").unwrap();
    assert!(code.starts_with("bridge."));

    // The token endpoint, on either route, answers with envelopes and the right headers.
    let form = |code: &str| {
        (
            "application/x-www-form-urlencoded",
            format!(
                "grant_type=authorization_code&client_id={client}&code={code}&redirect_uri=http%3A%2F%2F127.0.0.1%3A7777%2Fcallback&code_verifier={BRIDGE_VERIFIER}"
            ),
        )
    };
    let tokens = call(&app, "POST", "/relay/token", PEER, &[], Some(form(&code))).await;
    assert_eq!(tokens.status, StatusCode::OK, "{}", tokens.body);
    assert_eq!(tokens.headers.get(CACHE_CONTROL).unwrap(), "no-store");
    let access = tokens.body["access_token"].as_str().unwrap();
    let refresh = tokens.body["refresh_token"].as_str().unwrap();
    assert!(access.contains('.') && refresh.contains('.'));
    assert!(!String::from_utf8_lossy(&tokens.raw).contains("upstream-access-1"));
    let replay = call(&app, "POST", "/token", PEER, &[], Some(form(&code))).await;
    assert_eq!(replay.status, StatusCode::BAD_REQUEST);
    assert_eq!(replay.body["error"], "invalid_grant");

    // Refreshing the envelope renews upstream and answers with new envelopes.
    let renewed = call(
        &app,
        "POST",
        "/token",
        PEER,
        &[],
        Some((
            "application/x-www-form-urlencoded",
            format!("grant_type=refresh_token&client_id={client}&refresh_token={refresh}"),
        )),
    )
    .await;
    assert_eq!(renewed.status, StatusCode::OK, "{}", renewed.body);
    assert_ne!(renewed.body["access_token"].as_str().unwrap(), access);
    assert_eq!(
        *rig.upstream.renewed.lock().unwrap(),
        ["upstream-refresh-1".to_owned()]
    );
}

#[tokio::test]
async fn a_server_that_is_not_bridged_keeps_the_aggregate_connection_flow() {
    let user = UserId::new(Ulid::new());
    let (app, rig) = app_with(BASE, 100, &[], LoggedIn(user));
    *rig.upstream.bridge.lock().unwrap() =
        Some(("relay".to_owned(), McpServerId::new(Ulid::new())));
    let client = call(
        &app,
        "POST",
        "/register",
        PEER,
        &[],
        Some(registration_body()),
    )
    .await
    .body["client_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let challenge = litellm_domain::oauth::pkce::challenge_s256(BRIDGE_VERIFIER);
    let authorize = format!(
        "/files/authorize?response_type=code&client_id={client}&redirect_uri=http%3A%2F%2F127.0.0.1%3A7777%2Fcallback&code_challenge={challenge}&code_challenge_method=S256"
    );
    let reply = call(&app, "GET", &authorize, PEER, &[SESSION], None).await;
    assert_eq!(location(&reply).path(), "/authorize/flow");
    assert!(reply.headers.get("set-cookie").is_some());
}

/// The served form of the legacy `POST /v1/mcp/server/{server_id}/oauth-user-credential`
/// (appendix A.2 g14, design 8.10.12 and 8.11.5): the user's own OAuth credential for a server is
/// obtained through the connection flow, `POST /authorize/connect` sending the browser to the
/// server's authorization server and `GET /callback` storing the credential from its answer. The
/// upstream authorization server is the `Upstream` script (vendor boundary).
#[tokio::test]
async fn connect_and_callback_store_the_users_own_server_credential_only_for_the_flow_that_started_it()
 {
    let user = UserId::new(Ulid::new());
    let (app, rig) = app_over_teams(
        rig(),
        BASE,
        100,
        &[],
        LoggedIn(user),
        None,
        vec![team("platform")],
    );
    let server = McpServerId::new(Ulid::new());
    rig.upstream.needs.lock().unwrap().push(server);
    let client = register_client(&app).await;
    let started = call(
        &app,
        "GET",
        &authorize_path("/authorize", &client),
        PEER,
        &[SESSION],
        None,
    )
    .await;
    let cookie = flow_cookie_header(&started);
    let page = call(
        &app,
        "GET",
        "/authorize/flow",
        PEER,
        &[("cookie", cookie.as_str())],
        None,
    )
    .await;
    let html = String::from_utf8_lossy(&page.raw).into_owned();
    assert!(html.contains("/authorize/connect"), "{html}");
    assert!(html.contains(&server.to_string()), "{html}");
    assert!(html.contains("needs authorization"), "{html}");

    let connect_form = |server: &str| {
        (
            "application/x-www-form-urlencoded",
            format!("csrf=c&server={server}"),
        )
    };
    // Without the flow handle, without a server, or for a server the flow does not list, the
    // connection is refused and the upstream is never asked to start.
    let no_handle = call(
        &app,
        "POST",
        "/authorize/connect",
        PEER,
        &[SESSION],
        Some(connect_form(&server.to_string())),
    )
    .await;
    assert_eq!(no_handle.status, StatusCode::FORBIDDEN);
    let no_server = call(
        &app,
        "POST",
        "/authorize/connect",
        PEER,
        &[("cookie", cookie.as_str())],
        Some(("application/x-www-form-urlencoded", "csrf=c".to_owned())),
    )
    .await;
    assert_eq!(no_server.status, StatusCode::BAD_REQUEST);
    let unlisted = call(
        &app,
        "POST",
        "/authorize/connect",
        PEER,
        &[("cookie", cookie.as_str())],
        Some(connect_form(&McpServerId::new(Ulid::new()).to_string())),
    )
    .await;
    assert_eq!(unlisted.status, StatusCode::FORBIDDEN);
    assert!(rig.upstream.started.lock().unwrap().is_empty());

    // The flow's own server: the browser goes to the upstream with a state the gateway parked.
    let connected = call(
        &app,
        "POST",
        "/authorize/connect",
        PEER,
        &[("cookie", cookie.as_str())],
        Some(connect_form(&server.to_string())),
    )
    .await;
    assert_eq!(
        connected.status,
        StatusCode::SEE_OTHER,
        "{}",
        connected.body
    );
    let upstream = location(&connected);
    assert_eq!(upstream.host_str(), Some("idp.example.test"));
    let state = query(&upstream, "state").unwrap();
    assert_eq!(
        *rig.upstream.started.lock().unwrap(),
        [(server, state.clone())]
    );

    // The callback stores nothing without the session, nor for a state this flow never started.
    let callback = format!("/callback?code=upstream-code&state={state}");
    let stranger = get(&app, &callback).await;
    assert_eq!(stranger.status, StatusCode::FORBIDDEN);
    let forged = call(
        &app,
        "GET",
        "/callback?code=upstream-code&state=up-state-forged",
        PEER,
        &[("cookie", cookie.as_str())],
        None,
    )
    .await;
    assert_eq!(forged.status, StatusCode::BAD_REQUEST);
    assert!(rig.upstream.completed.lock().unwrap().is_empty());

    // The upstream's answer for the parked state stores the user's credential and returns the
    // browser to the connection page, which now shows the server connected.
    let back = call(
        &app,
        "GET",
        &callback,
        PEER,
        &[("cookie", cookie.as_str())],
        None,
    )
    .await;
    assert_eq!(back.status, StatusCode::SEE_OTHER, "{}", back.body);
    assert_eq!(location(&back).path(), "/authorize/flow");
    assert_eq!(*rig.upstream.completed.lock().unwrap(), [server]);
    let page = call(
        &app,
        "GET",
        "/authorize/flow",
        PEER,
        &[("cookie", cookie.as_str())],
        None,
    )
    .await;
    let html = String::from_utf8_lossy(&page.raw).into_owned();
    assert!(html.contains("(connected)"), "{html}");

    // The state is spent: a replayed callback stores nothing more.
    let replay = call(
        &app,
        "GET",
        &callback,
        PEER,
        &[("cookie", cookie.as_str())],
        None,
    )
    .await;
    assert_eq!(replay.status, StatusCode::BAD_REQUEST);
    assert_eq!(rig.upstream.completed.lock().unwrap().len(), 1);
}

// ---------------------------------------------------------------------------------------------
// ID-JAG and token exchange over the real routes, with the identity provider played by a script.

const APP_SECRET: &str = "app-secret-7f3a";

/// What the identity provider says about each assertion it was shown.
struct ScriptedIdp {
    answers: std::collections::HashMap<String, Result<VerifiedAssertion, AssertionRefusal>>,
}

impl AssertionVerifier for ScriptedIdp {
    fn verify(
        &self,
        assertion: &SecretValue,
        _: Option<&[String]>,
        _: jiff::Timestamp,
    ) -> BoxFuture<'_, Result<VerifiedAssertion, AssertionRefusal>> {
        let answer = self
            .answers
            .get(assertion.expose())
            .cloned()
            .unwrap_or(Err(AssertionRefusal::Invalid));
        Box::pin(async move { answer })
    }
}

struct FixedPrincipal(Principal);

impl PrincipalDirectory for FixedPrincipal {
    fn mapped(
        &self,
        _: &VerifiedAssertion,
    ) -> BoxFuture<'_, Result<Option<Principal>, OAuthError>> {
        Box::pin(async { Ok(None) })
    }

    fn by_claims(
        &self,
        _: &VerifiedAssertion,
    ) -> BoxFuture<'_, Result<Option<Principal>, OAuthError>> {
        let principal = self.0;
        Box::pin(async move { Ok(Some(principal)) })
    }
}

#[derive(Clone, Default)]
struct Seen(Arc<std::sync::Mutex<std::collections::HashSet<String>>>);

impl litellm_ports::sessions::ReplayGuard for Seen {
    async fn first_use(
        &self,
        id: &str,
        _: jiff::Timestamp,
    ) -> Result<bool, litellm_ports::sessions::SessionStoreError> {
        Ok(self.0.lock().unwrap().insert(id.to_owned()))
    }
}

struct Licensed;

impl litellm_app::license::RuntimeGate for Licensed {
    fn runtime(
        &self,
        _: litellm_domain::license::feature::FeatureId,
        _: &str,
    ) -> litellm_app::license::RuntimeDecision {
        litellm_app::license::RuntimeDecision::Allowed
    }
}

fn assertion_claims(client: &str, jti: &str) -> serde_json::Map<String, Value> {
    let Value::Object(claims) = json!({
        "iss": "https://idp.example.test", "sub": "alice", "aud": BASE, "exp": 1_900_000_000,
        "iat": 1_799_999_000, "jti": jti, "client_id": client,
    }) else {
        panic!()
    };
    claims
}

fn basic(client: &str, secret: &str) -> String {
    use base64::Engine;
    format!(
        "Basic {}",
        base64::engine::general_purpose::STANDARD.encode(format!("{client}:{secret}"))
    )
}

async fn exchange_app() -> (Router, String) {
    let rig = rig();
    let id = rig
        .registration
        .register(RegistrationRequest {
            redirect_uris: vec![REDIRECT.to_owned()],
            client_name: None,
            software_id: None,
        })
        .await
        .unwrap()
        .client_id
        .to_string();
    let verified = |jti: &str| VerifiedAssertion {
        provider: litellm_domain::ids::IdentityProviderId::new(Ulid::new()),
        subject: "alice".to_owned(),
        claims: assertion_claims(&id, jti),
        expires_at: jiff::Timestamp::from_second(1_900_000_000).unwrap(),
    };
    let idp = Arc::new(ScriptedIdp {
        answers: [
            ("idjag-1".to_owned(), Ok(verified("jti-1"))),
            ("idjag-2".to_owned(), Ok(verified("jti-2"))),
            ("subject-1".to_owned(), Ok(verified("jti-s"))),
            ("idp-down".to_owned(), Err(AssertionRefusal::Unavailable)),
        ]
        .into(),
    });
    let principal = FixedPrincipal(Principal {
        user: UserId::new(Ulid::new()),
        team: litellm_domain::ids::TeamId::new(Ulid::new()),
        key: None,
    });
    let service: Arc<dyn IdentityExchange> = Arc::new(ExchangeService::new(
        Arc::clone(&rig.registration),
        Arc::clone(&rig.grants),
        idp,
        Arc::new(principal),
        Seen::default(),
        Arc::new(Licensed),
        vec![ExchangeApp {
            client_id: id.clone(),
            secret: Some(SecretValue::new(APP_SECRET)),
        }],
        Arc::new(rig.clock.clone()),
        config(BASE),
    ));
    let (app, _) = app_over(rig, BASE, 100, &[], NoSessions, Some(service));
    (app, id)
}

fn assertion_form(grant: &str, field: &str, token: &str) -> (&'static str, String) {
    (
        "application/x-www-form-urlencoded",
        format!("grant_type={}&{field}={token}", grant.replace(':', "%3A")),
    )
}

#[tokio::test]
async fn idjag_and_token_exchange_issue_gateway_credentials_through_the_token_route() {
    let (app, client) = exchange_app().await;
    let auth = basic(&client, APP_SECRET);
    let headers = [("authorization", auth.as_str())];
    let jwt_bearer = "urn:ietf:params:oauth:grant-type:jwt-bearer";

    let issued = call(
        &app,
        "POST",
        "/token",
        PEER,
        &headers,
        Some(assertion_form(jwt_bearer, "assertion", "idjag-1")),
    )
    .await;
    assert_eq!(issued.status, StatusCode::OK, "{}", issued.body);
    assert_eq!(issued.body["token_type"], "Bearer");
    assert_eq!(issued.headers.get(CACHE_CONTROL).unwrap(), "no-store");
    assert!(issued.body["access_token"].is_string());
    assert_eq!(issued.body["scope"], "litellm:mcp");

    // The same assertion is not accepted twice.
    let replay = call(
        &app,
        "POST",
        "/token",
        PEER,
        &headers,
        Some(assertion_form(jwt_bearer, "assertion", "idjag-1")),
    )
    .await;
    assert_eq!(replay.status, StatusCode::BAD_REQUEST);
    assert_eq!(replay.body["error"], "invalid_grant");

    // A wrong client secret and an assertion the provider refuses are refused alike per RFC 6749.
    let wrong = basic(&client, "not-the-secret");
    let denied = call(
        &app,
        "POST",
        "/token",
        PEER,
        &[("authorization", wrong.as_str())],
        Some(assertion_form(jwt_bearer, "assertion", "idjag-2")),
    )
    .await;
    assert_eq!(denied.status, StatusCode::UNAUTHORIZED);
    assert_eq!(denied.body["error"], "invalid_client");
    let invalid = call(
        &app,
        "POST",
        "/token",
        PEER,
        &headers,
        Some(assertion_form(jwt_bearer, "assertion", "forged")),
    )
    .await;
    assert_eq!(invalid.body["error"], "invalid_grant");

    // A provider that cannot be reached is a temporary failure.
    let down = call(
        &app,
        "POST",
        "/token",
        PEER,
        &headers,
        Some(assertion_form(jwt_bearer, "assertion", "idp-down")),
    )
    .await;
    assert_eq!(down.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(down.body["error"], "temporarily_unavailable");

    // RFC 8693 on the same route.
    let exchanged = call(
        &app,
        "POST",
        "/token",
        PEER,
        &headers,
        Some(assertion_form(
            "urn:ietf:params:oauth:grant-type:token-exchange",
            "subject_token",
            "subject-1",
        )),
    )
    .await;
    assert_eq!(exchanged.status, StatusCode::OK, "{}", exchanged.body);
    assert_eq!(
        exchanged.body["issued_token_type"],
        "urn:ietf:params:oauth:token-type:access_token"
    );
}

#[tokio::test]
async fn assertion_grants_are_unsupported_where_no_identity_provider_is_configured() {
    let (app, _) = app_for(BASE, 100, &[]);
    let reply = call(
        &app,
        "POST",
        "/token",
        PEER,
        &[("authorization", "Basic YTpi")],
        Some(assertion_form(
            "urn:ietf:params:oauth:grant-type:jwt-bearer",
            "assertion",
            "idjag-1",
        )),
    )
    .await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    assert_eq!(reply.body["error"], "unsupported_grant_type");
}

#[tokio::test]
async fn the_per_server_relay_routes_answer_anonymously_with_rfc6749_errors_and_register_public_clients()
 {
    let (app, _) = app_for(BASE, 100, &[]);
    // `/{s}/register` registers a public client like the aggregate route does.
    let registered = call(
        &app,
        "POST",
        "/relay/register",
        PEER,
        &[],
        Some(registration_body()),
    )
    .await;
    assert_eq!(
        registered.status,
        StatusCode::CREATED,
        "{}",
        registered.body
    );
    let client = registered.body["client_id"].as_str().unwrap().to_owned();

    // The token route needs no gateway credential: a bridge code or a refresh envelope is the
    // credential, and one the gateway did not issue is `invalid_grant`, never a 401.
    for form in [
        format!(
            "grant_type=authorization_code&client_id={client}&code=bridge.not-issued&redirect_uri=http%3A%2F%2F127.0.0.1%3A7777%2Fcallback&code_verifier={}",
            "x".repeat(43)
        ),
        format!("grant_type=refresh_token&client_id={client}&refresh_token=not.an.envelope"),
    ] {
        let reply = call(
            &app,
            "POST",
            "/relay/token",
            PEER,
            &[],
            Some(("application/x-www-form-urlencoded", form)),
        )
        .await;
        assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", reply.body);
        assert_eq!(reply.body["error"], "invalid_grant");
        assert_eq!(reply.headers.get(CACHE_CONTROL).unwrap(), "no-store");
    }
}

#[tokio::test]
async fn a_relay_over_a_confidential_upstream_client_refuses_registration_and_names_no_secret() {
    let (app, rig) = app_for(BASE, 100, &[]);
    rig.upstream
        .confidential
        .lock()
        .unwrap()
        .push("shared_secret_server".to_owned());
    let refused = call(
        &app,
        "POST",
        "/shared_secret_server/register",
        PEER,
        &[],
        Some(registration_body()),
    )
    .await;
    assert_eq!(refused.status, StatusCode::BAD_REQUEST, "{}", refused.body);
    assert_eq!(refused.body["error"], "invalid_client_metadata");
    assert_eq!(
        refused.body["error_description"],
        "the gateway does not share confidential upstream clients"
    );
    assert!(refused.body.get("client_id").is_none() && refused.body.get("client_secret").is_none());
    assert_eq!(refused.headers.get(CACHE_CONTROL).unwrap(), "no-store");
    // Another server's relay, and the aggregate, still register public clients.
    for path in ["/other_server/register", "/register"] {
        let registered = call(&app, "POST", path, PEER, &[], Some(registration_body())).await;
        assert_eq!(registered.status, StatusCode::CREATED, "{path}");
    }
}

#[tokio::test]
async fn the_mcp_session_authorize_alias_is_the_aggregate_authorization_entry() {
    let user = UserId::new(Ulid::new());
    let (app, _) = app_with(BASE, 100, &[], LoggedIn(user));
    let client = call(
        &app,
        "POST",
        "/register",
        PEER,
        &[],
        Some(registration_body()),
    )
    .await
    .body["client_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let challenge = litellm_domain::oauth::pkce::challenge_s256(BRIDGE_VERIFIER);
    let params = format!(
        "?response_type=code&client_id={client}&redirect_uri=http%3A%2F%2F127.0.0.1%3A7777%2Fcallback&code_challenge={challenge}&code_challenge_method=S256"
    );
    let alias = format!("/authorize/mcp-session{params}");

    // A signed in user gets the connection flow of the aggregate, bound to the session.
    let signed_in = call(&app, "GET", &alias, PEER, &[SESSION], None).await;
    assert_eq!(location(&signed_in).path(), "/authorize/flow");
    assert!(signed_in.headers.get("set-cookie").is_some());

    // Without a session the browser logs in and comes back to the alias, as `/authorize` does.
    for path in [alias.clone(), format!("/authorize{params}")] {
        let anonymous = call(&app, "GET", &path, PEER, &[], None).await;
        let to = location(&anonymous);
        assert_eq!(to.path(), "/login", "{path}");
        assert_eq!(query(&to, "return_to").as_deref(), Some(path.as_str()));
    }

    // The same refusals: an unregistered client is an error page, never a redirect.
    let unknown = call(
        &app,
        "GET",
        &alias.replace(&client, "not-a-client"),
        PEER,
        &[SESSION],
        None,
    )
    .await;
    assert!(unknown.status.is_client_error(), "{}", unknown.body);
    assert!(unknown.headers.get("location").is_none());
}

#[tokio::test]
async fn the_connection_page_redirects_only_to_the_configured_console() {
    let base = Url::parse(BASE).unwrap();
    let with_console = |console: Option<&str>| {
        Arc::new(
            OAuthConfig::new(
                base.clone(),
                RedirectPolicy {
                    gateway_origin: base.clone(),
                    trusted_https: Vec::new(),
                    native_callbacks: Vec::new(),
                },
            )
            .with_console(console.map(|url| Url::parse(url).unwrap())),
        )
    };

    // Configured: 302 to the console's own page, whatever the request carries.
    let (app, _) = app_built(
        rig(),
        with_console(Some("https://console.example.test/ui/")),
        100,
        &[],
        NoSessions,
        None,
        Vec::new(),
    );
    for path in [
        "/authorize/flow",
        "/authorize/flow?next=https%3A%2F%2Fevil.example%2F&redirect_uri=https%3A%2F%2Fevil.example%2F",
    ] {
        let reply = call(&app, "GET", path, PEER, &[], None).await;
        assert_eq!(reply.status, StatusCode::FOUND, "{path}");
        assert_eq!(
            reply.headers.get("location").unwrap(),
            "https://console.example.test/ui/authorize/flow",
            "{path}"
        );
        assert_eq!(reply.headers.get(CACHE_CONTROL).unwrap(), "no-store");
    }

    // Not configured, or configured with something that is not a clean http(s) URL: the built-in
    // page answers and nothing redirects.
    let unusable = [
        None,
        Some("ftp://console.example.test/"),
        Some("https://user:secret@console.example.test/"),
        Some("https://console.example.test/?next=elsewhere"),
        Some("https://console.example.test/#fragment"),
    ];
    for console in unusable {
        let cfg = with_console(console);
        assert!(cfg.console_flow_url().is_none(), "{console:?}");
        let (app, _) = app_built(rig(), cfg, 100, &[], NoSessions, None, Vec::new());
        let reply = call(&app, "GET", "/authorize/flow", PEER, &[], None).await;
        assert!(reply.headers.get("location").is_none(), "{console:?}");
    }
}

// ---------------------------------------------------------------------------------------------
// The aggregate authorization code flow over the browser routes: `/authorize`,
// `/authorize/flow`, `/authorize/complete`, then `/token` and `/revoke`.

const FLOW_COOKIE_NAME: &str = "litellm_oauth_flow";
const CLIENT_VERIFIER: &str = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";

fn team(name: &str) -> TeamChoice {
    TeamChoice {
        id: TeamId::new(Ulid::new()),
        name: name.to_owned(),
    }
}

async fn register_client(app: &Router) -> String {
    call(
        app,
        "POST",
        "/register",
        PEER,
        &[],
        Some(registration_body()),
    )
    .await
    .body["client_id"]
        .as_str()
        .unwrap()
        .to_owned()
}

fn authorize_path(prefix: &str, client: &str) -> String {
    let challenge = litellm_domain::oauth::pkce::challenge_s256(CLIENT_VERIFIER);
    format!(
        "{prefix}?response_type=code&client_id={client}&redirect_uri=http%3A%2F%2F127.0.0.1%3A7777%2Fcallback&state=client-state&code_challenge={challenge}&code_challenge_method=S256"
    )
}

/// The `Cookie` request header of the flow handle the authorization route set.
fn flow_cookie_header(reply: &Reply) -> String {
    let set = reply
        .headers
        .get_all("set-cookie")
        .iter()
        .map(|v| v.to_str().unwrap())
        .find(|v| v.starts_with(FLOW_COOKIE_NAME))
        .expect("the authorization route sets the flow cookie");
    let pair = set.split(';').next().unwrap();
    format!("litellm_session=s1; {pair}")
}

fn complete_form(csrf: &str, team: Option<TeamId>) -> (&'static str, String) {
    let mut body = format!("csrf={csrf}");
    if let Some(team) = team {
        body.push_str(&format!("&team={team}"));
    }
    ("application/x-www-form-urlencoded", body)
}

#[tokio::test]
async fn authorize_routes_send_an_anonymous_browser_to_login_and_a_signed_in_one_to_the_connection_page()
 {
    let user = UserId::new(Ulid::new());
    let (app, _) = app_with(BASE, 100, &[], LoggedIn(user));
    let client = register_client(&app).await;
    for route in ["/authorize"] {
        let path = authorize_path(route, &client);
        // Anonymous: the login page, which returns to the very same authorization request.
        let anonymous = get(&app, &path).await;
        assert_eq!(anonymous.status, StatusCode::SEE_OTHER, "{route}");
        let login = location(&anonymous);
        assert_eq!(login.path(), "/login", "{route}");
        assert_eq!(query(&login, "return_to").as_deref(), Some(path.as_str()));
        assert!(anonymous.headers.get("set-cookie").is_none());
        // Signed in: the connection page and a flow handle bound to the browser.
        let signed_in = call(&app, "GET", &path, PEER, &[SESSION], None).await;
        assert_eq!(signed_in.status, StatusCode::SEE_OTHER, "{route}");
        assert_eq!(location(&signed_in).path(), "/authorize/flow", "{route}");
        let cookie = signed_in
            .headers
            .get_all("set-cookie")
            .iter()
            .map(|v| v.to_str().unwrap().to_owned())
            .find(|v| v.starts_with(FLOW_COOKIE_NAME))
            .unwrap_or_default();
        assert!(cookie.contains("HttpOnly"), "{route}: {cookie}");
    }
}

#[tokio::test]
async fn authorize_refuses_an_unregistered_client_and_a_redirect_it_did_not_register_without_redirecting_there()
 {
    let user = UserId::new(Ulid::new());
    let (app, _) = app_with(BASE, 100, &[], LoggedIn(user));
    let client = register_client(&app).await;
    let unknown = call(
        &app,
        "GET",
        &authorize_path("/authorize", "not-a-client"),
        PEER,
        &[SESSION],
        None,
    )
    .await;
    assert_ne!(
        unknown.status,
        StatusCode::SEE_OTHER,
        "no redirect for a stranger"
    );
    assert!(unknown.headers.get("set-cookie").is_none());
    let challenge = litellm_domain::oauth::pkce::challenge_s256(CLIENT_VERIFIER);
    let other_redirect = call(
        &app,
        "GET",
        &format!(
            "/authorize?response_type=code&client_id={client}&redirect_uri=https%3A%2F%2Fevil.example%2Fcb&code_challenge={challenge}&code_challenge_method=S256"
        ),
        PEER,
        &[SESSION],
        None,
    )
    .await;
    assert_ne!(
        other_redirect.status,
        StatusCode::SEE_OTHER,
        "an unregistered redirect is shown as an error, never followed"
    );
    assert!(other_redirect.headers.get("set-cookie").is_none());
    // PKCE is mandatory and only S256.
    let plain = call(
        &app,
        "GET",
        &format!(
            "/authorize?response_type=code&client_id={client}&redirect_uri=http%3A%2F%2F127.0.0.1%3A7777%2Fcallback&code_challenge={challenge}&code_challenge_method=plain"
        ),
        PEER,
        &[SESSION],
        None,
    )
    .await;
    assert!(plain.headers.get("set-cookie").is_none());
    assert!(
        !location_string(&plain).contains("/authorize/flow"),
        "a plain challenge does not open a flow"
    );
}

fn location_string(reply: &Reply) -> String {
    reply
        .headers
        .get("location")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_owned()
}

#[tokio::test]
async fn connection_page_and_complete_issue_a_single_use_code_that_token_exchanges_and_revoke_ends()
{
    let user = UserId::new(Ulid::new());
    let chosen = team("platform");
    let (app, _) = app_over_teams(
        rig(),
        BASE,
        100,
        &[],
        LoggedIn(user),
        None,
        vec![chosen.clone()],
    );
    let client = register_client(&app).await;
    let started = call(
        &app,
        "GET",
        &authorize_path("/authorize", &client),
        PEER,
        &[SESSION],
        None,
    )
    .await;
    let cookie = flow_cookie_header(&started);

    // The connection page answers only the browser that holds the flow handle and a session.
    let blind = call(&app, "GET", "/authorize/flow", PEER, &[SESSION], None).await;
    assert_eq!(blind.status, StatusCode::FORBIDDEN);
    let page = call(
        &app,
        "GET",
        "/authorize/flow",
        PEER,
        &[("cookie", cookie.as_str())],
        None,
    )
    .await;
    assert_eq!(page.status, StatusCode::OK);
    let html = String::from_utf8_lossy(&page.raw).into_owned();
    assert!(html.contains("/authorize/complete"), "{html}");

    // Completing needs the flow handle: without it, and without a session, no code is issued.
    let no_handle = call(
        &app,
        "POST",
        "/authorize/complete",
        PEER,
        &[SESSION],
        Some(complete_form("c", None)),
    )
    .await;
    assert_eq!(no_handle.status, StatusCode::FORBIDDEN);
    assert!(!location_string(&no_handle).contains("code="));
    let flow_only = cookie.split("; ").nth(1).unwrap().to_owned();
    let no_session = call(
        &app,
        "POST",
        "/authorize/complete",
        PEER,
        &[("cookie", flow_only.as_str())],
        Some(complete_form("c", None)),
    )
    .await;
    assert_eq!(no_session.status, StatusCode::FORBIDDEN);
    assert!(!location_string(&no_session).contains("code="));

    // The one team of the user is chosen without a form field: the client gets its code back
    // with its own state and the issuer.
    let done = call(
        &app,
        "POST",
        "/authorize/complete",
        PEER,
        &[("cookie", cookie.as_str())],
        Some(complete_form("c", None)),
    )
    .await;
    assert_eq!(done.status, StatusCode::SEE_OTHER, "{}", done.body);
    let back = location(&done);
    assert_eq!(back.host_str(), Some("127.0.0.1"));
    assert_eq!(query(&back, "state").as_deref(), Some("client-state"));
    assert_eq!(query(&back, "iss").as_deref(), Some(BASE));
    let code = query(&back, "code").unwrap();

    // The flow handle is spent with the code: a second completion issues nothing.
    let again = call(
        &app,
        "POST",
        "/authorize/complete",
        PEER,
        &[("cookie", cookie.as_str())],
        Some(complete_form("c", None)),
    )
    .await;
    assert!(!location_string(&again).contains("code="));

    // A team the user does not belong to is refused and issues nothing (the flow is spent by the
    // attempt, so it runs on a second flow).
    let second = call(
        &app,
        "GET",
        &authorize_path("/authorize", &client),
        PEER,
        &[SESSION],
        None,
    )
    .await;
    let second_cookie = flow_cookie_header(&second);
    let stranger_team = call(
        &app,
        "POST",
        "/authorize/complete",
        PEER,
        &[("cookie", second_cookie.as_str())],
        Some(complete_form("c", Some(TeamId::new(Ulid::new())))),
    )
    .await;
    assert_eq!(stranger_team.status, StatusCode::FORBIDDEN);
    assert!(!location_string(&stranger_team).contains("code="));

    // The code is bound to its verifier and used once. A code is spent by the attempt to redeem
    // it (the store takes it before the verifier is checked), so a wrong verifier burns its code
    // and the right verifier cannot redeem it afterwards; that runs on a code of its own.
    let exchange = |code: &str, verifier: &str| {
        (
            "application/x-www-form-urlencoded",
            format!(
                "grant_type=authorization_code&client_id={client}&code={code}&redirect_uri=http%3A%2F%2F127.0.0.1%3A7777%2Fcallback&code_verifier={verifier}"
            ),
        )
    };
    let third = call(
        &app,
        "GET",
        &authorize_path("/authorize", &client),
        PEER,
        &[SESSION],
        None,
    )
    .await;
    let third_cookie = flow_cookie_header(&third);
    let burned = call(
        &app,
        "POST",
        "/authorize/complete",
        PEER,
        &[("cookie", third_cookie.as_str())],
        Some(complete_form("c", None)),
    )
    .await;
    let burned_code = query(&location(&burned), "code").unwrap();
    let wrong = call(
        &app,
        "POST",
        "/token",
        PEER,
        &[],
        Some(exchange(&burned_code, &"v".repeat(43))),
    )
    .await;
    assert_eq!(wrong.body["error"], "invalid_grant");
    let after_wrong = call(
        &app,
        "POST",
        "/token",
        PEER,
        &[],
        Some(exchange(&burned_code, CLIENT_VERIFIER)),
    )
    .await;
    assert_eq!(after_wrong.body["error"], "invalid_grant");
    let tokens = call(
        &app,
        "POST",
        "/token",
        PEER,
        &[],
        Some(exchange(&code, CLIENT_VERIFIER)),
    )
    .await;
    assert_eq!(tokens.status, StatusCode::OK, "{}", tokens.body);
    let refresh = tokens.body["refresh_token"].as_str().unwrap().to_owned();
    let replay = call(
        &app,
        "POST",
        "/token",
        PEER,
        &[],
        Some(exchange(&code, CLIENT_VERIFIER)),
    )
    .await;
    assert_eq!(replay.body["error"], "invalid_grant");

    // RFC 7009: revoking the refresh token ends the family; a token nobody issued answers the same
    // empty 200, and a request without a token is invalid.
    let form = |body: String| Some(("application/x-www-form-urlencoded", body));
    let refresh_form = |token: &str| {
        form(format!(
            "grant_type=refresh_token&client_id={client}&refresh_token={token}"
        ))
    };
    let renewed = call(&app, "POST", "/token", PEER, &[], refresh_form(&refresh)).await;
    assert_eq!(renewed.status, StatusCode::OK, "{}", renewed.body);
    let live_refresh = renewed.body["refresh_token"].as_str().unwrap().to_owned();
    let unknown = call(
        &app,
        "POST",
        "/revoke",
        PEER,
        &[],
        form("token=never-issued".to_owned()),
    )
    .await;
    assert_eq!(unknown.status, StatusCode::OK);
    assert!(unknown.raw.is_empty());
    let missing = call(&app, "POST", "/revoke", PEER, &[], form(String::new())).await;
    assert_eq!(missing.status, StatusCode::BAD_REQUEST);
    assert_eq!(missing.body["error"], "invalid_request");
    let revoked = call(
        &app,
        "POST",
        "/revoke",
        PEER,
        &[],
        form(format!("token={live_refresh}")),
    )
    .await;
    assert_eq!(revoked.status, StatusCode::OK);
    let after = call(
        &app,
        "POST",
        "/token",
        PEER,
        &[],
        refresh_form(&live_refresh),
    )
    .await;
    assert_eq!(after.status, StatusCode::BAD_REQUEST);
    assert_eq!(after.body["error"], "invalid_grant");
}

#[tokio::test]
async fn complete_without_a_team_issues_no_code_and_asks_a_user_with_several_to_choose() {
    let user = UserId::new(Ulid::new());
    let (first, second) = (team("one"), team("two"));
    for teams in [Vec::new(), vec![first.clone(), second.clone()]] {
        let (app, _) = app_over_teams(rig(), BASE, 100, &[], LoggedIn(user), None, teams);
        let client = register_client(&app).await;
        let started = call(
            &app,
            "GET",
            &authorize_path("/authorize", &client),
            PEER,
            &[SESSION],
            None,
        )
        .await;
        let cookie = flow_cookie_header(&started);
        let reply = call(
            &app,
            "POST",
            "/authorize/complete",
            PEER,
            &[("cookie", cookie.as_str())],
            Some(complete_form("c", None)),
        )
        .await;
        assert!(!location_string(&reply).contains("code="));
        assert_ne!(reply.status, StatusCode::SEE_OTHER, "{}", reply.body);
    }
}

#[tokio::test]
async fn per_server_oauth_routes_register_a_public_client_for_a_named_server_and_refuse_an_unknown_one()
 {
    let user = UserId::new(Ulid::new());
    let (app, rig) = app_with(BASE, 100, &[], LoggedIn(user));
    *rig.upstream.bridge.lock().unwrap() =
        Some(("relay".to_owned(), McpServerId::new(Ulid::new())));
    // `/v1/mcp/server/oauth/{server_id}/register`: the per server registration.
    let registered = call(
        &app,
        "POST",
        "/relay/register",
        PEER,
        &[],
        Some(registration_body()),
    )
    .await;
    assert_eq!(
        registered.status,
        StatusCode::CREATED,
        "{}",
        registered.body
    );
    // `/v1/mcp/server/oauth/{server_id}/authorize`: a name nobody uses answers like the login
    // redirect for an anonymous browser, so the name is not an oracle.
    let client = registered.body["client_id"].as_str().unwrap().to_owned();
    let path = authorize_path("/nobody-uses-this/authorize", &client);
    let anonymous = get(&app, &path).await;
    assert!(location(&anonymous).path().starts_with("/login"));
    let known = get(&app, &authorize_path("/relay/authorize", &client)).await;
    assert!(location(&known).path().starts_with("/login"));
    // `/v1/mcp/server/oauth/{server_id}/token`: an unknown name is the same invalid_grant as a
    // known one, and needs no gateway credential.
    let token = |route: &str| {
        let client = client.clone();
        let app = app.clone();
        let route = route.to_owned();
        async move {
            call(
                &app,
                "POST",
                &route,
                PEER,
                &[],
                Some((
                    "application/x-www-form-urlencoded",
                    format!("grant_type=refresh_token&client_id={client}&refresh_token=a.b"),
                )),
            )
            .await
        }
    };
    let relay = token("/relay/token").await;
    let nobody = token("/nobody-uses-this/token").await;
    assert_eq!(relay.status, nobody.status);
    assert_eq!(relay.body["error"], nobody.body["error"]);
    assert_eq!(relay.body["error"], "invalid_grant");
}

#[tokio::test]
async fn legacy_discovery_paths_describe_the_same_resources_as_the_bare_forms() {
    let (app, _) = app_for(BASE, 100, &[]);
    // Aggregate: the bare, `/mcp` and openid forms all describe the one gateway issuer.
    for path in [
        "/.well-known/oauth-authorization-server",
        "/.well-known/oauth-authorization-server/mcp",
        "/.well-known/openid-configuration",
    ] {
        let doc = get(&app, path).await;
        assert_eq!(doc.status, StatusCode::OK, "{path}");
        assert_eq!(doc.body["issuer"], BASE, "{path}");
        assert_eq!(
            doc.body["authorization_endpoint"],
            format!("{BASE}/authorize")
        );
    }
    for path in [
        "/.well-known/oauth-protected-resource",
        "/.well-known/oauth-protected-resource/mcp",
    ] {
        let doc = get(&app, path).await;
        assert_eq!(doc.status, StatusCode::OK, "{path}");
        assert_eq!(doc.body["resource"], format!("{BASE}/mcp"), "{path}");
    }
    // A relay server: the bare name and both path-appended forms name its own issuer, for the
    // authorization server document and for the protected resource document alike.
    for path in [
        "/.well-known/oauth-authorization-server/relay",
        "/.well-known/oauth-authorization-server/mcp/relay",
        "/.well-known/oauth-authorization-server/relay/mcp",
    ] {
        let doc = get(&app, path).await;
        assert_eq!(doc.status, StatusCode::OK, "{path}");
        assert_eq!(doc.body["issuer"], format!("{BASE}/relay"), "{path}");
        assert_eq!(doc.body["token_endpoint"], format!("{BASE}/relay/token"));
    }
    for path in [
        "/.well-known/oauth-protected-resource/mcp/relay",
        "/.well-known/oauth-protected-resource/relay/mcp",
    ] {
        let doc = get(&app, path).await;
        assert_eq!(doc.status, StatusCode::OK, "{path}");
        assert_eq!(doc.body["resource"], format!("{BASE}/relay/mcp"), "{path}");
        assert_eq!(
            doc.body["authorization_servers"],
            json!([format!("{BASE}/relay")])
        );
    }
    // A server that authenticates at the gateway has no authorization server of its own, in any
    // form, and a name nobody uses answers alike (no oracle).
    for path in [
        "/.well-known/oauth-authorization-server/files",
        "/.well-known/oauth-authorization-server/mcp/files",
        "/.well-known/oauth-authorization-server/files/mcp",
    ] {
        let doc = get(&app, path).await;
        let nobody = get(&app, &path.replace("files", "nobody-uses-this")).await;
        assert_eq!(doc.status, StatusCode::NOT_FOUND, "{path}");
        assert_eq!(answer(&doc), answer(&nobody), "{path}");
    }
    // The key-per-user flow publishes its own document under the same discovery prefix.
    let byok = get(&app, "/.well-known/oauth-authorization-server/v1/mcp/oauth").await;
    assert_eq!(byok.status, StatusCode::OK);
    assert_eq!(
        byok.body["authorization_endpoint"],
        format!("{BASE}/v1/mcp/oauth/authorize")
    );
}

mod cli_login;
mod mcp_client;
