//! The management authentication reads the identity headers a trusted proxy sets and the headers
//! the authentication webhook may receive, as the inference path does (design §8.21.8): the header
//! names come from the identity providers' configuration, identity headers count only from a
//! trusted peer, and a proxied `POST` keeps a defence against forged cross-site forms.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::Arc;

use axum::extract::ConnectInfo;
use axum::http::request::Parts;
use axum::http::{Request, StatusCode, header};
use axum::response::IntoResponse;
use litellm_api_http::admin::extract::{AdminAuth, AdminAuthority};
use litellm_api_http::client_ip::TrustedProxies;
use litellm_api_http::inference::AuthHeaderNames;
use litellm_api_http::session::{CookieConfig, PublicEdge};
use litellm_app::auth::{ApiCredentials, AuthError, Credentials, Principal, RequestContext};
use litellm_app::identity::api_auth::{ApiAuthentication, McpAuthenticated};
use litellm_app::integrations::Actor;
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::UserId;
use ulid::Ulid;

use super::CookieSessions;

const PROXY_USER: &str = "x-forwarded-user";
const WEBHOOK_HEADER: &str = "x-tenant";

fn actor() -> Actor {
    let user = UserId::new(Ulid::new());
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant {
                role: Role::PlatformAdmin,
                scope: RoleScope::Platform,
            }],
        },
        audit_id: user.to_string(),
    }
}

/// Authenticates a call from what the request context carries: the proxy's user header (no
/// credential) or a bearer token with the webhook's tenant header. It never looks at the raw
/// request, so it only passes when the management side collected the headers into the context.
struct ContextAuth(Actor);

impl ApiAuthentication for ContextAuth {
    async fn authenticate_inference(
        &self,
        _creds: Option<&Credentials>,
        _ctx: &RequestContext,
    ) -> Result<Arc<Principal>, AuthError> {
        Err(AuthError::Unauthenticated)
    }

    async fn authenticate_admin(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
    ) -> Result<Actor, AuthError> {
        let proxied = ctx.identity_headers.contains_key(PROXY_USER);
        let hooked = creds.is_some() && ctx.webhook_headers.contains_key(WEBHOOK_HEADER);
        if proxied || hooked {
            Ok(self.0.clone())
        } else {
            Err(AuthError::Unauthenticated)
        }
    }

    async fn authenticate_mcp(
        &self,
        _: &ApiCredentials,
        _: &RequestContext,
    ) -> Result<McpAuthenticated, AuthError> {
        Err(AuthError::Unauthenticated)
    }
}

struct Names;

impl AuthHeaderNames for Names {
    fn identity(&self) -> Vec<String> {
        vec![PROXY_USER.to_owned()]
    }

    fn webhook(&self) -> Vec<String> {
        vec![WEBHOOK_HEADER.to_owned()]
    }
}

fn auth(named: bool) -> AdminAuth<ContextAuth, CookieSessions> {
    let auth = AdminAuth::new(
        Arc::new(ContextAuth(actor())),
        Arc::new(CookieSessions(BTreeMap::new())),
        PublicEdge {
            trusted_proxies: TrustedProxies {
                cidrs: vec!["10.0.0.0/8".parse().unwrap()],
                xff_hops: 1,
            },
            cookies: CookieConfig {
                secure: false,
                domain: None,
            },
        },
    );
    if named {
        auth.with_header_names(Arc::new(Names))
    } else {
        auth
    }
}

fn parts(peer: &str, method: &str, headers: &[(&str, &str)]) -> Parts {
    let mut builder = Request::builder().method(method).uri("/admin/v1/teams");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let mut req = builder.body(()).unwrap();
    req.extensions_mut()
        .insert(ConnectInfo(peer.parse::<SocketAddr>().unwrap()));
    req.into_parts().0
}

fn status(result: Result<litellm_api_http::admin::extract::AdminCaller, impl IntoResponse>) -> u16 {
    match result {
        Ok(_) => 200,
        Err(error) => error.into_response().status().as_u16(),
    }
}

#[tokio::test]
async fn a_trusted_proxy_identity_header_authenticates_a_management_read() {
    let ok = auth(true)
        .authenticate(&parts("10.1.2.3:4000", "GET", &[(PROXY_USER, "u")]))
        .await;
    let caller = ok.expect("the identity header names the caller");
    assert!(caller.ctx.trusted_peer);
    assert!(caller.ctx.identity_headers.contains_key(PROXY_USER));
}

#[tokio::test]
async fn an_identity_header_from_an_untrusted_peer_is_ignored() {
    let result = auth(true)
        .authenticate(&parts("203.0.113.9:4000", "GET", &[(PROXY_USER, "u")]))
        .await;
    assert_eq!(status(result), StatusCode::UNAUTHORIZED.as_u16());
}

#[tokio::test]
async fn without_configured_header_names_the_identity_header_is_ignored() {
    let result = auth(false)
        .authenticate(&parts("10.1.2.3:4000", "GET", &[(PROXY_USER, "u")]))
        .await;
    assert_eq!(status(result), StatusCode::UNAUTHORIZED.as_u16());
}

#[tokio::test]
async fn a_proxied_post_must_declare_json() {
    let form = auth(true)
        .authenticate(&parts(
            "10.1.2.3:4000",
            "POST",
            &[
                (PROXY_USER, "u"),
                (
                    header::CONTENT_TYPE.as_str(),
                    "application/x-www-form-urlencoded",
                ),
            ],
        ))
        .await;
    assert_eq!(status(form), StatusCode::UNSUPPORTED_MEDIA_TYPE.as_u16());
    let bare = auth(true)
        .authenticate(&parts("10.1.2.3:4000", "POST", &[(PROXY_USER, "u")]))
        .await;
    assert_eq!(status(bare), StatusCode::UNSUPPORTED_MEDIA_TYPE.as_u16());
    let json = auth(true)
        .authenticate(&parts(
            "10.1.2.3:4000",
            "POST",
            &[
                (PROXY_USER, "u"),
                (header::CONTENT_TYPE.as_str(), "application/json"),
            ],
        ))
        .await;
    assert_eq!(status(json), 200);
    let put = auth(true)
        .authenticate(&parts("10.1.2.3:4000", "DELETE", &[(PROXY_USER, "u")]))
        .await;
    assert_eq!(
        status(put),
        200,
        "a non-form method needs a preflight anyway"
    );
}

#[tokio::test]
async fn the_webhook_header_allowlist_reaches_the_management_authentication() {
    let hooked = auth(true)
        .authenticate(&parts(
            "203.0.113.9:4000",
            "GET",
            &[
                ("authorization", "Bearer opaque-token"),
                (WEBHOOK_HEADER, "t1"),
            ],
        ))
        .await;
    assert_eq!(status(hooked), 200, "webhook headers come from any peer");
    let unnamed = auth(false)
        .authenticate(&parts(
            "203.0.113.9:4000",
            "GET",
            &[
                ("authorization", "Bearer opaque-token"),
                (WEBHOOK_HEADER, "t1"),
            ],
        ))
        .await;
    assert_eq!(status(unnamed), StatusCode::UNAUTHORIZED.as_u16());
}
