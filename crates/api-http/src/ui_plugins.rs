//! The runtime routes of UI plugins (design §8.23.21): `GET /api/plugins`, `GET
//! /api/plugins/auth-token`, `POST /api/plugins/verify-token` and `/plugin-proxy/{plugin}/…`.
//!
//! The first two and the proxy belong to a signed-in caller (a console session or a key); the
//! proxy then needs the platform administrator, which the use case checks before it looks the
//! plugin up. `verify-token` is called by the plugin itself and is authenticated by its key.

use std::sync::Arc;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::{Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use futures_util::future::BoxFuture;
use http::header::{AUTHORIZATION, CONTENT_TYPE, HeaderName, HeaderValue};
use http::request::Parts;
use http::{HeaderMap, Method, StatusCode};
use litellm_app::admin::Actor;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::platform::ui_plugins::{PluginError, ProxyRequest, UiPluginFlows};
use litellm_domain::platform::ui_plugin::{PLUGIN_CLAIM_HEADER, valid_name};
use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};

use crate::admin::error::AdminError;
use crate::admin::extract::{AdminAuthority, AdminCaller, CsrfSubstitute, Group};
use crate::admin::{ok, shape};
use crate::session::{PublicEdge, public_context};

/// The failures `verify-token` counts against the caller's IP, on the throttle every credential
/// check of the gateway shares.
const VERIFY_DENIED: &str = "ui_plugin_token_denied";

/// The state of `verify-token`: the plugin use cases and the IP failure throttle of the gateway's
/// authentication, which a plugin's key guesses count against like any other credential's.
pub(crate) struct PluginSide<P, A> {
    service: Arc<P>,
    ip_gate: Arc<A>,
    edge: PublicEdge,
}

impl<P, A> Clone for PluginSide<P, A> {
    fn clone(&self) -> Self {
        PluginSide {
            service: Arc::clone(&self.service),
            ip_gate: Arc::clone(&self.ip_gate),
            edge: self.edge.clone(),
        }
    }
}

pub fn router<Au, P, A>(auth: Au, service: Arc<P>, edge: PublicEdge, ip_gate: Arc<A>) -> Router
where
    Au: AdminAuthority,
    P: UiPluginFlows,
    A: ApiAuthentication + 'static,
{
    // The methods a plugin's own routes can use; HEAD rides on GET.
    let proxied = || {
        get(proxy::<Au, P>)
            .post(proxy::<Au, P>)
            .put(proxy::<Au, P>)
            .patch(proxy::<Au, P>)
            .delete(proxy::<Au, P>)
    };
    let signed_in = Router::new()
        .route("/api/plugins", get(list_public::<Au, P>))
        .route("/api/plugins/auth-token", get(auth_token::<Au, P>))
        .route("/plugin-proxy/{plugin}", proxied())
        .route("/plugin-proxy/{plugin}/{*path}", proxied())
        .with_state(Group {
            auth,
            service: Arc::clone(&service),
            edge: edge.clone(),
        });
    let plugin_side = Router::new()
        .route("/api/plugins/verify-token", post(verify_token::<P, A>))
        .with_state(PluginSide {
            service,
            ip_gate,
            edge,
        });
    signed_in.merge(plugin_side)
}

impl From<PluginError> for AdminError {
    fn from(error: PluginError) -> AdminError {
        match error {
            PluginError::NotFound => AdminError::not_found(),
            PluginError::Forbidden => AdminError::forbidden(),
            PluginError::BadRequest => AdminError::bad_request("the request is not valid"),
            PluginError::Unauthorized => AdminError::new(
                StatusCode::UNAUTHORIZED,
                "unauthorized",
                "the plugin is not authenticated",
            ),
            PluginError::InvalidToken => AdminError::new(
                StatusCode::UNAUTHORIZED,
                "invalid_token",
                "the token is not valid",
            ),
            // The body never names the plugin's address.
            PluginError::BadGateway => AdminError::new(
                StatusCode::BAD_GATEWAY,
                "bad_gateway",
                "the plugin could not be reached",
            ),
            PluginError::Unavailable => AdminError::unavailable(),
        }
    }
}

/// A plugin as `GET /api/plugins` lists it: never its key.
#[derive(Serialize, utoipa::ToSchema)]
pub struct PublicPluginView {
    pub name: String,
    pub display_name: String,
    pub url: String,
}

/// `{"session_claim": "<sealed identity claim>"}`.
#[derive(Serialize, utoipa::ToSchema)]
pub struct SessionClaimReply {
    pub session_claim: String,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct VerifyTokenBody {
    pub plugin_name: String,
    pub token: String,
}

/// The identity a verified token claims.
#[derive(Serialize, utoipa::ToSchema)]
pub struct IdentityClaimReply {
    pub plugin: String,
    pub user_id: String,
    pub user_role: String,
    pub exp: i64,
}

#[utoipa::path(get, path = "/api/plugins", tag = "ui-plugins", operation_id = "api_plugins_list", responses((status = 200, description = "The enabled plugins", body = Vec<PublicPluginView>), (status = 401, body = crate::admin::openapi::ErrorEnvelope)))]
pub(crate) async fn list_public<Au: AdminAuthority, P: UiPluginFlows>(
    State(st): State<Group<Au, P>>,
    _caller: AdminCaller,
) -> Result<Response, AdminError> {
    let plugins = st.service.public_list().await?;
    let views: Vec<PublicPluginView> = plugins
        .into_iter()
        .map(|plugin| PublicPluginView {
            name: plugin.name,
            display_name: plugin.display_name,
            url: plugin.url.to_string(),
        })
        .collect();
    Ok(ok(&shape(&views)))
}

#[utoipa::path(get, path = "/api/plugins/auth-token", tag = "ui-plugins", operation_id = "api_plugins_auth_token", params(("plugin_name" = String, Query, description = "the plugin the claim is for")), responses((status = 200, body = SessionClaimReply), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
pub(crate) async fn auth_token<Au: AdminAuthority, P: UiPluginFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let pairs = crate::session::form_pairs(req.uri().query().unwrap_or("").as_bytes());
    let plugin = crate::session::only(&pairs, "plugin_name")
        .ok_or_else(|| AdminError::bad_request("`plugin_name` is required"))?;
    let claim = st.service.auth_token(&caller.actor, plugin).await?;
    Ok(ok(&shape(&SessionClaimReply {
        session_claim: claim,
    })))
}

/// The plugin's key from `Authorization: Bearer <key>`.
fn bearer(headers: &HeaderMap) -> Option<SecretValue> {
    let value = headers.get(AUTHORIZATION)?.to_str().ok()?;
    let key = value.strip_prefix("Bearer ")?.trim();
    (!key.is_empty()).then(|| SecretValue::new(key.to_owned()))
}

#[utoipa::path(post, path = "/api/plugins/verify-token", tag = "ui-plugins", operation_id = "api_plugins_verify_token", request_body = VerifyTokenBody, responses((status = 200, body = IdentityClaimReply), (status = 401, body = crate::admin::openapi::ErrorEnvelope), (status = 429, body = crate::admin::openapi::ErrorEnvelope)))]
pub(crate) async fn verify_token<P: UiPluginFlows, A: ApiAuthentication>(
    State(st): State<PluginSide<P, A>>,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let ctx = public_context(&parts, &st.edge, parts.uri.path())
        .map_err(|_| AdminError::internal(&"the request carries no peer address"))?;
    st.ip_gate.check_ip_refused(ctx.client_ip).await?;
    let Some(key) = bearer(&parts.headers) else {
        st.ip_gate
            .count_ip_failure(ctx.client_ip, VERIFY_DENIED)
            .await;
        return Err(PluginError::Unauthorized.into());
    };
    let body: VerifyTokenBody = crate::admin::extract::json_body(&parts.headers, body).await?;
    match st
        .service
        .verify_token(&body.plugin_name, &key, &body.token)
        .await
    {
        Ok(claim) => Ok(ok(&shape(&IdentityClaimReply {
            plugin: claim.plugin,
            user_id: claim.user_id,
            user_role: claim.user_role,
            exp: claim.exp,
        }))),
        Err(error @ (PluginError::Unauthorized | PluginError::InvalidToken)) => {
            st.ip_gate
                .count_ip_failure(ctx.client_ip, VERIFY_DENIED)
                .await;
            Err(error.into())
        }
        Err(other) => Err(other.into()),
    }
}

/// The plugin name and the still-encoded path after it of `/plugin-proxy/{plugin}/{path}`.
fn split_proxy_path(path: &str) -> Option<(&str, &str)> {
    let rest = path.strip_prefix("/plugin-proxy/")?;
    let (plugin, tail) = rest.split_once('/').unwrap_or((rest, ""));
    valid_name(plugin).then_some((plugin, tail))
}

fn header_pairs(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .filter_map(|(name, value)| {
            Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
        })
        .collect()
}

/// Whether a request changes state: anything but a read.
fn is_write(method: &Method) -> bool {
    !matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS)
}

/// A claim standing in for the CSRF token: the caller's own claim for this plugin.
struct ClaimProof<'a, P> {
    service: &'a P,
    plugin: &'a str,
    claim: &'a str,
}

impl<P: UiPluginFlows> CsrfSubstitute for ClaimProof<'_, P> {
    fn proves<'a>(&'a self, actor: &'a Actor) -> BoxFuture<'a, bool> {
        Box::pin(async move {
            self.service
                .authorize_write(actor, self.plugin, self.claim)
                .await
                .is_ok()
        })
    }
}

/// The caller of a proxied request. A write the session cookie authenticates needs the CSRF
/// header like every other cookie-authenticated write, or else the caller's own identity claim for
/// this plugin in `x-litellm-plugin-claim` (never in the URL): the plugin's script cannot read the
/// CSRF cookie of the console, but it was handed a claim. The claim replaces only the CSRF check,
/// inside the authentication: the request keeps its method, its throttle class and every other
/// check. A write with neither is refused, and a cookie alone never authorizes one.
async fn proxy_caller<Au: AdminAuthority, P: UiPluginFlows>(
    st: &Group<Au, P>,
    parts: &Parts,
    plugin: &str,
) -> Result<AdminCaller, AdminError> {
    let claim = parts
        .headers
        .get(PLUGIN_CLAIM_HEADER)
        .and_then(|value| value.to_str().ok())
        .filter(|_| is_write(&parts.method));
    match claim {
        Some(claim) => {
            let proof = ClaimProof {
                service: &*st.service,
                plugin,
                claim,
            };
            st.auth.authenticate_with(parts, Some(&proof)).await
        }
        None => st.auth.authenticate(parts).await,
    }
}

pub(crate) async fn proxy<Au: AdminAuthority, P: UiPluginFlows>(
    State(st): State<Group<Au, P>>,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let (plugin, path) = split_proxy_path(parts.uri.path()).ok_or_else(AdminError::not_found)?;
    let (plugin, path) = (plugin.to_owned(), path.to_owned());
    let caller = proxy_caller(&st, &parts, &plugin).await?;
    let body = to_bytes(body, st.service.max_body_bytes())
        .await
        .map_err(|_| {
            AdminError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "payload_too_large",
                "the body is too large",
            )
        })?;
    let request = ProxyRequest {
        plugin,
        path,
        query: parts.uri.query().map(str::to_owned),
        method: parts.method.as_str().to_owned(),
        headers: header_pairs(&parts.headers),
        body,
    };
    let reply = st.service.proxy(&caller.actor, request).await?;
    let mut response = Response::new(Body::from(reply.body));
    *response.status_mut() = StatusCode::from_u16(reply.status).unwrap_or(StatusCode::BAD_GATEWAY);
    for (name, value) in &reply.headers {
        if let (Ok(name), Ok(value)) = (
            HeaderName::from_bytes(name.as_bytes()),
            HeaderValue::from_str(value),
        ) {
            response.headers_mut().append(name, value);
        }
    }
    if !response.headers().contains_key(CONTENT_TYPE) {
        response.headers_mut().insert(
            CONTENT_TYPE,
            HeaderValue::from_static("application/octet-stream"),
        );
    }
    Ok(response)
}
