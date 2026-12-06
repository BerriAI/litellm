//! `GET /ui/v1/config` (design §8.25.1; plan P10 Task 33): what the login page needs before
//! anyone is signed in, and nothing else. The key set is fixed; no internal configuration, no
//! secret and no organization's private provider is ever in it. The console's page lists are not
//! here: they reach only a signed-in caller, in `GET /admin/v1/me` (user ruling 83).

use std::sync::Arc;

use axum::Router;
use axum::extract::State;
use axum::response::Response;
use axum::routing::get;
use futures_util::future::BoxFuture;
use http::header::{CACHE_CONTROL, CONTENT_TYPE};
use http::{HeaderValue, StatusCode};
use serde_json::json;

use crate::session::json_reply;

/// A sign-in method offered to everyone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoginProviderView {
    pub id: String,
    pub name: String,
    pub kind: String,
}

/// The public view of the gateway for the console's login page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UiConfigView {
    pub theme: Option<String>,
    pub banner: Option<String>,
    pub has_logo: bool,
    pub has_favicon: bool,
    pub default_language: String,
    pub providers: Vec<LoginProviderView>,
    pub bootstrap_initialized: bool,
    pub public_catalog: bool,
    pub data_plane_base_url: String,
}

/// Where the view comes from.
pub trait UiConfigSource: Send + Sync + 'static {
    fn view(&self) -> BoxFuture<'_, Result<UiConfigView, ()>>;
}

/// A source made of a closure.
pub struct FnUiConfig<F>(pub F);

impl<F> UiConfigSource for FnUiConfig<F>
where
    F: Fn() -> BoxFuture<'static, Result<UiConfigView, ()>> + Send + Sync + 'static,
{
    fn view(&self) -> BoxFuture<'_, Result<UiConfigView, ()>> {
        (self.0)()
    }
}

pub fn router<U: UiConfigSource>(source: Arc<U>) -> Router {
    Router::new()
        .route("/ui/v1/config", get(config::<U>))
        .with_state(source)
}

#[utoipa::path(get, path = "/ui/v1/config", tag = "console", responses((status = 200, description = "The public view the login page needs", body = crate::admin::openapi::UiConfigReply), (status = 503, body = crate::admin::openapi::ErrorEnvelope)))]
async fn config<U: UiConfigSource>(State(source): State<Arc<U>>) -> Response {
    let Ok(view) = source.view().await else {
        return json_reply(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({"error": {"code": "unavailable", "message": "the service is unavailable", "details": null}}),
        );
    };
    let body = json!({
        "brand": {
            "theme": view.theme,
            "banner": view.banner,
            "logo_url": view.has_logo.then_some("/ui/v1/logo"),
            "favicon_url": view.has_favicon.then_some("/ui/v1/favicon"),
        },
        "default_language": view.default_language,
        "login": {
            "local": true,
            "providers": view.providers.iter()
                .map(|p| json!({"id": p.id, "name": p.name, "kind": p.kind}))
                .collect::<Vec<_>>(),
        },
        "bootstrap": {"initialized": view.bootstrap_initialized},
        "public_catalog": view.public_catalog,
        "features": {"telemetry": false, "moyai": false},
        "data_plane_base_url": view.data_plane_base_url.trim_end_matches('/'),
    });
    let mut resp = json_reply(StatusCode::OK, &body);
    let headers = resp.headers_mut();
    headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    resp
}
