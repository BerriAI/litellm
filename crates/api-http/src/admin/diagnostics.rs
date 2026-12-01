//! Identity provider diagnostics under `/admin/v1/identity-providers/{id}` (design §8.21.14; plan
//! Task 31): `POST test`, `POST jwks/refresh` and `GET debug-login`, with the public
//! `GET /auth/v1/oidc/debug/callback` a debug login returns to. The callback is authenticated by
//! the binding cookie of the browser that started the login and by its one-shot state, and it
//! answers with redacted claims only.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, State};
use axum::response::Response;
use axum::routing::{get, post};
use cookie::time::Duration;
use cookie::{Cookie, SameSite};
use http::StatusCode;
use http::request::Parts;
use litellm_app::identity::diagnostics::{Check, DiagnosticsFlows};
use litellm_app::identity::sso::SsoError;
use litellm_domain::ids::IdentityProviderId;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group};
use super::{ok, path_id, shape};
use crate::session::{
    PublicEdge, append_cookie, error_reply, expire, form_pairs, internal_error, json_reply, only,
    single_cookie,
};

const BINDING_COOKIE: &str = "litellm_oidc_debug_binding";
const BINDING_PATH: &str = "/auth/v1/oidc/debug";
const BINDING_MAX_AGE_S: i64 = 600;

pub fn router<Au, Dg>(auth: Au, service: Arc<Dg>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    Dg: DiagnosticsFlows,
{
    Router::new()
        .route(
            "/admin/v1/identity-providers/{id}/test",
            post(test::<Au, Dg>),
        )
        .route(
            "/admin/v1/identity-providers/{id}/jwks/refresh",
            post(refresh::<Au, Dg>),
        )
        .route(
            "/admin/v1/identity-providers/{id}/debug-login",
            get(debug_login::<Au, Dg>),
        )
        .route(
            "/auth/v1/oidc/debug/callback",
            get(debug_callback::<Au, Dg>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn check_view(check: &Check) -> IdentityCheckView {
    let status = match check.result {
        Ok(()) => "ok".to_owned(),
        Err(kind) => format!("error:{kind}"),
    };
    IdentityCheckView {
        name: check.name.to_owned(),
        status,
    }
}

fn binding_cookie(edge: &PublicEdge, value: &str) -> Cookie<'static> {
    Cookie::build((BINDING_COOKIE, value.to_owned()))
        .http_only(true)
        .secure(edge.cookies.secure)
        .same_site(SameSite::Lax)
        .path(BINDING_PATH)
        .max_age(Duration::seconds(BINDING_MAX_AGE_S))
        .build()
}

async fn test<Au: AdminAuthority, Dg: DiagnosticsFlows>(
    State(st): State<Group<Au, Dg>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: IdentityProviderId = path_id(&id)?;
    let checks = st.service.test(&caller.actor, id).await?;
    Ok(ok(&shape(&IdentityChecksReply {
        checks: checks.iter().map(check_view).collect(),
    })))
}

async fn refresh<Au: AdminAuthority, Dg: DiagnosticsFlows>(
    State(st): State<Group<Au, Dg>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: IdentityProviderId = path_id(&id)?;
    let refreshed = st.service.refresh_jwks(&caller.actor, id).await?;
    Ok(ok(&shape(&check_view(&refreshed))))
}

async fn debug_login<Au: AdminAuthority, Dg: DiagnosticsFlows>(
    State(st): State<Group<Au, Dg>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: IdentityProviderId = path_id(&id)?;
    let started = st.service.debug_start(&caller.actor, id).await?;
    let mut resp = ok(&shape(&DebugLoginReply {
        authorize_url: started.authorize_url.as_str().to_owned(),
    }));
    append_cookie(
        &mut resp,
        &binding_cookie(&st.edge, started.binding.expose()),
    )
    .map_err(|error| AdminError::internal(&error))?;
    Ok(resp)
}

fn failure(error: &SsoError) -> Response {
    match error {
        SsoError::LicenseRequired(_) | SsoError::LicenseLimit => {
            error_reply(StatusCode::FORBIDDEN, "license_required")
        }
        SsoError::Unavailable => error_reply(StatusCode::SERVICE_UNAVAILABLE, "unavailable"),
        _ => error_reply(StatusCode::BAD_REQUEST, "debug_login_failed"),
    }
}

async fn debug_callback<Au: AdminAuthority, Dg: DiagnosticsFlows>(
    State(st): State<Group<Au, Dg>>,
    parts: Parts,
) -> Response {
    let pairs = form_pairs(parts.uri.query().unwrap_or("").as_bytes());
    let (Some(state), Some(code), None) = (
        only(&pairs, "state"),
        only(&pairs, "code"),
        only(&pairs, "error"),
    ) else {
        return error_reply(StatusCode::BAD_REQUEST, "debug_login_failed");
    };
    let held =
        single_cookie(&parts.headers, BINDING_COOKIE).unwrap_or_else(|| SecretValue::new(""));
    let mut resp = match st
        .service
        .debug_callback(state, SecretValue::new(code), &held)
        .await
    {
        Ok(claims) => json_reply(StatusCode::OK, &json!({"claims": claims})),
        Err(error) => failure(&error),
    };
    match append_cookie(&mut resp, &expire(binding_cookie(&st.edge, ""))) {
        Ok(()) => resp,
        Err(error) => internal_error(&error),
    }
}

/// One diagnostic check: `status` is `ok` or `error:<kind>`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct IdentityCheckView {
    pub name: String,
    pub status: String,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct IdentityChecksReply {
    pub checks: Vec<IdentityCheckView>,
}

/// Where a debug login starts; the binding cookie rides on the same response.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct DebugLoginReply {
    pub authorize_url: String,
}
