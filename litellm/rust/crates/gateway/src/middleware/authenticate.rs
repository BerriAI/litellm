use axum::{
    Json,
    extract::{MatchedPath, Request, State},
    http::StatusCode,
    middleware::Next,
    response::{IntoResponse, Response},
};
use litellm_gateway_auth::Auth;
use litellm_gateway_auth_core::{AuthzDenial, KeyDenial, PublicDenial};
use litellm_gateway_inference::{Error, Refusal};
use litellm_python_compat::{Value as PyValue, repr::repr};

use crate::{callbacks::budget_check::BUDGET_EXCEEDED_STATUS, host::RustRows};

const MESSAGES: &str = "/v1/messages";
/// `ProxyErrorTypes.auth_error`, the type `_as_proxy_exception` gives an exception that is not
/// already a `ProxyException`.
const AUTH_ERROR: &str = "auth_error";

/// A model the caller's own lists refuse, which admit found before the route, as the proxy does
/// while it authenticates.
#[derive(Clone, Debug)]
pub(crate) struct ModelRefused(pub AuthzDenial);

/// `litellm_gateway_auth::authenticate`, with a `/v1/messages` caller it refuses answered in the
/// Anthropic envelope Python's `ProxyException` handler gives a refusal raised while it
/// authenticates.
pub(crate) async fn authenticate(
    auth: State<Auth<RustRows>>,
    request: Request,
    next: Next,
) -> Response {
    let messages = request
        .extensions()
        .get::<MatchedPath>()
        .is_some_and(|path| path.as_str() == MESSAGES);
    let request_id = request
        .headers()
        .get("x-request-id")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let model_refused = request.extensions().get::<ModelRefused>().cloned();
    let error = match litellm_gateway_auth::authenticate(auth, request, next).await {
        Ok(response) => return response,
        Err(error) if !messages => return error.into_response(),
        Err(error) => error,
    };
    let refusal = match (model_refused, error.raised()) {
        (Some(ModelRefused(denial)), _) => Refusal::model_access(&denial),
        (None, Some(raised)) => raised_refusal(raised),
        (None, None) => Refusal {
            at_authentication: true,
            ..Refusal::new(error.status(), error.to_string())
        },
    };
    let status = refusal.status;
    let refused = Error::Refused(refusal);
    (status, Json(refused.body(request_id.as_deref()))).into_response()
}

/// `_as_proxy_exception` for the exception the auth core says the proxy raises: a
/// `ProxyException` keeps its own status, message and type, an `HTTPException` takes the auth
/// type, and any other exception is a 401 whose message the handler prefixes.
fn raised_refusal(raised: &PublicDenial) -> Refusal {
    let (status, message, kind): (u16, String, &str) = match raised {
        PublicDenial::Proxy {
            status,
            message,
            error_type,
            ..
        } => (*status, message.clone(), (*error_type).into()),
        PublicDenial::Http { status, detail }
        | PublicDenial::InvalidVirtualKey { status, detail } => {
            (*status, detail.clone(), AUTH_ERROR)
        }
        PublicDenial::ModelAccess {
            detail, error_type, ..
        } => (404, detail.clone(), (*error_type).into()),
        PublicDenial::Plain { message }
        | PublicDenial::NoMatchingJwtPublicKey { message }
        | PublicDenial::IdJagNotBearer { message } => {
            (401, format!("Authentication Error, {message}"), AUTH_ERROR)
        }
        PublicDenial::BudgetExceeded(exceeded) => (
            BUDGET_EXCEEDED_STATUS,
            exceeded.message.clone(),
            "budget_exceeded",
        ),
        PublicDenial::TeamNotFound { team_id } => (404, team_not_found(team_id), AUTH_ERROR),
        PublicDenial::KeyNotFound { hash } => (
            401,
            KeyDenial::NotFound { hash: hash.clone() }.to_string(),
            "token_not_found_in_db",
        ),
    };
    Refusal {
        kind: Some(kind.to_owned()),
        at_authentication: true,
        ..Refusal::new(
            StatusCode::from_u16(status).unwrap_or(StatusCode::UNAUTHORIZED),
            message,
        )
    }
}

/// `str` of the detail `TeamNotFoundError` raises with, which `ProxyException` takes as its
/// message.
fn team_not_found(team_id: &str) -> String {
    let message =
        format!("Team doesn't exist in db. Team={team_id}. Create team via `/team/new` call.");
    repr(&PyValue::Dict(vec![(
        PyValue::Str("error".to_owned()),
        PyValue::Str(message),
    )]))
}

#[cfg(test)]
mod tests {
    use litellm_gateway_auth_core::{ErrorType, KeyHash};
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::an_unknown_key(
        PublicDenial::KeyNotFound { hash: KeyHash::new("hash") },
        r#"{"type":"error","error":{"type":"authentication_error","message":"Authentication Error, Invalid API key provided.","litellm_error_type":"token_not_found_in_db"}}"#
    )]
    #[case::a_team_that_is_gone(
        PublicDenial::TeamNotFound { team_id: "t".to_owned() },
        r#"{"type":"error","error":{"type":"not_found_error","message":"{'error': \"Team doesn't exist in db. Team=t. Create team via `/team/new` call.\"}","litellm_error_type":"auth_error"}}"#
    )]
    #[case::a_jwt_no_public_key_matches(
        PublicDenial::NoMatchingJwtPublicKey { message: "no key".to_owned() },
        r#"{"type":"error","error":{"type":"authentication_error","message":"Authentication Error, no key","litellm_error_type":"auth_error"}}"#
    )]
    #[case::a_jwt_team_that_may_not_call_the_model(
        PublicDenial::ModelAccess {
            status: 403,
            detail: "No team has access to the requested model: opus.".to_owned(),
            internal_message: "No team has access to the requested model: opus.".to_owned(),
            error_type: ErrorType::TeamModelAccessDenied,
        },
        r#"{"type":"error","error":{"type":"not_found_error","message":"No team has access to the requested model: opus.","litellm_error_type":"team_model_access_denied"}}"#
    )]
    fn a_denial_the_core_decided_is_answered_as_the_proxys_handler_renders_it(
        #[case] raised: PublicDenial,
        #[case] expected: &str,
    ) {
        let body = Error::Refused(raised_refusal(&raised)).body(None);

        assert_eq!(body.to_string(), expected);
    }
}
