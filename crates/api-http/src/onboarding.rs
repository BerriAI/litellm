//! `/onboarding/get_token` and `/onboarding/claim_token` (design §8.23.23; plan Task 28, D21,
//! E-T27-2, E-T27-3): how an invited person trades a link for a password and a session.
//!
//! The legacy field names stay: `invite_link` for the link token of the invitation, and
//! `invitation_link` for the onboarding token `get_token` returned. A legacy `user_id` is accepted
//! and ignored: an invitation creates no user until it is claimed. A source that presents tokens
//! that do not work is throttled like a source that fails passwords, and a store that cannot count
//! refuses the request.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use http::StatusCode;
use http::header::RETRY_AFTER;
use http::request::Parts;
use litellm_app::identity::local::{Blocked, FailureGate};
use litellm_app::identity::onboarding::{OnboardingError, OnboardingFlows};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::json;

use crate::session::{
    PublicEdge, error_reply, form_pairs, internal_error, json_reply, only, public_context,
    read_json, retry_seconds, set_session_cookies,
};

const BODY_LIMIT: usize = 16 * 1024;
const THROTTLE_NAME: &str = "onboarding-token";

pub struct OnboardingState<O, T> {
    pub onboarding: Arc<O>,
    pub throttle: Arc<T>,
    pub edge: PublicEdge,
}

impl<O, T> Clone for OnboardingState<O, T> {
    fn clone(&self) -> Self {
        OnboardingState {
            onboarding: Arc::clone(&self.onboarding),
            throttle: Arc::clone(&self.throttle),
            edge: self.edge.clone(),
        }
    }
}

pub fn router<O, T>(state: OnboardingState<O, T>) -> Router
where
    O: OnboardingFlows,
    T: FailureGate,
{
    Router::new()
        .route("/onboarding/get_token", get(get_token::<O, T>))
        .route("/onboarding/claim_token", post(claim_token::<O, T>))
        .with_state(state)
}

fn blocked_reply(blocked: Blocked) -> Response {
    match blocked {
        Blocked::Banned { retry_after } => {
            let mut resp = error_reply(StatusCode::TOO_MANY_REQUESTS, "throttled");
            resp.headers_mut()
                .insert(RETRY_AFTER, retry_seconds(retry_after).into());
            resp
        }
        Blocked::Unavailable => error_reply(StatusCode::SERVICE_UNAVAILABLE, "unavailable"),
    }
}

/// Whether the failure is a token that did not work, which counts against the source.
fn counts_as_bad_token(error: &OnboardingError) -> bool {
    matches!(
        error,
        OnboardingError::InvalidToken
            | OnboardingError::Expired
            | OnboardingError::AlreadyAccepted
            | OnboardingError::Revoked
    )
}

fn error_response(error: &OnboardingError) -> Response {
    match error {
        OnboardingError::InvalidToken => error_reply(StatusCode::BAD_REQUEST, "invalid_token"),
        OnboardingError::Expired => error_reply(StatusCode::GONE, "invitation_expired"),
        OnboardingError::Revoked => error_reply(StatusCode::GONE, "invitation_revoked"),
        OnboardingError::AlreadyAccepted => error_reply(StatusCode::CONFLICT, "already_accepted"),
        OnboardingError::AccountExists => error_reply(StatusCode::CONFLICT, "account_exists"),
        OnboardingError::SsoUnavailable => error_reply(StatusCode::CONFLICT, "sso_unavailable"),
        OnboardingError::PolicyRequiresSso => error_reply(StatusCode::FORBIDDEN, "sso_required"),
        OnboardingError::LicenseLimit => {
            error_reply(StatusCode::FORBIDDEN, "license_limit_exceeded")
        }
        OnboardingError::Forbidden | OnboardingError::RoleAboveActor => {
            error_reply(StatusCode::FORBIDDEN, "forbidden")
        }
        OnboardingError::NotFound => error_reply(StatusCode::NOT_FOUND, "not_found"),
        OnboardingError::PasswordRejected(rejection) => json_reply(
            StatusCode::BAD_REQUEST,
            &json!({"code": "password_rejected", "message": rejection.to_string()}),
        ),
        OnboardingError::Breached => error_reply(StatusCode::BAD_REQUEST, "password_breached"),
        OnboardingError::InvalidRole
        | OnboardingError::InvalidEmail(_)
        | OnboardingError::InvalidExpiry => error_reply(StatusCode::BAD_REQUEST, "invalid_request"),
        OnboardingError::RateLimited { retry_after } => {
            let mut resp = error_reply(StatusCode::TOO_MANY_REQUESTS, "rate_limited");
            resp.headers_mut()
                .insert(RETRY_AFTER, (*retry_after).into());
            resp
        }
        OnboardingError::DeliveryFailed | OnboardingError::Unavailable => {
            error_reply(StatusCode::SERVICE_UNAVAILABLE, "unavailable")
        }
    }
}

async fn get_token<O: OnboardingFlows, T: FailureGate>(
    State(st): State<OnboardingState<O, T>>,
    parts: Parts,
) -> Response {
    let ctx = match public_context(&parts, &st.edge, "/onboarding/get_token") {
        Ok(ctx) => ctx,
        Err(refused) => return *refused,
    };
    if let Err(blocked) = st.throttle.admit(&ctx, THROTTLE_NAME).await {
        return blocked_reply(blocked);
    }
    let pairs = form_pairs(parts.uri.query().unwrap_or("").as_bytes());
    let Some(link) = only(&pairs, "invite_link") else {
        return error_reply(StatusCode::BAD_REQUEST, "invalid_request");
    };
    match st.onboarding.get_token(&SecretValue::new(link)).await {
        Ok(token) => json_reply(
            StatusCode::OK,
            &json!({
                "token": token.token.expose(),
                "login_url": token.login_url.expose(),
                "expires_at": token.expires_at.to_string(),
            }),
        ),
        Err(error) => {
            if counts_as_bad_token(&error) {
                st.throttle.count_failure(&ctx, THROTTLE_NAME).await;
            }
            error_response(&error)
        }
    }
}

#[derive(Deserialize)]
struct ClaimBody {
    invitation_link: SecretValue,
    password: SecretValue,
}

async fn claim_token<O: OnboardingFlows, T: FailureGate>(
    State(st): State<OnboardingState<O, T>>,
    req: Request,
) -> Response {
    let (parts, body) = req.into_parts();
    let ctx = match public_context(&parts, &st.edge, "/onboarding/claim_token") {
        Ok(ctx) => ctx,
        Err(refused) => return *refused,
    };
    if let Err(blocked) = st.throttle.admit(&ctx, THROTTLE_NAME).await {
        return blocked_reply(blocked);
    }
    let claim: ClaimBody = match read_json(&parts.headers, body, BODY_LIMIT).await {
        Ok(claim) => claim,
        Err(refused) => return *refused,
    };
    match st
        .onboarding
        .claim(claim.invitation_link, claim.password, &ctx)
        .await
    {
        Ok(issued) => {
            let mut resp = json_reply(
                StatusCode::OK,
                &json!({"expires_at": issued.absolute_expires_at.to_string()}),
            );
            match set_session_cookies(&mut resp, &issued, &st.edge.cookies) {
                Ok(()) => resp,
                Err(error) => internal_error(&error),
            }
        }
        Err(error) => {
            if counts_as_bad_token(&error) {
                st.throttle.count_failure(&ctx, THROTTLE_NAME).await;
            }
            error_response(&error)
        }
    }
}
