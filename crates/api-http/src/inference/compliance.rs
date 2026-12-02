//! `POST /compliance/eu-ai-act` and `POST /compliance/gdpr` (design §8.23.22): the stateless checks
//! of one request's guardrail records. Any caller that holds a valid key may call them, as in the
//! reference; they read no store, and the report is a pure function of the body.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::{ConnectInfo, Request, State};
use axum::response::Response;
use axum::routing::post;
use http::request::Parts;
use http::{HeaderValue, StatusCode, header};
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_domain::platform::compliance::{
    CheckResult, ComplianceInput, ComplianceReport, GuardrailRecord, Regulation,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::auth::credentials;
use crate::client_ip::{TrustedProxies, request_context};
use crate::error::ErrorProtocol;
use crate::inference::fail;
use crate::ops::json_response;

const BODY_LIMIT: usize = 1024 * 1024;

pub struct ComplianceApi<A: ApiAuthentication> {
    pub auth: Arc<A>,
    pub trusted_proxies: TrustedProxies,
    pub identity_header_names: Vec<String>,
    pub webhook_header_names: Vec<String>,
}

pub fn router<A>(api: ComplianceApi<A>) -> Router
where
    A: ApiAuthentication + 'static,
{
    Router::new()
        .route("/compliance/eu-ai-act", post(eu_ai_act::<A>))
        .route("/compliance/gdpr", post(gdpr::<A>))
        .with_state(Arc::new(api))
}

/// One check of a report.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ComplianceCheckView {
    pub check_name: String,
    pub article: String,
    pub passed: bool,
    pub detail: String,
}

/// The outcome of the checks of one regulation; `compliant` is true when every check passed.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ComplianceReportView {
    pub compliant: bool,
    pub regulation: String,
    pub checks: Vec<ComplianceCheckView>,
}

impl ComplianceReportView {
    pub fn of(report: &ComplianceReport) -> ComplianceReportView {
        let check = |check: &CheckResult| ComplianceCheckView {
            check_name: check.check_name.to_owned(),
            article: check.article.to_owned(),
            passed: check.passed,
            detail: check.detail.clone(),
        };
        ComplianceReportView {
            compliant: report.compliant,
            regulation: report.regulation.to_owned(),
            checks: report.checks.iter().map(check).collect(),
        }
    }
}

/// The body of a check: the fields of a spend log the rules read. `request_id` names the request
/// and is required; the rules do not use it.
#[derive(Deserialize)]
struct CheckBody {
    #[serde(rename = "request_id")]
    _request_id: String,
    #[serde(default)]
    user_id: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    timestamp: Option<String>,
    #[serde(default)]
    guardrail_information: Option<Vec<Map<String, Value>>>,
}

impl CheckBody {
    fn into_input(self) -> ComplianceInput {
        let record = |entry: Map<String, Value>| GuardrailRecord {
            status: entry
                .get("guardrail_status")
                .and_then(Value::as_str)
                .map(str::to_owned),
            mode: entry.get("guardrail_mode").cloned(),
        };
        ComplianceInput {
            user_id: self.user_id,
            model: self.model,
            timestamp: self.timestamp,
            guardrails: self
                .guardrail_information
                .unwrap_or_default()
                .into_iter()
                .map(record)
                .collect(),
        }
    }
}

fn refusal(status: StatusCode, kind: &str, code: &str, message: &str) -> Response {
    let body = json!({"error": {"message": message, "type": kind, "code": code}});
    private(json_response(status, &body))
}

fn private(mut response: Response) -> Response {
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

fn bad_body() -> Response {
    refusal(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        "invalid_body",
        "the body is not a valid compliance check request",
    )
}

async fn authenticate<A: ApiAuthentication + 'static>(
    api: &ComplianceApi<A>,
    parts: &Parts,
) -> Result<(), Box<Response>> {
    let refused = |error: AppError| Box::new(fail(&error, ErrorProtocol::OpenAi));
    let creds = credentials(&parts.headers).map_err(|error| refused(error.into()))?;
    let peer = parts
        .extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|connected| connected.0)
        .ok_or_else(|| refused(AppError::Internal("the peer address is not available")))?;
    let ctx = request_context(
        parts,
        peer,
        &api.trusted_proxies,
        parts.uri.path(),
        &api.identity_header_names,
        &api.webhook_header_names,
    );
    api.auth
        .authenticate_inference(creds.as_ref(), &ctx)
        .await
        .map(drop)
        .map_err(|error| refused(error.into()))
}

async fn check<A: ApiAuthentication + 'static>(
    api: &ComplianceApi<A>,
    regulation: Regulation,
    req: Request,
) -> Response {
    let (parts, body) = req.into_parts();
    if let Err(response) = authenticate(api, &parts).await {
        return *response;
    }
    let body: CheckBody = match read_body(body).await {
        Ok(body) => body,
        Err(response) => return *response,
    };
    let report = regulation.check(&body.into_input());
    private(json_response(
        StatusCode::OK,
        &crate::admin::shape(&ComplianceReportView::of(&report)),
    ))
}

async fn read_body(body: Body) -> Result<CheckBody, Box<Response>> {
    let bytes = to_bytes(body, BODY_LIMIT).await.map_err(|_| {
        Box::new(refusal(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            "compliance_body_too_large",
            "the body is larger than allowed",
        ))
    })?;
    serde_json::from_slice(&bytes).map_err(|_| Box::new(bad_body()))
}

async fn eu_ai_act<A: ApiAuthentication + 'static>(
    State(api): State<Arc<ComplianceApi<A>>>,
    req: Request,
) -> Response {
    check(&api, Regulation::EuAiAct, req).await
}

async fn gdpr<A: ApiAuthentication + 'static>(
    State(api): State<Arc<ComplianceApi<A>>>,
    req: Request,
) -> Response {
    check(&api, Regulation::Gdpr, req).await
}
