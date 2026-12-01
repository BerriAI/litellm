//! `/admin/v1/policy-templates` (design §8.23.2; plan Task 13b): the built-in templates, the
//! enrichment of a template with names a model discovers, the suggestion of templates, and the test
//! of a template's guardrails. The list and the lookups read the same built-in data. A call that
//! needs a model is made for the caller, and a refusal of it is a `warnings` entry or an error,
//! never an empty success.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use http::StatusCode;
use litellm_app::policy::templates::{
    EnrichRequest, PolicyTemplateFlows, SuggestRequest, TemplateError,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, json_body};
use super::ok;
use crate::session::PublicEdge;

impl From<TemplateError> for AdminError {
    fn from(error: TemplateError) -> AdminError {
        match error {
            TemplateError::NotFound => AdminError::not_found(),
            TemplateError::Forbidden => AdminError::forbidden(),
            TemplateError::Invalid(reason) => AdminError::bad_request(reason),
            TemplateError::NoEnrichment => {
                AdminError::bad_request("the template does not support enrichment")
            }
            TemplateError::ToolsUnsupported => AdminError::new(
                StatusCode::BAD_REQUEST,
                "tools_unsupported",
                "the model does not support tool calling",
            ),
            TemplateError::BudgetDenied => AdminError::new(
                StatusCode::PAYMENT_REQUIRED,
                "budget_exceeded",
                "the call to the model was not admitted",
            ),
            TemplateError::Unavailable => AdminError::unavailable(),
        }
    }
}

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: PolicyTemplateFlows,
{
    Router::new()
        .route("/admin/v1/policy-templates", get(list::<Au, S>))
        .route("/admin/v1/policy-templates/enrich", post(enrich::<Au, S>))
        .route("/admin/v1/policy-templates/suggest", post(suggest::<Au, S>))
        .route("/admin/v1/policy-templates/test", post(test::<Au, S>))
        .route("/admin/v1/policy-templates/{id}", get(read::<Au, S>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

type St<Au, S> = Group<Au, S>;

async fn list<Au: AdminAuthority, S: PolicyTemplateFlows>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let templates = st.service.list(&caller.actor)?;
    Ok(ok(&json!(templates)))
}

async fn read<Au: AdminAuthority, S: PolicyTemplateFlows>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let template = st.service.get(&caller.actor, &id)?;
    Ok(ok(&json!(template)))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct EnrichBody {
    template_id: String,
    #[schema(value_type = Object)]
    parameters: Map<String, Value>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    competitors: Option<Vec<String>>,
    #[serde(default)]
    instruction: Option<String>,
}

async fn enrich<Au: AdminAuthority, S: PolicyTemplateFlows>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: EnrichBody = json_body(&parts.headers, body).await?;
    let enriched = st
        .service
        .enrich(
            &caller.actor,
            EnrichRequest {
                template_id: body.template_id,
                parameters: body.parameters,
                model: body.model,
                competitors: body.competitors,
                instruction: body.instruction,
            },
        )
        .await?;
    Ok(ok(&json!({
        "guardrailDefinitions": enriched.definitions,
        "competitors": enriched.competitors,
        "competitor_variations": enriched.variations,
        "warnings": enriched.warnings,
    })))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct SuggestBody {
    #[serde(default)]
    attack_examples: Vec<String>,
    #[serde(default)]
    description: String,
    #[serde(default)]
    model: Option<String>,
}

async fn suggest<Au: AdminAuthority, S: PolicyTemplateFlows>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: SuggestBody = json_body(&parts.headers, body).await?;
    let suggestion = st
        .service
        .suggest(
            &caller.actor,
            SuggestRequest {
                examples: body.attack_examples,
                description: body.description,
                model: body.model,
            },
        )
        .await?;
    Ok(ok(&json!({
        "selected_templates": suggestion
            .selected_templates
            .iter()
            .map(|s| json!({"template_id": s.template_id, "reason": s.reason}))
            .collect::<Vec<_>>(),
        "explanation": suggestion.explanation,
    })))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = PolicyTemplateTestBody)]
pub(crate) struct TestBody {
    #[schema(value_type = Vec<Object>)]
    guardrail_definitions: Vec<Value>,
    text: String,
}

async fn test<Au: AdminAuthority, S: PolicyTemplateFlows>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: TestBody = json_body(&parts.headers, body).await?;
    let outcome = st
        .service
        .test(&caller.actor, &body.guardrail_definitions, &body.text)
        .await?;
    Ok(ok(&json!({
        "overall_action": outcome.overall.as_str(),
        "results": outcome
            .results
            .iter()
            .map(|r| json!({
                "guardrail_name": r.guardrail,
                "action": r.action.as_str(),
                "output_text": r.output,
                "details": r.details,
            }))
            .collect::<Vec<_>>(),
    })))
}

/// A built-in policy template; `parameters` and `guardrailDefinitions` are the template's own
/// JSON documents and `llm_enrichment` is present only for a template a model can enrich.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyTemplateView {
    pub id: String,
    pub title: String,
    pub description: String,
    pub example_sentences: Vec<String>,
    pub icon: String,
    #[serde(rename = "iconColor")]
    pub icon_color: String,
    #[serde(rename = "iconBg")]
    pub icon_bg: String,
    pub guardrails: Vec<String>,
    pub complexity: String,
    #[schema(value_type = Vec<Object>)]
    pub parameters: Vec<Value>,
    #[schema(value_type = Option<Object>)]
    pub llm_enrichment: Option<Value>,
    #[serde(rename = "guardrailDefinitions")]
    #[schema(value_type = Vec<Object>)]
    pub guardrail_definitions: Vec<Value>,
}

/// Every built-in template.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyTemplateList(pub Vec<PolicyTemplateView>);

/// A template with the names a model discovered; a refusal of the model is a `warnings` entry.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyTemplateEnrichReply {
    #[serde(rename = "guardrailDefinitions")]
    #[schema(value_type = Vec<Object>)]
    pub guardrail_definitions: Vec<Value>,
    pub competitors: Vec<String>,
    pub competitor_variations: std::collections::BTreeMap<String, Vec<String>>,
    pub warnings: Vec<String>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SelectedTemplateView {
    pub template_id: String,
    pub reason: String,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyTemplateSuggestReply {
    pub selected_templates: Vec<SelectedTemplateView>,
    pub explanation: String,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct TemplateTestEntry {
    pub guardrail_name: String,
    pub action: String,
    pub output_text: String,
    pub details: String,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyTemplateTestReply {
    pub overall_action: String,
    pub results: Vec<TemplateTestEntry>,
}
