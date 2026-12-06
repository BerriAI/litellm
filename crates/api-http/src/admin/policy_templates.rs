//! `/admin/v1/policy-templates` (design §8.23.2; plan Task 13b): the built-in templates, the
//! enrichment of a template with names a model discovers, the suggestion of templates, and the test
//! of a template's guardrails. The list and the lookups read the same built-in data. A call that
//! needs a model is made for the caller, and a refusal of it is a `warnings` entry or an error,
//! never an empty success.

use std::io;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use http::{HeaderValue, StatusCode, header};
use litellm_app::policy::templates::{
    EnrichEvent, EnrichRequest, Enriched, PolicyTemplateFlows, SuggestRequest, TemplateError,
};
use litellm_domain::platform::policy::templates::Template;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, json_body};
use super::{ok, shape};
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

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge, keepalive: Duration) -> Router
where
    Au: AdminAuthority,
    S: PolicyTemplateFlows,
{
    Router::new()
        .route("/admin/v1/policy-templates", get(list::<Au, S>))
        .route("/admin/v1/policy-templates/enrich", post(enrich::<Au, S>))
        .route(
            "/admin/v1/policy-templates/enrich/stream",
            post(
                move |state: State<St<Au, S>>, caller: AdminCaller, req: Request| {
                    enrich_stream(state, caller, req, keepalive)
                },
            ),
        )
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
    Ok(ok(&shape(&PolicyTemplateList(
        templates.iter().map(template_view).collect(),
    ))))
}

async fn read<Au: AdminAuthority, S: PolicyTemplateFlows>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let template = st.service.get(&caller.actor, &id)?;
    Ok(ok(&shape(&template_view(&template))))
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

impl From<EnrichBody> for EnrichRequest {
    fn from(body: EnrichBody) -> EnrichRequest {
        EnrichRequest {
            template_id: body.template_id,
            parameters: body.parameters,
            model: body.model,
            competitors: body.competitors,
            instruction: body.instruction,
        }
    }
}

fn enrich_reply(enriched: Enriched) -> PolicyTemplateEnrichReply {
    PolicyTemplateEnrichReply {
        guardrail_definitions: enriched.definitions,
        competitors: enriched.competitors,
        competitor_variations: enriched.variations,
        warnings: enriched.warnings,
    }
}

async fn enrich<Au: AdminAuthority, S: PolicyTemplateFlows>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: EnrichBody = json_body(&parts.headers, body).await?;
    let enriched = st.service.enrich(&caller.actor, body.into()).await?;
    Ok(ok(&shape(&enrich_reply(enriched))))
}

const PING: &[u8] = b": ping\n\n";

/// One event of the enrichment stream. A failure is an `error` event, because the status line is
/// sent before the model has been asked.
fn event_frame(event: &EnrichEvent) -> Bytes {
    let (name, data) = match event {
        EnrichEvent::Status(status) => ("status", json!({"status": status})),
        EnrichEvent::Competitor(name) => ("competitor", json!({"name": name})),
        EnrichEvent::Done(enriched) => ("done", shape(&enrich_reply(enriched.clone()))),
        EnrichEvent::Failed(error) => (
            "error",
            json!({"error": {
                "code": AdminError::from(error.clone()).code(),
                "message": error.to_string(),
            }}),
        ),
    };
    Bytes::from(format!("event: {name}\ndata: {data}\n\n"))
}

/// The events of an enrichment as they happen, with a comment frame every `keepalive` while the
/// model is being waited for. The stream ends when the enrichment has reported its outcome.
fn event_stream(
    events: tokio::sync::mpsc::UnboundedReceiver<EnrichEvent>,
    keepalive: Duration,
) -> BoxStream<'static, Result<Bytes, io::Error>> {
    let ticks = tokio::time::interval_at(tokio::time::Instant::now() + keepalive, keepalive);
    stream::unfold((events, ticks), |(mut events, mut ticks)| async move {
        tokio::select! {
            event = events.recv() => event.map(|event| (Ok(event_frame(&event)), (events, ticks))),
            _ = ticks.tick() => Some((Ok(Bytes::from_static(PING)), (events, ticks))),
        }
    })
    .boxed()
}

async fn enrich_stream<Au: AdminAuthority, S: PolicyTemplateFlows>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    req: Request,
    keepalive: Duration,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: EnrichBody = json_body(&parts.headers, body).await?;
    let request: EnrichRequest = body.into();
    // Ruling 130 and the reference (`_validate_enrichment_request` before `StreamingResponse`):
    // a refusal is answered with the one-shot route's status before the stream opens.
    st.service.check_enrich(&caller.actor, &request)?;
    let (events, received) = tokio::sync::mpsc::unbounded_channel();
    let service = Arc::clone(&st.service);
    let actor = caller.actor;
    tokio::spawn(async move {
        service.enrich_streamed(&actor, request, events).await;
    });
    let mut response = Response::new(Body::from_stream(event_stream(received, keepalive)));
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
    Ok(response)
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
    Ok(ok(&shape(&PolicyTemplateSuggestReply {
        selected_templates: suggestion
            .selected_templates
            .iter()
            .map(|s| SelectedTemplateView {
                template_id: s.template_id.clone(),
                reason: s.reason.clone(),
            })
            .collect(),
        explanation: suggestion.explanation,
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
    Ok(ok(&shape(&PolicyTemplateTestReply {
        overall_action: outcome.overall.as_str().to_owned(),
        results: outcome
            .results
            .iter()
            .map(|r| TemplateTestEntry {
                guardrail_name: r.guardrail.clone(),
                action: r.action.as_str().to_owned(),
                output_text: r.output.clone(),
                details: r.details.clone(),
            })
            .collect(),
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
    #[serde(skip_serializing_if = "Option::is_none")]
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

fn template_view(template: &Template) -> PolicyTemplateView {
    PolicyTemplateView {
        id: template.id.clone(),
        title: template.title.clone(),
        description: template.description.clone(),
        example_sentences: template.example_sentences.clone(),
        icon: template.icon.clone(),
        icon_color: template.icon_color.clone(),
        icon_bg: template.icon_bg.clone(),
        guardrails: template.guardrails.clone(),
        complexity: template.complexity.clone(),
        parameters: template.parameters.clone(),
        llm_enrichment: template.llm_enrichment.as_ref().map(shape),
        guardrail_definitions: template.guardrail_definitions.clone(),
    }
}
