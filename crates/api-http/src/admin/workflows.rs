//! `/admin/v1/workflows/runs` (design §8.11.7, §8.23.14): the reads of workflow runs, their events
//! and their messages for the console. What a caller reads is decided by the use case from its
//! visible scope of the `Workflows` resource; runs are written on `/v1/workflows/runs`.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, State};
use axum::response::Response;
use axum::routing::get;
use http::StatusCode;
use litellm_app::platform::workflows::{
    RunListQuery, WORKFLOW_EVENTS_DEFAULT, WORKFLOW_MESSAGES_DEFAULT, WORKFLOW_RUNS_DEFAULT,
    WorkflowAdminFlows, WorkflowError,
};
use litellm_domain::ids::WorkflowRunId;
use serde::Serialize;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group};
use super::{data_reply, ok, parsed, path_id, shape};
use crate::session::{form_pairs, only};
use crate::workflows::{WorkflowEventView, WorkflowMessageView, WorkflowRunView};

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: crate::session::PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: WorkflowAdminFlows,
{
    Router::new()
        .route("/admin/v1/workflows/runs", get(list_runs::<Au, S>))
        .route("/admin/v1/workflows/runs/{id}", get(read_run::<Au, S>))
        .route(
            "/admin/v1/workflows/runs/{id}/events",
            get(list_events::<Au, S>),
        )
        .route(
            "/admin/v1/workflows/runs/{id}/messages",
            get(list_messages::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

impl From<WorkflowError> for AdminError {
    fn from(error: WorkflowError) -> AdminError {
        let message = error.to_string();
        match error {
            WorkflowError::NotFound => AdminError::not_found(),
            WorkflowError::Forbidden => AdminError::forbidden(),
            WorkflowError::InvalidName | WorkflowError::EmptyUpdate => {
                AdminError::bad_request(&message)
            }
            WorkflowError::InvalidLimit => AdminError::bad_request("`limit` is out of range"),
            WorkflowError::TooLarge => {
                AdminError::new(StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large", &message)
            }
            WorkflowError::Unavailable => AdminError::unavailable(),
        }
    }
}

/// A run with the last event of its log.
#[derive(Serialize, utoipa::ToSchema)]
pub struct WorkflowRunDetailView {
    #[serde(flatten)]
    pub run: WorkflowRunView,
    pub events: Vec<WorkflowEventView>,
}

fn limit_of(raw: &Option<String>, default: u64) -> Result<u64, AdminError> {
    let pairs = form_pairs(raw.as_deref().unwrap_or("").as_bytes());
    match only(&pairs, "limit") {
        Some(text) => parsed(text, "limit"),
        None => Ok(default),
    }
}

fn run_query(raw: &Option<String>) -> Result<RunListQuery, AdminError> {
    let pairs = form_pairs(raw.as_deref().unwrap_or("").as_bytes());
    let statuses = only(&pairs, "status")
        .map(|text| {
            text.split(',')
                .map(|status| status.trim().to_owned())
                .collect()
        })
        .unwrap_or_default();
    Ok(RunListQuery {
        workflow_type: only(&pairs, "workflow_type")
            .filter(|text| !text.is_empty())
            .map(str::to_owned),
        statuses,
        limit: limit_of(raw, WORKFLOW_RUNS_DEFAULT)?,
    })
}

async fn list_runs<Au: AdminAuthority, S: WorkflowAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    RawQuery(raw): RawQuery,
) -> Result<Response, AdminError> {
    let runs = st
        .service
        .read_runs(&caller.actor, run_query(&raw)?)
        .await?;
    Ok(ok(&data_reply(
        runs.iter()
            .map(|run| shape(&WorkflowRunView::of(run)))
            .collect(),
    )))
}

async fn read_run<Au: AdminAuthority, S: WorkflowAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: WorkflowRunId = path_id(&id)?;
    let detail = st.service.read_run(&caller.actor, id).await?;
    Ok(ok(&shape(&WorkflowRunDetailView {
        run: WorkflowRunView::of(&detail.run),
        events: detail
            .latest_event
            .iter()
            .map(WorkflowEventView::of)
            .collect(),
    })))
}

async fn list_events<Au: AdminAuthority, S: WorkflowAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    RawQuery(raw): RawQuery,
) -> Result<Response, AdminError> {
    let id: WorkflowRunId = path_id(&id)?;
    let limit = limit_of(&raw, WORKFLOW_EVENTS_DEFAULT)?;
    let events = st.service.read_events(&caller.actor, id, limit).await?;
    Ok(ok(&data_reply(
        events
            .iter()
            .map(|event| shape(&WorkflowEventView::of(event)))
            .collect(),
    )))
}

async fn list_messages<Au: AdminAuthority, S: WorkflowAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    RawQuery(raw): RawQuery,
) -> Result<Response, AdminError> {
    let id: WorkflowRunId = path_id(&id)?;
    let limit = limit_of(&raw, WORKFLOW_MESSAGES_DEFAULT)?;
    let messages = st.service.read_messages(&caller.actor, id, limit).await?;
    Ok(ok(&data_reply(
        messages
            .iter()
            .map(|message| shape(&WorkflowMessageView::of(message)))
            .collect(),
    )))
}
