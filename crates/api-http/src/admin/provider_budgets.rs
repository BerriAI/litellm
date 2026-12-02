//! `/admin/v1/provider-budgets` (design §8.11, §8.24.8): the budget of one provider for the
//! platform or for one organization, over a calendar window. A create answers `201`, updates
//! carry `If-Match` with the row's version. `budget_limit` null is an unlimited budget.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::get;
use http::StatusCode;
use litellm_app::admin::provider_budgets::{
    CreateProviderBudget, ProviderBudgetError, ProviderBudgetFlows, ProviderBudgetUpdate,
};
use litellm_domain::ids::{OrgId, ProviderBudgetId};
use litellm_app::admin::provider_budgets::StoredProviderBudget;
use rust_decimal::Decimal;
use serde::Deserialize;
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::{created, no_content, ok, path_id, shape};
use crate::session::PublicEdge;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: ProviderBudgetFlows,
{
    Router::new()
        .route(
            "/admin/v1/provider-budgets",
            get(list::<Au, S>).post(create_budget::<Au, S>),
        )
        .route(
            "/admin/v1/provider-budgets/{id}",
            get(read::<Au, S>).put(put::<Au, S>).delete(remove::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

impl From<ProviderBudgetError> for AdminError {
    fn from(error: ProviderBudgetError) -> AdminError {
        match error {
            ProviderBudgetError::NotFound => AdminError::not_found(),
            ProviderBudgetError::Forbidden => AdminError::forbidden(),
            ProviderBudgetError::InvalidProvider => {
                AdminError::bad_request("`provider` is not valid")
            }
            ProviderBudgetError::InvalidLimit => {
                AdminError::bad_request("`budget_limit` must be greater than zero")
            }
            ProviderBudgetError::InvalidPeriod => AdminError::bad_request(
                "`time_period` is a positive number followed by s, m, h, d or mo",
            ),
            ProviderBudgetError::Duplicate => AdminError::new(
                StatusCode::CONFLICT,
                "duplicate",
                "the scope already has a budget for the provider",
            ),
            ProviderBudgetError::UnknownOrganization => {
                AdminError::bad_request("`owner_org_id` is not an organization")
            }
            ProviderBudgetError::VersionConflict => AdminError::version_conflict(),
            ProviderBudgetError::Unavailable => AdminError::unavailable(),
        }
    }
}

/// A provider budget: the spend limit of one provider over a calendar window.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ProviderBudgetView {
    pub id: String,
    pub owner_org_id: Option<String>,
    pub provider: String,
    pub budget_limit: Option<String>,
    pub time_period: String,
    pub created_at: String,
    pub updated_at: String,
    pub version: u64,
}

fn view_json(budget: &StoredProviderBudget) -> Value {
    shape(&ProviderBudgetView {
        id: budget.id.to_string(),
        owner_org_id: budget.owner_org.map(|org| org.to_string()),
        provider: budget.provider.clone(),
        budget_limit: budget.budget_limit.map(|limit| limit.to_string()),
        time_period: budget.period.to_string(),
        created_at: budget.created_at.to_string(),
        updated_at: budget.updated_at.to_string(),
        version: budget.version,
    })
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = ProviderBudgetCreateBody)]
pub(crate) struct CreateBody {
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    owner_org_id: Option<OrgId>,
    provider: String,
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    budget_limit: Option<Decimal>,
    time_period: String,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = ProviderBudgetPutBody)]
pub(crate) struct PutBody {
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    budget_limit: Option<Decimal>,
    time_period: String,
}

async fn list<Au: AdminAuthority, S: ProviderBudgetFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let budgets = st.service.list(&caller.actor).await?;
    Ok(page.reply(budgets, |budget| budget.id.to_string(), view_json))
}

async fn create_budget<Au: AdminAuthority, S: ProviderBudgetFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: CreateBody = json_body(&parts.headers, body).await?;
    let budget = st
        .service
        .create(
            &caller.actor,
            CreateProviderBudget {
                owner_org: body.owner_org_id,
                provider: body.provider,
                budget_limit: body.budget_limit,
                time_period: body.time_period,
            },
        )
        .await?;
    Ok(created(&view_json(&budget)))
}

async fn read<Au: AdminAuthority, S: ProviderBudgetFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: ProviderBudgetId = path_id(&id)?;
    let budget = st.service.get(&caller.actor, id).await?;
    Ok(ok(&view_json(&budget)))
}

async fn put<Au: AdminAuthority, S: ProviderBudgetFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
    req: Request,
) -> Result<Response, AdminError> {
    let id: ProviderBudgetId = path_id(&id)?;
    let expected = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: PutBody = json_body(&parts.headers, body).await?;
    st.service
        .update(
            &caller.actor,
            id,
            expected,
            ProviderBudgetUpdate {
                budget_limit: body.budget_limit,
                time_period: body.time_period,
            },
        )
        .await?;
    let budget = st.service.get(&caller.actor, id).await?;
    Ok(ok(&view_json(&budget)))
}

async fn remove<Au: AdminAuthority, S: ProviderBudgetFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: ProviderBudgetId = path_id(&id)?;
    st.service.delete(&caller.actor, id).await?;
    Ok(no_content())
}
