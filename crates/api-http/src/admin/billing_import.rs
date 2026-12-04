//! `/admin/v1/billing-imports` (design §8.7, §13.1; plan P10 Task 46b): the idempotent ledger
//! import of a point-in-time restore. The request must carry `Idempotency-Key`; the route answers
//! only while the gateway runs in maintenance mode, and only for a caller who may
//! `billing:import`. Each record is its own transaction; the reply lists every record's result.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Request, State};
use axum::response::Response;
use axum::routing::post;
use http::StatusCode;
use litellm_app::admin::billing_import::{
    BillingImportError, BillingImportFlows, ImportedOperation,
};
use serde::Deserialize;
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IdempotencyKey, json_body};
use super::ok;
use crate::session::PublicEdge;

pub fn router<Au, B>(auth: Au, service: Arc<B>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    B: BillingImportFlows,
{
    Router::new()
        .route("/admin/v1/billing-imports", post(import::<Au, B>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

impl From<BillingImportError> for AdminError {
    fn from(error: BillingImportError) -> AdminError {
        match error {
            BillingImportError::Admin(failure) => failure.into(),
            BillingImportError::NotInMaintenance => AdminError::new(
                StatusCode::CONFLICT,
                "not_in_maintenance",
                "billing imports run only while the gateway is in maintenance mode",
            ),
            BillingImportError::BatchSize { max } => {
                AdminError::bad_request(&format!("`items` holds 1 to {max} entries"))
            }
        }
    }
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct ImportBody {
    /// Settled operations with their spend events, as an export of the ledger carries them.
    #[schema(value_type = Vec<Object>)]
    items: Vec<ImportedOperation>,
}

/// Imports up to `[admin.limits] bulk_max_items` ledger records, each in its own transaction. A
/// record that exists with the same content is `already_imported`, one whose keys belong to other content is
/// a `conflict` and is not overwritten, one that breaks a price rule is `refused`.
#[utoipa::path(post, path = "/admin/v1/billing-imports", tag = "billing", request_body = ImportBody, params(("Idempotency-Key" = String, Header)), responses((status = 200, description = "One result per record; a replay returns the original", body = crate::admin::openapi::ImportReply), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 409, description = "The gateway is not in maintenance mode", body = crate::admin::openapi::ErrorEnvelope)))]
async fn import<Au: AdminAuthority, B: BillingImportFlows>(
    State(st): State<Group<Au, B>>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    req: Request,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let (parts, body) = req.into_parts();
    let raw: Value = json_body(&parts.headers, body).await?;
    let body: ImportBody = serde_json::from_value(raw.clone())
        .map_err(|_| AdminError::bad_request("the body is not a valid request"))?;
    let reply = st
        .service
        .import(&caller.actor, &idem, &raw, body.items)
        .await?;
    Ok(ok(&reply))
}
