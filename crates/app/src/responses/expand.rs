//! Continuation of a stored Response (design §8.15): the two-layer check of the parent and the
//! expansion of its history. The check here reads without a lock; the admission transaction
//! locks the parent and judges it again, which is what orders a delete against a continuation.

use std::str::FromStr;

use jiff::Timestamp;
use litellm_domain::ids::ResponseId;
use litellm_domain::responses::{
    Access, ItemHash, ResponseProtocol, Viewer, can_access, effective_state,
};
use litellm_domain::state::response::ResponseState;
use litellm_ports::responses::ResponseRow;
use litellm_protocol::responses::{Input, Item};
use serde_json::json;

use super::{ResponseStore, store_error};
use crate::admission::AdmissionFailure;
use crate::auth::Principal;
use crate::error::AppError;

/// The caller as the visibility rules see it.
pub fn viewer_of(p: &Principal) -> Viewer {
    Viewer {
        org: p.org,
        team: p.team,
        user: p.user,
        service_account: p.service_account,
        grants: p.subject.grants.clone(),
    }
}

/// What a viewer who may address an id finds there.
pub(crate) enum Visible {
    /// A resource row, with the state the viewer sees.
    Row(Box<ResponseRow>, ResponseState),
    /// A resource that a call of the viewer is still generating, before it has a row (§8.15).
    InFlight,
}

/// The Responses resource `raw_id` names when `viewer` may address it. Every case the viewer must
/// not tell apart (not an id of ours, missing, another team or owner, deleted, expired, another
/// protocol) is the same `None`.
pub(crate) async fn visible(
    store: &dyn ResponseStore,
    viewer: &Viewer,
    raw_id: &str,
    now: Timestamp,
) -> Result<Option<Visible>, AppError> {
    let Ok(id) = ResponseId::from_str(raw_id) else {
        return Ok(None);
    };
    let Some(row) = store.get(&id).await.map_err(store_error)? else {
        let owner = store.in_flight_owner(&id).await.map_err(store_error)?;
        return Ok(owner
            .filter(|owner| can_access(viewer, owner, ResponseState::InProgress) == Access::Granted)
            .map(|_| Visible::InFlight));
    };
    if row.protocol != ResponseProtocol::Responses {
        return Ok(None);
    }
    let state = effective_state(row.status, row.deleted_at, row.expires_at, now);
    Ok((can_access(viewer, &row.owner, state) == Access::Granted)
        .then(|| Visible::Row(Box::new(row), state)))
}

/// The completed parent `viewer` may continue from. Every case the viewer must not tell apart is
/// the same `PreviousResponseNotFound`; only an authorized viewer of a response that is not
/// completed learns that (`PreviousResponseNotCompleted`).
pub async fn find_parent(
    store: &dyn ResponseStore,
    viewer: &Viewer,
    raw_id: &str,
    now: Timestamp,
) -> Result<ResponseRow, AppError> {
    let found = visible(store, viewer, raw_id, now)
        .await?
        .ok_or(AppError::Admission(
            AdmissionFailure::PreviousResponseNotFound,
        ))?;
    match found {
        Visible::Row(row, ResponseState::Completed) => Ok(*row),
        Visible::Row(..) | Visible::InFlight => Err(AppError::Admission(
            AdmissionFailure::PreviousResponseNotCompleted,
        )),
    }
}

/// The hashes of the history a continuation of `parent` replays: what the parent was given
/// and what it produced (the parent's snapshot is complete, ancestors are not walked).
pub fn history_hashes(parent: &ResponseRow) -> Vec<ItemHash> {
    parent
        .input_snapshot
        .iter()
        .chain(&parent.output_items)
        .copied()
        .collect()
}

/// The request's input as items: a plain string is one user message.
pub fn input_items(input: Option<Input>) -> Result<Vec<Item>, AppError> {
    match input {
        None => Ok(Vec::new()),
        Some(Input::Items(items)) => Ok(items),
        Some(Input::Text(text)) => serde_json::from_value(json!({
            "type": "message",
            "role": "user",
            "content": text,
        }))
        .map(|item| vec![item])
        .map_err(|_| AppError::Internal("the input text cannot be encoded")),
    }
}

/// The history of `parent` followed by `input`: one read of the parent's reference lists and one
/// batch fetch of the items.
pub async fn expand_history(
    store: &dyn ResponseStore,
    parent: &ResponseRow,
    input: Vec<Item>,
) -> Result<Vec<Item>, AppError> {
    let mut items = store
        .load_items(parent.owner.team, &history_hashes(parent))
        .await
        .map_err(store_error)?;
    items.extend(input);
    Ok(items)
}
