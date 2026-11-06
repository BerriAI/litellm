//! The read side of stored Responses (design §8.15, §8.18.4.2): `GET`, `DELETE` and
//! `GET .../input_items`. All three address a resource through the one visibility rule of
//! [`visible`]: an id the caller may not address, whatever the reason, is the same
//! [`AppError::NotFound`]. Only a caller that passed the rule is counted in its request rate
//! (rpm only, no operation, §8.18.3) and may learn that a resource is still generating.

use std::sync::Arc;

use litellm_domain::admission::headers::RateLimitHeaders;
use litellm_domain::ids::ResponseId;
use litellm_domain::state::response::ResponseState;
use litellm_ports::responses::{DeleteOutcome, ResponseRow};
use litellm_protocol::Nullable;
use litellm_protocol::responses::{InputItemsPage, Item};
use serde_json::{Value, json};

use super::expand::{viewer_of, visible};
use super::store_error;
use crate::admission::AdmissionShape;
use crate::auth::Principal;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::PipelineServices;
use crate::inference::count_tokens::counted_in_rate;

const MIN_LIMIT: usize = 1;
const MAX_LIMIT: usize = 100;
const DEFAULT_LIMIT: usize = 20;
const OBJECT_DELETED: &str = "response.deleted";

/// An answer and the rate-limit headers of the caller's scopes.
#[derive(Debug, Clone)]
pub struct Read<T> {
    pub body: T,
    pub ratelimit: RateLimitHeaders,
}

/// The order of an item listing; `Desc` (newest first) is the default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    Asc,
    Desc,
}

/// The query of `GET .../input_items`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ItemsQuery {
    pub after: Option<String>,
    pub before: Option<String>,
    pub limit: usize,
    pub order: Order,
    pub include: Vec<String>,
}

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

impl ItemsQuery {
    /// Reads the raw query string. Unknown parameters are ignored; a known one that is out of
    /// range is a 400. The values are the ASCII tokens the endpoint takes, so they are not
    /// percent-decoded.
    pub fn parse(query: Option<&str>) -> Result<ItemsQuery, AppError> {
        let mut parsed = ItemsQuery {
            after: None,
            before: None,
            limit: DEFAULT_LIMIT,
            order: Order::Desc,
            include: Vec::new(),
        };
        let pairs = query
            .unwrap_or_default()
            .split('&')
            .filter(|pair| !pair.is_empty())
            .map(|pair| pair.split_once('=').unwrap_or((pair, "")));
        for (name, value) in pairs {
            match name {
                "after" => parsed.after = Some(value.to_owned()),
                "before" => parsed.before = Some(value.to_owned()),
                "limit" => {
                    parsed.limit = value
                        .parse::<usize>()
                        .ok()
                        .filter(|limit| (MIN_LIMIT..=MAX_LIMIT).contains(limit))
                        .ok_or_else(|| invalid("limit must be between 1 and 100"))?;
                }
                "order" => {
                    parsed.order = match value {
                        "asc" => Order::Asc,
                        "desc" => Order::Desc,
                        _ => return Err(invalid("order must be asc or desc")),
                    };
                }
                "include" | "include[]" | "include%5B%5D" => parsed.include.push(value.to_owned()),
                _ => {}
            }
        }
        Ok(parsed)
    }
}

/// The read use cases over the services of the call pipeline.
pub struct ResponsesRead<A: ApiAuthentication> {
    svc: Arc<PipelineServices<A>>,
}

impl<A: ApiAuthentication + 'static> ResponsesRead<A> {
    pub fn new(svc: Arc<PipelineServices<A>>) -> ResponsesRead<A> {
        ResponsesRead { svc }
    }

    /// The row `raw_id` names when `p` may address it, with the state `p` sees.
    async fn addressed(
        &self,
        p: &Principal,
        raw_id: &str,
    ) -> Result<(ResponseRow, ResponseState), AppError> {
        visible(
            &*self.svc.responses.store,
            &viewer_of(p),
            raw_id,
            self.svc.clock.now(),
        )
        .await?
        .ok_or(AppError::NotFound)
    }

    /// `GET /v1/responses/{id}`: the stored resource as the client saw it, with its failure or
    /// incomplete reason and the part of the output that was delivered.
    pub async fn get(&self, p: &Principal, raw_id: &str) -> Result<Read<Value>, AppError> {
        let (row, state) = self.addressed(p, raw_id).await?;
        let (body, ratelimit) = counted_in_rate(
            &*self.svc,
            p,
            AdmissionShape::OWNED_READ,
            row.model_group,
            self.resource(&row, state),
        )
        .await?;
        Ok(Read { body, ratelimit })
    }

    async fn resource(&self, row: &ResponseRow, state: ResponseState) -> Result<Value, AppError> {
        if !state.is_readable() {
            return Err(AppError::ResourceNotReady);
        }
        let store = &*self.svc.responses.store;
        let team = row.owner.team;
        let sealed = row.envelope.as_ref().ok_or(AppError::Internal(
            "a stored terminal response has no envelope",
        ))?;
        let mut body = store
            .open_envelope(team, &row.id, sealed)
            .await
            .map_err(store_error)?;
        let output = store
            .load_items(team, &row.output_items)
            .await
            .map_err(store_error)?;
        let object = body.as_object_mut().ok_or(AppError::Internal(
            "a stored response envelope is not an object",
        ))?;
        object.insert("id".to_owned(), json!(row.id.to_string()));
        object.insert("object".to_owned(), json!("response"));
        object.insert(
            "output".to_owned(),
            serde_json::to_value(&output)
                .map_err(|_| AppError::Internal("the output cannot be encoded"))?,
        );
        Ok(body)
    }

    /// `DELETE /v1/responses/{id}`: a soft delete that forbids reads and new references at once.
    pub async fn delete(&self, p: &Principal, raw_id: &str) -> Result<Read<Value>, AppError> {
        let (row, state) = self.addressed(p, raw_id).await?;
        if !state.is_readable() {
            return Err(AppError::ResourceNotReady);
        }
        let (body, ratelimit) = counted_in_rate(
            &*self.svc,
            p,
            AdmissionShape::OWNED_READ,
            row.model_group,
            self.remove(p, row.id),
        )
        .await?;
        Ok(Read { body, ratelimit })
    }

    async fn remove(&self, p: &Principal, id: ResponseId) -> Result<Value, AppError> {
        let outcome = self
            .svc
            .responses
            .store
            .delete(&id, &viewer_of(p), self.svc.clock.now())
            .await
            .map_err(store_error)?;
        match outcome {
            DeleteOutcome::Deleted => Ok(json!({
                "id": id.to_string(),
                "object": OBJECT_DELETED,
                "deleted": true,
            })),
            DeleteOutcome::NotFound => Err(AppError::NotFound),
            DeleteOutcome::StillGenerating => Err(AppError::ResourceNotReady),
        }
    }

    /// `GET /v1/responses/{id}/input_items`: the items the response was given, from its frozen
    /// snapshot, also while it is still generating.
    pub async fn input_items(
        &self,
        p: &Principal,
        raw_id: &str,
        query: &ItemsQuery,
    ) -> Result<Read<InputItemsPage>, AppError> {
        let (row, _) = self.addressed(p, raw_id).await?;
        let (body, ratelimit) = counted_in_rate(
            &*self.svc,
            p,
            AdmissionShape::OWNED_READ,
            row.model_group,
            self.page(&row, query),
        )
        .await?;
        Ok(Read { body, ratelimit })
    }

    async fn page(
        &self,
        row: &ResponseRow,
        query: &ItemsQuery,
    ) -> Result<InputItemsPage, AppError> {
        let items = self
            .svc
            .responses
            .store
            .load_items(row.owner.team, &row.input_snapshot)
            .await
            .map_err(store_error)?;
        let listed: Vec<(String, Item)> = row
            .input_snapshot
            .iter()
            .zip(items)
            .enumerate()
            .map(|(position, (hash, item))| {
                let id = item_id(&item).unwrap_or_else(|| {
                    let hash = hash.to_string();
                    format!("item_{position}_{}", hash.get(..16).unwrap_or(&hash))
                });
                (id, item)
            })
            .collect();
        window(listed, query)
    }
}

/// The id the item carries itself.
fn item_id(item: &Item) -> Option<String> {
    serde_json::to_value(item)
        .ok()?
        .get("id")?
        .as_str()
        .map(str::to_owned)
}

/// `item` with `id` as its id: an item the client sent without one gets the listing's own.
fn with_id(item: Item, id: &str) -> Result<Item, AppError> {
    let mut value = serde_json::to_value(&item).map_err(|_| AppError::Internal("item encoding"))?;
    if let Some(object) = value.as_object_mut() {
        object
            .entry("id")
            .or_insert_with(|| Value::String(id.to_owned()));
    }
    serde_json::from_value(value).map_err(|_| AppError::Internal("item decoding"))
}

/// The page of `listed` (oldest first) that `query` selects: ordered, cut after `after` and
/// before `before` in that order, at most `limit` items. An unknown cursor is a 400.
fn window(mut listed: Vec<(String, Item)>, query: &ItemsQuery) -> Result<InputItemsPage, AppError> {
    if query.order == Order::Desc {
        listed.reverse();
    }
    let position = |cursor: &str| {
        listed
            .iter()
            .position(|(id, _)| id == cursor)
            .ok_or_else(|| invalid("the cursor does not name an item of this response"))
    };
    let start = match &query.after {
        Some(cursor) => position(cursor)?.saturating_add(1),
        None => 0,
    };
    let end = match &query.before {
        Some(cursor) => position(cursor)?,
        None => listed.len(),
    };
    let selected = listed.get(start..end).unwrap_or_default();
    let has_more = selected.len() > query.limit;
    let page = selected
        .iter()
        .take(query.limit)
        .map(|(id, item)| with_id(item.clone(), id).map(|item| (id.clone(), item)))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(InputItemsPage {
        object: Some("list".to_owned()),
        first_id: page
            .first()
            .map_or(Nullable::Null, |(id, _)| Nullable::Value(id.clone())),
        last_id: page
            .last()
            .map_or(Nullable::Null, |(id, _)| Nullable::Value(id.clone())),
        has_more: Some(has_more),
        data: page.into_iter().map(|(_, item)| item).collect(),
        extra: litellm_protocol::Extra::new(),
    })
}
