//! Stored Responses at the application layer (design §8.15): the object-safe store the call
//! pipeline reads parents and writes resources through, over the team-scoped item repository and
//! the team data key. Item bodies and envelopes are sealed here; the repository only sees bytes.

pub mod background;
pub mod cleanup;
pub mod expand;
pub mod read;

use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::ids::{ResponseId, TeamId};
use litellm_domain::responses::{ItemHash, Owner, Viewer};
use litellm_domain::state::response::ResponseEvent;
use litellm_ports::responses::{
    ConversationRow, DeleteOutcome, EventRow, EventWake, GenerationEnd, PersistOutcome,
    ResponseRecord, ResponseRepo, ResponseRow, ResponseStoreError, SealedBytes,
};
use litellm_ports::secrets::{Envelope, TeamDekRepo};
use litellm_protocol::responses::Item;
use serde_json::Value;

use crate::admission::AdmissionFailure;
use crate::error::AppError;
use crate::secrets::TeamSealer;
use background::{BackgroundConfig, BackgroundRegistry};

/// Limits of the stored-Responses feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResponsesConfig {
    /// How long a stored resource lives before a team cap shortens it (§8.15: 30 days).
    pub default_retention: SignedDuration,
    /// The deepest continuation chain a request may extend.
    pub max_depth: u32,
    /// The most bytes the expanded history of a continuation may take.
    pub max_history_bytes: usize,
    /// The most tokens the expanded history of a continuation may take.
    pub max_history_tokens: u64,
    /// How background executions are run, recorded and followed.
    pub background: BackgroundConfig,
}

impl Default for ResponsesConfig {
    fn default() -> ResponsesConfig {
        ResponsesConfig {
            default_retention: SignedDuration::from_hours(24 * 30),
            max_depth: 256,
            max_history_bytes: 8 * 1024 * 1024,
            max_history_tokens: 1_000_000,
            background: BackgroundConfig::default(),
        }
    }
}

/// The Responses services of [`crate::inference::PipelineServices`].
pub struct ResponsesService {
    pub store: Arc<dyn ResponseStore>,
    pub cfg: ResponsesConfig,
    /// The background executions this instance runs.
    pub registry: Arc<BackgroundRegistry>,
    /// How the readers of a background Response learn that it has new events.
    pub wake: Arc<dyn EventWake>,
}

/// One event of a background Response as its readers see it: `data` is the event body, whose
/// `sequence_number` is `seq`.
#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    pub seq: u64,
    pub kind: String,
    pub data: Value,
}

/// How a generating response ends without a settlement: the lifecycle event, the version the
/// caller read, the output the persisted events fold to and the envelope that says why.
#[derive(Debug, Clone)]
pub struct Ending {
    pub event: ResponseEvent,
    pub expected_version: Option<u64>,
    pub output: Vec<Item>,
    pub envelope: Value,
}

/// The data the seal of an event is bound to.
fn event_aad(id: &ResponseId, seq: u64) -> Vec<u8> {
    format!("{id}:{seq}").into_bytes()
}

/// Reads and writes stored Responses in plaintext terms: items and envelopes go in and out
/// unsealed, so callers never touch a key.
pub trait ResponseStore: Send + Sync {
    fn get<'a>(
        &'a self,
        id: &'a ResponseId,
    ) -> BoxFuture<'a, Result<Option<ResponseRow>, ResponseStoreError>>;

    /// Soft-deletes the stored terminal resource `id` for `viewer`; `NotFound` for every case the
    /// viewer must not tell apart.
    fn delete<'a>(
        &'a self,
        id: &'a ResponseId,
        viewer: &'a Viewer,
        now: Timestamp,
    ) -> BoxFuture<'a, Result<DeleteOutcome, ResponseStoreError>>;

    /// The provider-stored conversation `id` as first used, `None` when it was never seen.
    fn conversation<'a>(
        &'a self,
        id: &'a str,
    ) -> BoxFuture<'a, Result<Option<ConversationRow>, ResponseStoreError>>;

    /// The items of `hashes` in the order given, one query.
    fn load_items<'a>(
        &'a self,
        team: TeamId,
        hashes: &'a [ItemHash],
    ) -> BoxFuture<'a, Result<Vec<Item>, ResponseStoreError>>;

    /// Stores the items the team does not hold yet; the hashes of `items` in order.
    fn put_items<'a>(
        &'a self,
        team: TeamId,
        items: &'a [Item],
    ) -> BoxFuture<'a, Result<Vec<ItemHash>, ResponseStoreError>>;

    fn seal_envelope<'a>(
        &'a self,
        team: TeamId,
        id: &'a ResponseId,
        envelope: &'a Value,
    ) -> BoxFuture<'a, Result<SealedBytes, ResponseStoreError>>;

    /// Writes the terminal state of a response the gateway answered outside a settlement (the
    /// final answer of a tool loop); its items are stored already.
    fn persist_terminal<'a>(
        &'a self,
        record: &'a ResponseRecord,
    ) -> BoxFuture<'a, Result<PersistOutcome, ResponseStoreError>>;

    fn open_envelope<'a>(
        &'a self,
        team: TeamId,
        id: &'a ResponseId,
        sealed: &'a SealedBytes,
    ) -> BoxFuture<'a, Result<Value, ResponseStoreError>>;

    /// The owner of the response `id` while a foreground call is still generating it.
    fn in_flight_owner<'a>(
        &'a self,
        id: &'a ResponseId,
    ) -> BoxFuture<'a, Result<Option<Owner>, ResponseStoreError>>;

    /// Appends `events` of a generating response (sealed under the team data key); returns how
    /// many were written, none once the response has ended.
    fn append_events<'a>(
        &'a self,
        team: TeamId,
        id: &'a ResponseId,
        events: &'a [Event],
        first_content: bool,
    ) -> BoxFuture<'a, Result<u64, ResponseStoreError>>;

    /// The events of `id` after `after`, in order, at most `limit`.
    fn events_after<'a>(
        &'a self,
        team: TeamId,
        id: &'a ResponseId,
        after: Option<u64>,
        limit: u32,
    ) -> BoxFuture<'a, Result<Vec<Event>, ResponseStoreError>>;

    /// Records a cancel request on a generating background response and announces it to every
    /// instance; false when the response is not generating.
    fn request_cancel<'a>(
        &'a self,
        id: &'a ResponseId,
    ) -> BoxFuture<'a, Result<bool, ResponseStoreError>>;

    /// Moves a generating response to the terminal state `end` leads to; false when it no longer
    /// generates, the version moved on, or the lifecycle refuses the event.
    fn end_generation<'a>(
        &'a self,
        team: TeamId,
        id: &'a ResponseId,
        end: Ending,
    ) -> BoxFuture<'a, Result<bool, ResponseStoreError>>;

    /// The generating responses whose cancel request is older than `older_than`.
    fn cancel_overdue(
        &self,
        older_than: Duration,
        limit: u32,
    ) -> BoxFuture<'_, Result<Vec<ResponseRow>, ResponseStoreError>>;
}

/// The store over a repository and the team data key.
pub struct StoredResponses<R: ResponseRepo, E: Envelope, D: TeamDekRepo> {
    repo: R,
    sealer: Arc<TeamSealer<E, D>>,
}

impl<R: ResponseRepo, E: Envelope, D: TeamDekRepo> StoredResponses<R, E, D> {
    pub fn new(repo: R, sealer: Arc<TeamSealer<E, D>>) -> StoredResponses<R, E, D> {
        StoredResponses { repo, sealer }
    }
}

/// The canonical bytes of an item (object keys sorted) and their hash: two items that differ
/// only in key order or spacing are one stored item.
fn canonical(item: &Item) -> Result<(ItemHash, Vec<u8>), ResponseStoreError> {
    let value = serde_json::to_value(item).map_err(|_| corrupt("item encoding"))?;
    let bytes = serde_json::to_vec(&value).map_err(|_| corrupt("item encoding"))?;
    Ok((ItemHash::of(&bytes), bytes))
}

fn corrupt(what: &str) -> ResponseStoreError {
    ResponseStoreError::Corrupt(what.to_owned())
}

fn unseal_failed(error: impl std::fmt::Display) -> ResponseStoreError {
    ResponseStoreError::Corrupt(format!("cannot open sealed data: {error}"))
}

impl<R: ResponseRepo, E: Envelope, D: TeamDekRepo> ResponseStore for StoredResponses<R, E, D> {
    fn get<'a>(
        &'a self,
        id: &'a ResponseId,
    ) -> BoxFuture<'a, Result<Option<ResponseRow>, ResponseStoreError>> {
        Box::pin(self.repo.get(id))
    }

    fn delete<'a>(
        &'a self,
        id: &'a ResponseId,
        viewer: &'a Viewer,
        now: Timestamp,
    ) -> BoxFuture<'a, Result<DeleteOutcome, ResponseStoreError>> {
        Box::pin(self.repo.soft_delete(id, viewer, now))
    }

    fn conversation<'a>(
        &'a self,
        id: &'a str,
    ) -> BoxFuture<'a, Result<Option<ConversationRow>, ResponseStoreError>> {
        Box::pin(self.repo.get_conversation(id))
    }

    fn load_items<'a>(
        &'a self,
        team: TeamId,
        hashes: &'a [ItemHash],
    ) -> BoxFuture<'a, Result<Vec<Item>, ResponseStoreError>> {
        Box::pin(async move {
            let sealed = self.repo.load_items(team, hashes).await?;
            let mut items = Vec::with_capacity(sealed.len());
            for (hash, body) in hashes.iter().zip(&sealed) {
                let plain = self
                    .sealer
                    .open(team, hash.as_bytes(), body.as_slice())
                    .await
                    .map_err(unseal_failed)?;
                items.push(
                    serde_json::from_slice::<Item>(&plain).map_err(|_| corrupt("item body"))?,
                );
            }
            Ok(items)
        })
    }

    fn put_items<'a>(
        &'a self,
        team: TeamId,
        items: &'a [Item],
    ) -> BoxFuture<'a, Result<Vec<ItemHash>, ResponseStoreError>> {
        Box::pin(async move {
            let mut hashes = Vec::with_capacity(items.len());
            let mut sealed = Vec::with_capacity(items.len());
            for item in items {
                let (hash, bytes) = canonical(item)?;
                let body = self
                    .sealer
                    .seal(team, hash.as_bytes(), &bytes)
                    .await
                    .map_err(|error| ResponseStoreError::Db(format!("cannot seal: {error}")))?;
                hashes.push(hash);
                sealed.push((hash, SealedBytes::new(body)));
            }
            self.repo.insert_items(team, &sealed).await?;
            Ok(hashes)
        })
    }

    fn seal_envelope<'a>(
        &'a self,
        team: TeamId,
        id: &'a ResponseId,
        envelope: &'a Value,
    ) -> BoxFuture<'a, Result<SealedBytes, ResponseStoreError>> {
        Box::pin(async move {
            let plain = serde_json::to_vec(envelope).map_err(|_| corrupt("envelope encoding"))?;
            self.sealer
                .seal(team, id.to_string().as_bytes(), &plain)
                .await
                .map(SealedBytes::new)
                .map_err(|error| ResponseStoreError::Db(format!("cannot seal: {error}")))
        })
    }

    fn persist_terminal<'a>(
        &'a self,
        record: &'a ResponseRecord,
    ) -> BoxFuture<'a, Result<PersistOutcome, ResponseStoreError>> {
        Box::pin(self.repo.persist_terminal(record))
    }

    fn open_envelope<'a>(
        &'a self,
        team: TeamId,
        id: &'a ResponseId,
        sealed: &'a SealedBytes,
    ) -> BoxFuture<'a, Result<Value, ResponseStoreError>> {
        Box::pin(async move {
            let plain = self
                .sealer
                .open(team, id.to_string().as_bytes(), sealed.as_slice())
                .await
                .map_err(unseal_failed)?;
            serde_json::from_slice(&plain).map_err(|_| corrupt("envelope body"))
        })
    }

    fn in_flight_owner<'a>(
        &'a self,
        id: &'a ResponseId,
    ) -> BoxFuture<'a, Result<Option<Owner>, ResponseStoreError>> {
        Box::pin(self.repo.in_flight_owner(id))
    }

    fn append_events<'a>(
        &'a self,
        team: TeamId,
        id: &'a ResponseId,
        events: &'a [Event],
        first_content: bool,
    ) -> BoxFuture<'a, Result<u64, ResponseStoreError>> {
        Box::pin(async move {
            let mut rows = Vec::with_capacity(events.len());
            for event in events {
                let plain =
                    serde_json::to_vec(&event.data).map_err(|_| corrupt("event encoding"))?;
                let payload = self
                    .sealer
                    .seal(team, &event_aad(id, event.seq), &plain)
                    .await
                    .map_err(|error| ResponseStoreError::Db(format!("cannot seal: {error}")))?;
                rows.push(EventRow {
                    seq: event.seq,
                    event_type: event.kind.clone(),
                    payload: SealedBytes::new(payload),
                });
            }
            self.repo.append_events(id, &rows, first_content).await
        })
    }

    fn events_after<'a>(
        &'a self,
        team: TeamId,
        id: &'a ResponseId,
        after: Option<u64>,
        limit: u32,
    ) -> BoxFuture<'a, Result<Vec<Event>, ResponseStoreError>> {
        Box::pin(async move {
            let rows = self.repo.events_after(id, after, limit).await?;
            let mut events = Vec::with_capacity(rows.len());
            for row in rows {
                let plain = self
                    .sealer
                    .open(team, &event_aad(id, row.seq), row.payload.as_slice())
                    .await
                    .map_err(unseal_failed)?;
                events.push(Event {
                    seq: row.seq,
                    kind: row.event_type,
                    data: serde_json::from_slice(&plain).map_err(|_| corrupt("event body"))?,
                });
            }
            Ok(events)
        })
    }

    fn request_cancel<'a>(
        &'a self,
        id: &'a ResponseId,
    ) -> BoxFuture<'a, Result<bool, ResponseStoreError>> {
        Box::pin(self.repo.request_cancel(id))
    }

    fn end_generation<'a>(
        &'a self,
        team: TeamId,
        id: &'a ResponseId,
        end: Ending,
    ) -> BoxFuture<'a, Result<bool, ResponseStoreError>> {
        Box::pin(async move {
            let output_items = self.put_items(team, &end.output).await?;
            let envelope = self.seal_envelope(team, id, &end.envelope).await?;
            self.repo
                .end_generation(
                    id,
                    GenerationEnd {
                        event: end.event,
                        expected_version: end.expected_version,
                        output_items,
                        envelope,
                    },
                )
                .await
        })
    }

    fn cancel_overdue(
        &self,
        older_than: Duration,
        limit: u32,
    ) -> BoxFuture<'_, Result<Vec<ResponseRow>, ResponseStoreError>> {
        Box::pin(self.repo.cancel_overdue(older_than, limit))
    }
}

/// The error a failed store call becomes: a storage outage is a 503, unreadable stored data is
/// the gateway's own fault.
pub fn store_error(error: ResponseStoreError) -> AppError {
    match error {
        ResponseStoreError::Db(detail) => {
            tracing::error!(event = "response_store_unavailable", %detail);
            AppError::Admission(AdmissionFailure::PersistenceUnavailable)
        }
        ResponseStoreError::Fenced(fenced) => {
            tracing::error!(event = "response_store_fenced", %fenced);
            AppError::Internal("a fenced sweep ran on a request path")
        }
        ResponseStoreError::ItemMissing(hash) => {
            tracing::error!(event = "response_item_missing", %hash);
            AppError::Internal("a stored response item is missing")
        }
        ResponseStoreError::Corrupt(detail) => {
            tracing::error!(event = "response_data_unreadable", %detail);
            AppError::Internal("stored response data is unreadable")
        }
    }
}
