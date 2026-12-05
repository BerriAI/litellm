//! The management view of managed vector stores (design §8.11.7 `vector-stores`): the stores of
//! the administrator's visible scope, one store's metadata, and deletion. The view carries the
//! gateway row only (ids, name, state, owner, placement, size, dates): never a file's contents,
//! a provider id or a credential.
//!
//! Deletion is the data plane's own use case ([`VectorStores::delete_as`]) run as the store's
//! owner: the administrator is authorized against the owner's `Target` first, then the owner's
//! identity (and nothing else, no grants) is the viewer, so the administrator never reaches more
//! than the owner would and there is one deletion implementation.
//!
//! Ingest and search forward to the data plane's own use cases ([`RagIngest`] and
//! [`VectorStoreResources::search`]) on the seat of the store's owner ([`OwnerSeats`]): the
//! administrator is authorized with `vector_stores:write` at the owner's scope, and the call is
//! admitted, limited and billed to the owner like the owner's own request (an unpriced metered
//! unit is refused by that admission). A search answer names files and scores only, never the
//! text of a chunk.

use std::future::Future;
use std::sync::Arc;

use litellm_domain::admin::visible_scope;
use litellm_domain::authz::{Action, AdminResource, Target};
use litellm_domain::ids::{
    EventId, ModelGroupId, OrgId, RequestId, ServiceAccountId, TeamId, UserId,
};
use litellm_domain::managed::ManagedId;
use litellm_domain::managed::ownership::client_visible;
use litellm_domain::responses::Viewer;
use litellm_ports::audit::{AuditEntry, AuditSink};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::resources::ResourceRow;
use litellm_ports::tenancy::Actor;
use litellm_protocol::vector_stores::SearchRequest;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

use super::vector_store_api::VectorStoreResources;
use super::vector_stores::{VectorStores, VectorStoresEndpoint, store_name};
use super::{ManagedResourceService, ResourceEndpoint, store_error};
use crate::admin::failure::AdminFailure;
use crate::admin::scope::permit;
use crate::admin::tenancy::audit_entry;
use crate::auth::{AuthError, OwnerSeats, Principal, SeatOwner};
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::rag::{IngestCall, IngestReply, RagIngest};

const MAX_PAGE: u32 = 200;

/// What the management API shows of one managed vector store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorStoreAdminView {
    pub id: String,
    pub name: Option<String>,
    pub state: &'static str,
    pub org: OrgId,
    pub team: TeamId,
    pub owner_user: Option<UserId>,
    pub owner_service_account: Option<ServiceAccountId>,
    pub placement: Vec<ModelGroupId>,
    pub bytes: Option<u64>,
    pub created_at: jiff::Timestamp,
    pub expires_at: Option<jiff::Timestamp>,
    pub version: u64,
}

/// A page of stores; `next` is the id to pass as the cursor of the following page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorStoreAdminPage {
    pub items: Vec<VectorStoreAdminView>,
    pub next: Option<String>,
}

pub trait VectorStoreAdminFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        after: Option<&str>,
        limit: u32,
    ) -> impl Future<Output = Result<VectorStoreAdminPage, AdminFailure>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: &str,
    ) -> impl Future<Output = Result<VectorStoreAdminView, AdminFailure>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: &str,
    ) -> impl Future<Output = Result<(), AdminFailure>> + Send;
}

pub struct VectorStoreAdmin {
    resources: Arc<ManagedResourceService>,
    stores: Arc<VectorStores>,
    audit: Arc<dyn AuditSink>,
    clock: Arc<dyn Clock>,
    ids: Arc<dyn IdGen>,
}

impl VectorStoreAdmin {
    pub fn new(
        resources: Arc<ManagedResourceService>,
        stores: Arc<VectorStores>,
        audit: Arc<dyn AuditSink>,
        clock: Arc<dyn Clock>,
        ids: Arc<dyn IdGen>,
    ) -> VectorStoreAdmin {
        VectorStoreAdmin {
            resources,
            stores,
            audit,
            clock,
            ids,
        }
    }

    async fn store_row(&self, raw: &str) -> Result<Option<ResourceRow>, AdminFailure> {
        store_row(&self.resources, raw).await
    }

    pub async fn list(
        &self,
        actor: &Actor,
        after: Option<&str>,
        limit: u32,
    ) -> Result<VectorStoreAdminPage, AdminFailure> {
        if !(1..=MAX_PAGE).contains(&limit) {
            return Err(AdminFailure::InvalidRequest {
                reason: format!("`limit` must be a number from 1 to {MAX_PAGE}"),
            });
        }
        let after =
            after
                .map(ManagedId::parse)
                .transpose()
                .map_err(|_| AdminFailure::InvalidRequest {
                    reason: "`cursor` is not valid".to_owned(),
                })?;
        let scope = visible_scope(&actor.subject, AdminResource::VectorStores);
        let mut rows = self
            .resources
            .repo
            .list_in_scope(
                &scope,
                VectorStoresEndpoint::KIND,
                after.as_ref(),
                limit.saturating_add(1),
            )
            .await
            .map_err(|error| failure(store_error(error)))?;
        let more = rows.len() > usize::try_from(limit).unwrap_or(usize::MAX);
        rows.truncate(usize::try_from(limit).unwrap_or(usize::MAX));
        let next = more
            .then(|| rows.last().map(|row| row.id.to_string()))
            .flatten();
        let items = rows
            .iter()
            .filter(|row| live(&*self.clock, row))
            .filter(|row| {
                permit(
                    actor,
                    &Action::Read(AdminResource::VectorStores),
                    &target_of(row),
                )
                .is_ok()
            })
            .map(view_of)
            .collect();
        Ok(VectorStoreAdminPage { items, next })
    }

    pub async fn get(&self, actor: &Actor, id: &str) -> Result<VectorStoreAdminView, AdminFailure> {
        let row = self
            .store_row(id)
            .await?
            .filter(|row| live(&*self.clock, row))
            .ok_or(AdminFailure::NotFound)?;
        permit(
            actor,
            &Action::Read(AdminResource::VectorStores),
            &target_of(&row),
        )
        .map_err(|_| AdminFailure::NotFound)?;
        Ok(view_of(&row))
    }

    /// Deletes the store after `vector_stores:write` at its owner's scope. A store the actor
    /// cannot write, or that does not exist, is one refusal.
    pub async fn delete(&self, actor: &Actor, id: &str) -> Result<(), AdminFailure> {
        let row = self.store_row(id).await?.ok_or(AdminFailure::Forbidden)?;
        permit(
            actor,
            &Action::Write(AdminResource::VectorStores),
            &target_of(&row),
        )?;
        let owner = Viewer {
            org: row.owner.org,
            team: row.owner.team,
            user: row.owner.user,
            service_account: row.owner.service_account,
            grants: Vec::new(),
        };
        self.stores
            .delete_as(&owner, row.id.as_str())
            .await
            .map_err(failure)?;
        record_audit(
            (&*self.audit, &*self.ids),
            actor,
            "vector_store.deleted",
            &row,
            Map::new(),
        )
        .await
    }
}

/// The store `raw` names, as a row: a missing id, another kind and a store that is being deleted
/// are all `None`.
async fn store_row(
    resources: &ManagedResourceService,
    raw: &str,
) -> Result<Option<ResourceRow>, AdminFailure> {
    let Ok(id) = ManagedId::parse(raw) else {
        return Ok(None);
    };
    let row = resources
        .repo
        .get(&id)
        .await
        .map_err(|error| failure(store_error(error)))?;
    Ok(row.filter(|row| row.kind == VectorStoresEndpoint::KIND && client_visible(row.state)))
}

fn live(clock: &dyn Clock, row: &ResourceRow) -> bool {
    !row.expires_at.is_some_and(|at| at <= clock.now())
}

/// The audit row of an action on the store `row`: the owner's scope, then `extra`.
async fn record_audit(
    (audit, ids): (&dyn AuditSink, &dyn IdGen),
    actor: &Actor,
    action: &'static str,
    row: &ResourceRow,
    extra: Map<String, Value>,
) -> Result<(), AdminFailure> {
    let who = audit_entry(actor, EventId::new(ids.ulid()));
    let mut details = Map::from_iter([
        ("team_id".to_owned(), json!(row.owner.team)),
        ("owner_user_id".to_owned(), json!(row.owner.user)),
        (
            "owner_service_account_id".to_owned(),
            json!(row.owner.service_account),
        ),
    ]);
    details.extend(extra);
    audit
        .record(AuditEntry {
            id: who.id,
            actor_kind: who.actor_kind,
            actor_id: who.actor_id,
            action,
            target_kind: "vector_store",
            target_id: row.id.to_string(),
            org: Some(row.owner.org),
            details: Value::Object(details),
        })
        .await
        .map_err(|error| {
            tracing::error!(%error, action, "a vector store audit row was not written");
            AdminFailure::Persistence
        })
}

impl VectorStoreAdminFlows for VectorStoreAdmin {
    async fn list(
        &self,
        actor: &Actor,
        after: Option<&str>,
        limit: u32,
    ) -> Result<VectorStoreAdminPage, AdminFailure> {
        VectorStoreAdmin::list(self, actor, after, limit).await
    }

    async fn get(&self, actor: &Actor, id: &str) -> Result<VectorStoreAdminView, AdminFailure> {
        VectorStoreAdmin::get(self, actor, id).await
    }

    async fn delete(&self, actor: &Actor, id: &str) -> Result<(), AdminFailure> {
        VectorStoreAdmin::delete(self, actor, id).await
    }
}

/// What an ingest through the management API names: the document, and what the store does with it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IngestDocument {
    /// `{filename, content (base64), content_type}`, checked by the ingest.
    pub file: Option<Value>,
    pub file_url: Option<String>,
    pub file_id: Option<String>,
    /// The OCR model that reads a PDF into the text the store takes.
    pub ocr_model: Option<String>,
    pub chunking_strategy: Option<Value>,
}

/// One hit of a search: the file and the score. The text of the chunk and the file attributes stay
/// with the owner.
#[derive(Debug, Clone, PartialEq)]
pub struct StoreSearchHit {
    pub file_id: Option<String>,
    pub filename: Option<String>,
    pub score: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StoreSearch {
    pub hits: Vec<StoreSearchHit>,
    pub has_more: bool,
}

/// Why a call run as a store's owner did not complete: a management refusal, or the refusal of
/// the data plane's use case (admission, validation, the upstream).
#[derive(Debug)]
pub enum OwnerCallFailure {
    Admin(AdminFailure),
    Call(AppError),
}

impl From<AdminFailure> for OwnerCallFailure {
    fn from(failure: AdminFailure) -> OwnerCallFailure {
        OwnerCallFailure::Admin(failure)
    }
}

impl From<AppError> for OwnerCallFailure {
    fn from(error: AppError) -> OwnerCallFailure {
        OwnerCallFailure::Call(error)
    }
}

/// What the HTTP layer needs from the calls that run as a store's owner.
pub trait VectorStoreOwnerFlows: Send + Sync + 'static {
    fn ingest(
        &self,
        actor: &Actor,
        id: &str,
        document: IngestDocument,
    ) -> impl Future<Output = Result<IngestReply, OwnerCallFailure>> + Send;

    fn search(
        &self,
        actor: &Actor,
        id: &str,
        request: SearchRequest,
    ) -> impl Future<Output = Result<StoreSearch, OwnerCallFailure>> + Send;
}

/// The data plane's own use cases run on a seat: the one implementation of an ingest and of a
/// search that the management API forwards to.
pub trait OwnerDataPlane: Send + Sync + 'static {
    fn ingest(
        &self,
        seat: Arc<Principal>,
        call: IngestCall,
        raw: Vec<u8>,
    ) -> impl Future<Output = Result<IngestReply, AppError>> + Send;

    /// The body of the search answer.
    fn search(
        &self,
        seat: Arc<Principal>,
        store: String,
        request: SearchRequest,
    ) -> impl Future<Output = Result<Value, AppError>> + Send;
}

/// The data plane of the call pipeline: [`RagIngest`] and [`VectorStoreResources::search`].
pub struct PipelineOwnerCalls<A: ApiAuthentication> {
    stores: Arc<VectorStoreResources<A>>,
    ingest: Arc<RagIngest<A>>,
}

impl<A: ApiAuthentication> PipelineOwnerCalls<A> {
    pub fn new(
        stores: Arc<VectorStoreResources<A>>,
        ingest: Arc<RagIngest<A>>,
    ) -> PipelineOwnerCalls<A> {
        PipelineOwnerCalls { stores, ingest }
    }
}

impl<A: ApiAuthentication + 'static> OwnerDataPlane for PipelineOwnerCalls<A> {
    async fn ingest(
        &self,
        seat: Arc<Principal>,
        call: IngestCall,
        raw: Vec<u8>,
    ) -> Result<IngestReply, AppError> {
        self.ingest.ingest_json(&seat, call, &raw).await
    }

    async fn search(
        &self,
        seat: Arc<Principal>,
        store: String,
        request: SearchRequest,
    ) -> Result<Value, AppError> {
        Ok(self.stores.search(&seat, &store, request).await?.body)
    }
}

/// Ingest and search of a managed vector store on behalf of its owner.
pub struct VectorStoreOwnerCalls<D: OwnerDataPlane> {
    resources: Arc<ManagedResourceService>,
    plane: Arc<D>,
    seats: Arc<dyn OwnerSeats>,
    audit: Arc<dyn AuditSink>,
    clock: Arc<dyn Clock>,
    ids: Arc<dyn IdGen>,
    tasks: TaskTracker,
}

impl<D: OwnerDataPlane> VectorStoreOwnerCalls<D> {
    pub fn new(
        resources: Arc<ManagedResourceService>,
        plane: Arc<D>,
        seats: Arc<dyn OwnerSeats>,
        (audit, clock, ids): (Arc<dyn AuditSink>, Arc<dyn Clock>, Arc<dyn IdGen>),
        tasks: TaskTracker,
    ) -> VectorStoreOwnerCalls<D> {
        VectorStoreOwnerCalls {
            resources,
            plane,
            seats,
            audit,
            clock,
            ids,
            tasks,
        }
    }

    /// The store `raw` names and the seat of its owner, after `vector_stores:write` at the
    /// owner's scope. A store the actor cannot write, or that does not exist, is one refusal.
    async fn owner_seat(
        &self,
        actor: &Actor,
        raw: &str,
    ) -> Result<(ResourceRow, Arc<Principal>), OwnerCallFailure> {
        let row = store_row(&self.resources, raw)
            .await?
            .filter(|row| live(&*self.clock, row))
            .ok_or(AdminFailure::Forbidden)?;
        permit(
            actor,
            &Action::Write(AdminResource::VectorStores),
            &target_of(&row),
        )?;
        let owner = match (row.owner.user, row.owner.service_account) {
            (Some(user), _) => SeatOwner::User {
                user,
                team: row.owner.team,
            },
            (None, Some(account)) => SeatOwner::ServiceAccount(account),
            (None, None) => {
                return Err(AdminFailure::StateConflict {
                    reason: "the vector store has no owner to act as",
                }
                .into());
            }
        };
        let seat = self.seats.owner_seat(owner).await.map_err(seat_failure)?;
        if seat.org != row.owner.org || seat.team != row.owner.team {
            return Err(AdminFailure::StateConflict {
                reason: "the owner of the vector store no longer acts in its team",
            }
            .into());
        }
        Ok((row, seat))
    }

    /// Ingests the document into the store as the store's owner. The call runs on the task
    /// tracker, so a client that leaves does not cut it between the stored file and its attach.
    pub async fn ingest(
        &self,
        actor: &Actor,
        id: &str,
        document: IngestDocument,
    ) -> Result<IngestReply, OwnerCallFailure> {
        let (row, seat) = self.owner_seat(actor, id).await?;
        let raw = serde_json::to_vec(&ingest_request(row.id.as_str(), &document))
            .map_err(|_| AppError::Internal("the ingest request did not encode"))?;
        let call = IngestCall {
            request_id: RequestId::from_ulid(self.ids.ulid()),
            cancel: CancellationToken::new(),
        };
        let plane = Arc::clone(&self.plane);
        let reply = self
            .tasks
            .spawn(async move { plane.ingest(seat, call, raw).await })
            .await
            .map_err(|_| AppError::Internal("the ingest task failed"))??;
        let mut extra = Map::from_iter([("file_id".to_owned(), json!(reply.file_id))]);
        if let Some(model) = &document.ocr_model {
            extra.insert("ocr_model".to_owned(), json!(model));
        }
        record_audit(
            (&*self.audit, &*self.ids),
            actor,
            "vector_store.ingested",
            &row,
            extra,
        )
        .await?;
        Ok(reply)
    }

    /// Searches the store as the store's owner: admitted and settled as the owner's search is.
    /// The audit row counts the queries and keeps their text out.
    pub async fn search(
        &self,
        actor: &Actor,
        id: &str,
        request: SearchRequest,
    ) -> Result<StoreSearch, OwnerCallFailure> {
        let (row, seat) = self.owner_seat(actor, id).await?;
        let queries = match &request.query {
            Value::Array(items) => items.len(),
            _ => 1,
        };
        let plane = Arc::clone(&self.plane);
        let store = row.id.to_string();
        let answer = self
            .tasks
            .spawn(async move { plane.search(seat, store, request).await })
            .await
            .map_err(|_| AppError::Internal("the search task failed"))??;
        record_audit(
            (&*self.audit, &*self.ids),
            actor,
            "vector_store.searched",
            &row,
            Map::from_iter([("queries".to_owned(), json!(queries))]),
        )
        .await?;
        Ok(search_of(&answer))
    }
}

impl<D: OwnerDataPlane> VectorStoreOwnerFlows for VectorStoreOwnerCalls<D> {
    async fn ingest(
        &self,
        actor: &Actor,
        id: &str,
        document: IngestDocument,
    ) -> Result<IngestReply, OwnerCallFailure> {
        VectorStoreOwnerCalls::ingest(self, actor, id, document).await
    }

    async fn search(
        &self,
        actor: &Actor,
        id: &str,
        request: SearchRequest,
    ) -> Result<StoreSearch, OwnerCallFailure> {
        VectorStoreOwnerCalls::search(self, actor, id, request).await
    }
}

/// The owner's seat could not be taken: an owner who can no longer act is a state the
/// administrator can read; anything else is not the administrator's to see.
fn seat_failure(error: AuthError) -> AdminFailure {
    match error {
        AuthError::Unauthenticated | AuthError::Forbidden => AdminFailure::StateConflict {
            reason: "the owner of the vector store can no longer act in its team",
        },
        other => {
            tracing::error!(error = ?other, "the seat of a vector store owner could not be taken");
            AdminFailure::Persistence
        }
    }
}

/// The body of the data plane's `POST /v1/rag/ingest` that ingests `document` into `store`; the
/// ingest checks it, so the management route has no rule of its own.
fn ingest_request(store: &str, document: &IngestDocument) -> Value {
    let mut options = Map::new();
    options.insert(
        "vector_store".to_owned(),
        json!({ "vector_store_id": store }),
    );
    if let Some(model) = &document.ocr_model {
        options.insert("ocr".to_owned(), json!({ "model": model }));
    }
    if let Some(strategy) = &document.chunking_strategy {
        options.insert("chunking_strategy".to_owned(), strategy.clone());
    }
    let mut request = Map::new();
    request.insert("ingest_options".to_owned(), Value::Object(options));
    if let Some(file) = &document.file {
        request.insert("file".to_owned(), file.clone());
    }
    if let Some(url) = &document.file_url {
        request.insert("file_url".to_owned(), json!(url));
    }
    if let Some(id) = &document.file_id {
        request.insert("file_id".to_owned(), json!(id));
    }
    Value::Object(request)
}

/// The files and scores of a search answer; the chunk text and the attributes are dropped here.
fn search_of(answer: &Value) -> StoreSearch {
    let text = |hit: &Value, key: &str| hit.get(key).and_then(Value::as_str).map(str::to_owned);
    let hits = answer
        .get("data")
        .and_then(Value::as_array)
        .map(|hits| {
            hits.iter()
                .map(|hit| StoreSearchHit {
                    file_id: text(hit, "file_id"),
                    filename: text(hit, "filename"),
                    score: hit.get("score").and_then(Value::as_f64),
                })
                .collect()
        })
        .unwrap_or_default();
    StoreSearch {
        hits,
        has_more: answer
            .get("has_more")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    }
}

/// Where the store lives, from its row: the target every permission check is made at.
fn target_of(row: &ResourceRow) -> Target {
    Target {
        org: Some(row.owner.org),
        team: Some(row.owner.team),
        owner_user: row.owner.user,
        ..Target::default()
    }
}

fn view_of(row: &ResourceRow) -> VectorStoreAdminView {
    VectorStoreAdminView {
        id: row.id.to_string(),
        name: store_name(row),
        state: match row.state {
            litellm_domain::state::managed_resource::ResourceState::Active => "active",
            _ => "creating",
        },
        org: row.owner.org,
        team: row.owner.team,
        owner_user: row.owner.user,
        owner_service_account: row.owner.service_account,
        placement: row.placement.clone(),
        bytes: row.bytes,
        created_at: row.created_at,
        expires_at: row.expires_at,
        version: row.version,
    }
}

/// A data-plane failure as the management API states it.
fn failure(error: AppError) -> AdminFailure {
    match error {
        AppError::NotFound => AdminFailure::NotFound,
        AppError::ResourceNotReady => AdminFailure::StateConflict {
            reason: "the vector store is not ready",
        },
        other => {
            tracing::error!(%other, "a vector store administration call failed");
            AdminFailure::Persistence
        }
    }
}
