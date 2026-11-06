//! The vector store use cases as the HTTP surface calls them: the answers as JSON, counted in the
//! request rate of the caller's scopes (rpm only, nothing is reserved or billed here).
//!
//! A search is a Call of the vector store, which has no model of its own. It is admitted and
//! counted like the other managed reads; its query units are metered where the Call pipeline
//! takes calls without a model (design §8.18.3 A, vector store search).

use std::future::Future;
use std::sync::Arc;

use litellm_domain::admission::models::Resolution;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::router::Timeouts;
use litellm_protocol::vector_stores::{
    CreateFileRequest, CreateRequest, SearchRequest, UpdateRequest,
};
use serde::Serialize;
use serde_json::Value;

use super::Deleters;
use super::misc::ListQuery;
use super::vector_stores::{
    VectorStoreFilesEndpoint, VectorStoreUpstream, VectorStores, VectorStoresEndpoint,
};
use crate::admission::AdmissionShape;
use crate::auth::{Principal, resolve_requested_model};
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::PipelineServices;
use crate::inference::count_tokens::counted_in_rate;
use crate::responses::read::Read;

const DEFAULT_LIMIT: u32 = 20;
const MAX_LIMIT: u32 = 100;

/// The use cases of vector stores and their files over the services of the call pipeline.
pub struct VectorStoreResources<A: ApiAuthentication> {
    svc: Arc<PipelineServices<A>>,
    stores: VectorStores,
}

/// The upstream access the deleters of the vector store kinds use; one per process.
pub fn upstream_of<A: ApiAuthentication>(svc: &PipelineServices<A>) -> Arc<VectorStoreUpstream> {
    Arc::new(VectorStoreUpstream::new(
        Arc::clone(&svc.providers),
        Arc::clone(&svc.credentials),
        Timeouts::default(),
    ))
}

/// `deleters` with the vector store kinds added, for the compensation and the cascade.
pub fn deleters(deleters: Deleters, upstream: &Arc<VectorStoreUpstream>) -> Deleters {
    deleters
        .with(Arc::new(VectorStoresEndpoint::new(Arc::clone(upstream))))
        .with(Arc::new(VectorStoreFilesEndpoint::new(Arc::clone(
            upstream,
        ))))
}

fn json<T: Serialize>(view: T) -> Result<Value, AppError> {
    serde_json::to_value(view).map_err(|_| AppError::Internal("response encoding"))
}

fn limit_of(query: &ListQuery) -> u32 {
    query.limit.unwrap_or(DEFAULT_LIMIT).clamp(1, MAX_LIMIT)
}

impl<A: ApiAuthentication + 'static> VectorStoreResources<A> {
    pub fn over(svc: Arc<PipelineServices<A>>) -> VectorStoreResources<A> {
        let upstream = upstream_of(&svc);
        let stores = VectorStores::new(
            Arc::clone(&svc.resources),
            Arc::new(VectorStoresEndpoint::new(Arc::clone(&upstream))),
            Arc::new(VectorStoreFilesEndpoint::new(Arc::clone(&upstream))),
            upstream,
            None,
        );
        VectorStoreResources { svc, stores }
    }

    fn group_of(&self, p: &Principal, model: &str) -> Result<ModelGroupId, AppError> {
        let snapshot = self.svc.snapshot.load();
        match resolve_requested_model(&snapshot, p, model) {
            Resolution::Resolved(resolved) => Ok(resolved.group),
            Resolution::Unavailable(group) => Err(AppError::ModelUnavailable { group }),
            Resolution::NotFound => Err(AppError::ModelNotFound),
        }
    }

    /// The group a request on the store `raw` is counted under: the first group of its placement.
    async fn store_group(&self, p: &Principal, raw: &str) -> Result<ModelGroupId, AppError> {
        let row = self.svc.resources.get(raw, p).await?;
        row.placement.first().copied().ok_or(AppError::NotFound)
    }

    async fn rated(
        &self,
        p: &Principal,
        group: ModelGroupId,
        work: impl Future<Output = Result<Value, AppError>>,
    ) -> Result<Read<Value>, AppError> {
        let (body, ratelimit) =
            counted_in_rate(&*self.svc, p, AdmissionShape::OWNED_READ, group, work).await?;
        Ok(Read { body, ratelimit })
    }

    async fn on_store(
        &self,
        p: &Principal,
        raw: &str,
        work: impl Future<Output = Result<Value, AppError>>,
    ) -> Result<Read<Value>, AppError> {
        let group = self.store_group(p, raw).await?;
        self.rated(p, group, work).await
    }

    pub async fn create(
        &self,
        p: &Principal,
        model: &str,
        body: CreateRequest,
    ) -> Result<Read<Value>, AppError> {
        let group = self.group_of(p, model)?;
        self.rated(p, group, async {
            json(self.stores.create(p, vec![group], body).await?)
        })
        .await
    }

    pub async fn list(&self, p: &Principal, query: &ListQuery) -> Result<Read<Value>, AppError> {
        let page = self
            .stores
            .list(p, query.after.as_deref(), limit_of(query))
            .await?;
        Ok(Read {
            body: json(page)?,
            ratelimit: Default::default(),
        })
    }

    pub async fn get(&self, p: &Principal, id: &str) -> Result<Read<Value>, AppError> {
        self.on_store(p, id, async { json(self.stores.get(p, id).await?) })
            .await
    }

    pub async fn update(
        &self,
        p: &Principal,
        id: &str,
        body: UpdateRequest,
    ) -> Result<Read<Value>, AppError> {
        self.on_store(p, id, async {
            json(self.stores.update(p, id, body).await?)
        })
        .await
    }

    pub async fn delete(&self, p: &Principal, id: &str) -> Result<Read<Value>, AppError> {
        self.on_store(p, id, async { json(self.stores.delete(p, id).await?) })
            .await
    }

    pub async fn search(
        &self,
        p: &Principal,
        id: &str,
        body: SearchRequest,
    ) -> Result<Read<Value>, AppError> {
        self.on_store(p, id, async {
            json(self.stores.search(p, id, body).await?.response)
        })
        .await
    }

    pub async fn attach(
        &self,
        p: &Principal,
        id: &str,
        body: CreateFileRequest,
    ) -> Result<Read<Value>, AppError> {
        self.on_store(p, id, async {
            json(self.stores.attach(p, id, body).await?)
        })
        .await
    }

    pub async fn list_files(
        &self,
        p: &Principal,
        id: &str,
        query: &ListQuery,
    ) -> Result<Read<Value>, AppError> {
        self.on_store(p, id, async {
            json(
                self.stores
                    .list_files(p, id, query.after.as_deref(), limit_of(query))
                    .await?,
            )
        })
        .await
    }

    pub async fn get_file(
        &self,
        p: &Principal,
        id: &str,
        file: &str,
    ) -> Result<Read<Value>, AppError> {
        self.on_store(p, id, async {
            json(self.stores.get_file(p, id, file).await?)
        })
        .await
    }

    pub async fn delete_file(
        &self,
        p: &Principal,
        id: &str,
        file: &str,
    ) -> Result<Read<Value>, AppError> {
        self.on_store(p, id, async {
            json(self.stores.delete_file(p, id, file).await?)
        })
        .await
    }
}
