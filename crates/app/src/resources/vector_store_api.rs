//! The vector store use cases as the HTTP surface calls them: the answers as JSON, counted in the
//! request rate of the caller's scopes (rpm only, nothing is reserved or billed here), except a
//! search.
//!
//! A search is a Call of the vector store, which has no model of its own. It is admitted with an
//! operation priced from the catalog entry of the deployment serving the store: one query per
//! query string plus the query text bytes as the embedding input bound, settled on that estimate
//! (design §8.18.3 A, vector store search).

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;
use std::time::Instant;

use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::models::Resolution;
use litellm_domain::billing::{
    CallEnd, ChargePolicy, OperationRole, SettlementContract, Slot, UsageOrigin,
};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{Unboundable, UpperBound, price_upper_bound};
use litellm_domain::ids::{ModelGroupId, RequestId, VectorStoreId};
use litellm_domain::money::Quantity;
use litellm_domain::ratelimit::InputTokens;
use litellm_domain::resource::{ResourceRef, TargetRef};
use litellm_domain::router::Timeouts;
use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_ports::billing::OperationKey;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{PARAM_EMBEDDING_MODEL, VectorQuery, upstream_model_of};
use litellm_protocol::vector_stores::{
    CreateFileRequest, CreateRequest, SearchRequest, SearchResponse, UpdateFileRequest,
    UpdateRequest,
};
use litellm_protocol::{Extra, embeddings};
use serde::Serialize;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use super::Deleters;
use super::misc::ListQuery;
use super::vector_stores::{
    FileCopier, VectorStoreFilesEndpoint, VectorStoreUpstream, VectorStores, VectorStoresEndpoint,
};
use crate::admission::{AdmissionFailure, AdmissionShape, CallPlan, PlannedOp};
use crate::auth::{Principal, resolve_requested_model};
use crate::billing::{Pricing, settle_item_at_reservation, settle_item_for_end};
use crate::error::{AppError, bounded_count};
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::count_tokens::counted_in_rate;
use crate::inference::{PipelineServices, price_version, settle_with_retries, zero_bound};
use crate::responses::read::Read;
use crate::router::group_deployments;
use crate::subcall::{SubCallError, SubCallOpts, SubCallParent, SubCallRunner, SubCallShape};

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

fn limit_of(query: &ListQuery) -> Result<u32, AppError> {
    bounded_count(query.limit, DEFAULT_LIMIT, MAX_LIMIT, "limit")
}

/// What a search is billed on: one query per query string, and the bytes of the query text as
/// the upper bound of the embedding input tokens of a provider that embeds the query itself
/// (`gateway_embeds` false; when the gateway embeds it, those tokens are the embedding call's).
/// `None` for a request whose cost cannot be bounded, a query that is not text or one the
/// provider rewrites with a model of its own.
fn search_usage(request: &SearchRequest, gateway_embeds: bool) -> Option<Usage> {
    if request.rewrite_query == Some(true) {
        return None;
    }
    let texts: Vec<&str> = match &request.query {
        Value::String(text) => vec![text.as_str()],
        Value::Array(items) => items
            .iter()
            .map(Value::as_str)
            .collect::<Option<Vec<_>>>()?,
        _ => return None,
    };
    let bytes = texts.iter().try_fold(0_u64, |sum, text| {
        sum.checked_add(u64::try_from(text.len()).ok()?)
    })?;
    // A store searched by the gateway's query vector runs one search for the joined text.
    let queries = if gateway_embeds {
        1
    } else {
        u64::try_from(texts.len()).ok()?.max(1)
    };
    Some(Usage {
        input_uncached: if gateway_embeds { 0 } else { bytes },
        service: BTreeMap::from([(
            ServiceUnit::SearchQueries { tier: None },
            Quantity::from_u64(queries),
        )]),
        ..Usage::estimated()
    })
}

/// A search as it is priced: see [`VectorStoreResources::search_pricing`].
pub struct SearchPricing {
    pub store: VectorStoreId,
    pub deployment: DeploymentRow,
    pub usage: Usage,
    pub prices: litellm_domain::cost::price::Prices,
    pub adjustments: litellm_domain::cost::price::Adjustments,
    pub bound: UpperBound,
    pub unboundable: Option<Unboundable>,
    pub price: litellm_domain::cost::version::PriceVersion,
    pub priced_at: jiff::Timestamp,
    /// The model group the gateway embeds the query with, for a store searched by vector (user
    /// ruling 2026-12-04 #24); `None` for a provider that embeds the query itself.
    pub embedding_model: Option<String>,
}

/// The embedding of a search's query: the model group the store declares and the query text.
struct QueryEmbedding {
    model: String,
    text: String,
}

/// What became of a search: the store was asked (with its answer or failure), or it was not
/// asked because the query embedding failed first.
enum Searched {
    Asked(Result<SearchResponse, AppError>),
    NotAsked(AppError),
}

/// A failed query embedding as the client sees it. A refused admission stays one, a model the
/// caller may not use is not found, and the rest name nothing of the embedding call.
fn embedding_failure(error: SubCallError) -> AppError {
    match error {
        SubCallError::BudgetDenied(failure) => AppError::Admission(failure),
        SubCallError::Upstream(failure) => AppError::Upstream(failure),
        SubCallError::Cancelled => AppError::Cancelled,
        SubCallError::Timeout => AppError::Internal("the query embedding timed out"),
        SubCallError::Internal("model_unavailable") => AppError::ModelNotFound,
        SubCallError::Internal(_) => AppError::Internal("the query embedding failed"),
    }
}

fn search_plan(
    group: ModelGroupId,
    deployment: &DeploymentRow,
    store: VectorStoreId,
    key: OperationKey,
    (bound, priced_at): (UpperBound, jiff::Timestamp),
    unboundable: Option<Unboundable>,
) -> CallPlan {
    CallPlan {
        captured_model: None,
        served_group: group,
        deployment: Some(deployment.id),
        provider: Some(deployment.provider.clone()),
        tags: Vec::new(),
        requested_class: None,
        end_user: RequestIdentities {
            header: None,
            body_user: None,
            anthropic_user_id: None,
            safety_identifier: None,
        },
        input: InputTokens {
            uncached: 0,
            cache_read: 0,
        },
        max_output: 0,
        unboundable,
        n: 1,
        ops: vec![PlannedOp {
            key,
            role: OperationRole::Primary,
            parent: None,
            origin: UsageOrigin::User,
            resource: ResourceRef::VectorStore(store),
            contract: SettlementContract::Metered,
            charge: ChargePolicy::Billable,
            bound,
            priced_at,
        }],
        admit_effects: Vec::new(),
    }
}

impl<A: ApiAuthentication + 'static> VectorStoreResources<A> {
    pub fn over(
        svc: Arc<PipelineServices<A>>,
        copier: Option<Arc<dyn FileCopier>>,
    ) -> VectorStoreResources<A> {
        let upstream = upstream_of(&svc);
        let stores = VectorStores::new(
            Arc::clone(&svc.resources),
            Arc::new(VectorStoresEndpoint::new(Arc::clone(&upstream))),
            Arc::new(VectorStoreFilesEndpoint::new(Arc::clone(&upstream))),
            upstream,
            copier,
        );
        VectorStoreResources::with_stores(svc, stores)
    }

    pub fn with_stores(
        svc: Arc<PipelineServices<A>>,
        stores: VectorStores,
    ) -> VectorStoreResources<A> {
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
            .list(p, query.after.as_deref(), limit_of(query)?)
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

    /// What a search of the store `id` is priced as: the store and deployment that serve it, the
    /// usage the bound is computed on and the bound itself. The store is looked up as the
    /// principal's own, so one it may not use is not found.
    pub async fn search_pricing(
        &self,
        p: &Principal,
        id: &str,
        body: &SearchRequest,
    ) -> Result<SearchPricing, AppError> {
        let (store, deployment) = self.stores.search_target(p, id).await?;
        let embedding_model = if self.stores.searches_by_vector(&deployment) {
            let declared = deployment
                .params
                .provider
                .get(PARAM_EMBEDDING_MODEL)
                .filter(|model| !model.trim().is_empty())
                .cloned()
                .ok_or_else(|| {
                    tracing::error!(event = "vector_store_embedding_model_not_declared",
                        deployment = %deployment.id);
                    AppError::InvalidRequest {
                        reason: "the vector store declares no embedding model".to_owned(),
                    }
                })?;
            Some(declared)
        } else {
            None
        };
        let usage = search_usage(body, embedding_model.is_some()).ok_or(
            AdmissionFailure::Unboundable(Unboundable {
                unit: "search_queries",
                reason: "query_not_boundable",
            }),
        )?;
        let svc = &*self.svc;
        let snapshot = svc.snapshot.load();
        let price = price_version(&snapshot)?;
        // One instant prices the call: the entry the bound and the settlement share is resolved at it.
        let priced_at = svc.clock.now();
        let entry = snapshot.priced_entry(
            &deployment,
            &upstream_model_of(&deployment, None),
            priced_at,
        );
        let prices = entry
            .as_ref()
            .map(|e| e.lowered.prices.clone())
            .unwrap_or_default();
        let adjustments = entry
            .as_ref()
            .map(|e| e.lowered.adjustments.clone())
            .unwrap_or_default();
        let ctx = PricingContext {
            at: priced_at,
            explicit_cache: false,
            price_version: price,
        };
        // A store whose deployment has no price for its search queries is refused by admission
        // under every scope (`price_missing`, user ruling 2026-12-06): the zero bound is only the
        // placeholder a hard budget judges for any other reason.
        let (bound, unboundable) = match price_upper_bound(&prices, &adjustments, &usage, &ctx) {
            Ok(bound) => (bound, None),
            Err(reason) => (zero_bound(price), Some(reason)),
        };
        Ok(SearchPricing {
            store,
            deployment,
            usage,
            prices,
            adjustments,
            bound,
            unboundable,
            price,
            priced_at,
            embedding_model,
        })
    }

    /// The query embedding of a search of a store searched by vector, checked before anything is
    /// admitted: the query must be text, the caller must be allowed the embedding model, and every
    /// deployment of the model's group the caller may be routed to must price the query's tokens
    /// (an unpriced model is refused, never embedded at no charge).
    fn query_embedding(
        &self,
        p: &Principal,
        model: &str,
        body: &SearchRequest,
    ) -> Result<QueryEmbedding, AppError> {
        let text = VectorQuery::text_of(body).ok_or_else(|| AppError::InvalidRequest {
            reason: "the query must be non-empty text of at most 32000 characters".to_owned(),
        })?;
        let snapshot = self.svc.snapshot.load();
        let group = match resolve_requested_model(&snapshot, p, model) {
            Resolution::Resolved(resolved) => resolved.group,
            Resolution::Unavailable(group) => return Err(AppError::ModelUnavailable { group }),
            Resolution::NotFound => return Err(AppError::ModelNotFound),
        };
        let price = price_version(&snapshot)?;
        let at = self.svc.clock.now();
        let ctx = PricingContext {
            at,
            explicit_cache: false,
            price_version: price,
        };
        let usage = Usage {
            input_uncached: u64::try_from(text.len()).unwrap_or(u64::MAX),
            ..Usage::estimated()
        };
        let rows = group_deployments(&snapshot, p, group);
        if rows.is_empty() {
            return Err(AppError::ModelUnavailable { group });
        }
        for row in &rows {
            let entry = snapshot.priced_entry(row, &upstream_model_of(row, None), at);
            let prices = entry
                .as_ref()
                .map(|e| e.lowered.prices.clone())
                .unwrap_or_default();
            let adjustments = entry
                .as_ref()
                .map(|e| e.lowered.adjustments.clone())
                .unwrap_or_default();
            price_upper_bound(&prices, &adjustments, &usage, &ctx)
                .map_err(|reason| AppError::Admission(AdmissionFailure::Unboundable(reason)))?;
        }
        Ok(QueryEmbedding {
            model: model.to_owned(),
            text,
        })
    }

    /// The query vector, embedded as a call of the caller: a child of the search operation
    /// `parent`, admitted, limited and settled like the caller's own embeddings call.
    async fn query_vector(
        &self,
        p: &Principal,
        parent: RequestId,
        embedding: &QueryEmbedding,
    ) -> Result<Vec<f32>, AppError> {
        let timeout = Timeouts::default().total_non_stream;
        let now = Instant::now();
        let parent = SubCallParent {
            principal: Arc::new(p.clone()),
            request_id: Some(parent),
            origin: UsageOrigin::RagSubcall,
            cancel: CancellationToken::new(),
            deadline: now.checked_add(timeout).unwrap_or(now),
        };
        let request = embeddings::Request {
            model: embedding.model.clone(),
            input: embeddings::Input::Text(embedding.text.clone()),
            encoding_format: None,
            dimensions: None,
            user: None,
            extra: Extra::new(),
        };
        let opts = SubCallOpts {
            timeout,
            shape: SubCallShape::Independent,
        };
        let reply = SubCallRunner::new(Arc::clone(&self.svc))
            .embed(&parent, request, opts)
            .await
            .map_err(embedding_failure)?;
        reply
            .vectors
            .into_iter()
            .next()
            .filter(|vector| !vector.is_empty() && vector.iter().all(|value| value.is_finite()))
            .ok_or_else(|| {
                tracing::error!(
                    event = "vector_store_query_vector_unusable",
                    model = %embedding.model
                );
                AppError::Internal("the embedding model returned no usable query vector")
            })
    }

    /// The group a request on the store `id` is counted under; the store is looked up as the
    /// principal's own, so one it may not use is not found.
    pub async fn search_group(&self, p: &Principal, id: &str) -> Result<ModelGroupId, AppError> {
        self.store_group(p, id).await
    }

    /// The search of the store `id` without admission or settlement of its own: it is admitted by
    /// the attached plan of the request it belongs to (the RAG retrieval, after the store's group
    /// was counted in the rate and the store looked up as the principal's own) and settles there.
    pub(crate) async fn search_unmetered(
        &self,
        p: &Principal,
        id: &str,
        body: SearchRequest,
    ) -> Result<Value, AppError> {
        json(self.stores.search(p, id, body).await?.response)
    }

    pub async fn search(
        &self,
        p: &Principal,
        id: &str,
        body: SearchRequest,
    ) -> Result<Read<Value>, AppError> {
        let group = self.store_group(p, id).await?;
        let SearchPricing {
            store,
            deployment,
            usage,
            prices,
            adjustments,
            bound,
            unboundable,
            price,
            priced_at,
            embedding_model,
        } = self.search_pricing(p, id, &body).await?;
        let embedding = embedding_model
            .map(|model| self.query_embedding(p, &model, &body))
            .transpose()?;
        let svc = &*self.svc;
        let key = OperationKey {
            request_id: RequestId::from_ulid(svc.ids.ulid()),
            attempt_index: 0,
            part_index: 0,
            slot: Slot::PRIMARY,
        };
        let plan = search_plan(
            group,
            &deployment,
            store,
            key,
            (bound, priced_at),
            unboundable,
        );
        let mut ticket = svc
            .admission
            .admit(p, AdmissionShape::VECTOR_STORE_SEARCH, plan)
            .await?;
        let ratelimit = ticket.headers().clone();
        if let Err(failure) = svc.admission.dispatch(&mut ticket, &[key]).await {
            svc.admission.abandon(ticket).await;
            return Err(failure.into());
        }
        let searched = match embedding {
            None => Searched::Asked(
                self.stores
                    .search(p, id, body)
                    .await
                    .map(|found| found.response),
            ),
            Some(embedding) => match self.query_vector(p, key.request_id, &embedding).await {
                Ok(vector) => {
                    let query = VectorQuery {
                        request: body,
                        text: embedding.text,
                        vector,
                    };
                    Searched::Asked(
                        self.stores
                            .search_by_vector(p, id, query)
                            .await
                            .map(|found| found.response),
                    )
                }
                Err(error) => Searched::NotAsked(error),
            },
        };
        let (outcome, end, usage) = match searched {
            Searched::Asked(found) => {
                let outcome = found.and_then(json);
                let (end, usage) = match &outcome {
                    Ok(_) => (CallEnd::CompletedEstimated, usage),
                    Err(AppError::Upstream(failure)) if !failure.sent => {
                        (CallEnd::NotInvoked, Usage::estimated())
                    }
                    Err(_) => (CallEnd::NoEvidence, Usage::estimated()),
                };
                (outcome, end, usage)
            }
            Searched::NotAsked(error) => (Err(error), CallEnd::NotInvoked, Usage::estimated()),
        };
        let item = ticket.operations().first().and_then(|admitted| {
            let pricing = Pricing {
                prices: &prices,
                adjustments: &adjustments,
                ctx: PricingContext {
                    at: admitted.event_at,
                    explicit_cache: false,
                    price_version: price,
                },
            };
            let detail = |usage: Usage| UsageDetail::Service {
                family: EndpointFamily::VectorStoreSearch,
                target: TargetRef::VectorStore(store),
                deployment: Some(deployment.id),
                provider: deployment.provider.clone(),
                usage,
            };
            // Usage that cannot be priced settles at the reservation, never at 0 and never left
            // to lease recovery (user rulings 2026-12-05).
            Some(
                settle_item_for_end(admitted.id, end, detail(usage), &pricing).unwrap_or_else(
                    |error| {
                        tracing::warn!(
                            event = "vector_store_search_settled_at_reservation",
                            %error
                        );
                        settle_item_at_reservation(
                            admitted.id,
                            detail(Usage::estimated()),
                            &pricing,
                            None,
                        )
                    },
                ),
            )
        });
        if let Err(error) = settle_with_retries(
            &*svc.admission,
            svc.cfg.settle_retries,
            ticket,
            item.into_iter().collect(),
            0,
        )
        .await
        {
            tracing::error!(event = "vector_store_search_settlement_failed", %error);
        }
        outcome.map(|body| Read { body, ratelimit })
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
                    .list_files(p, id, query.after.as_deref(), limit_of(query)?)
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

    /// Not billed: an attribute update meters no unit (ruling 68 bills neither attach nor ingest).
    pub async fn update_file(
        &self,
        p: &Principal,
        id: &str,
        file: &str,
        body: UpdateFileRequest,
    ) -> Result<Read<Value>, AppError> {
        self.on_store(p, id, async {
            json(self.stores.update_file(p, id, file, body).await?)
        })
        .await
    }

    /// Not billed: reading the parsed text of an attached file meters no unit.
    pub async fn file_content(
        &self,
        p: &Principal,
        id: &str,
        file: &str,
    ) -> Result<Read<Value>, AppError> {
        self.on_store(p, id, async {
            json(self.stores.file_content(p, id, file).await?)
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
