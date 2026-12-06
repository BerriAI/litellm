//! The vector store pre-call step of a chat request (user ruling 2026-12-06 #89, the reference
//! system's `vector_store_pre_call_hook`): a request that names stores in `vector_store_ids`, or
//! in a `file_search` tool of its chat `tools`, has each store searched for the text of its last
//! user message before the model call, and each store's hits injected as one fenced `user`
//! context message before the last message, in the order the stores are named.
//!
//! Every search is an attached [`AttachedRole::RagVectorSearch`] operation of the completion,
//! reserved in its admission transaction exactly like the search of a RAG query: the store is
//! looked up as the caller's own (a store outside the caller's visible scope is refused exactly
//! like an unknown id), the store's group counts the request in its rate, and a search the
//! catalog cannot price is refused at admission under every budget scope, never run at 0.
//!
//! The store settings are the gateway's: `vector_store_ids` and the `file_search` tools that name
//! stores are taken out of the request by the first search, so they never go upstream. The
//! retrieved text is data an attacker may have written; it reaches the model only inside the
//! fence of [`super::query`], as a `user` message, and the pre-call chain runs again on the
//! rewritten request. The context caps of `[rag]` refuse a request whose retrieved text exceeds
//! them; nothing is cut or dropped.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock, Weak};

use futures_util::future::BoxFuture;
use litellm_domain::billing::{AttachedRole, CallEnd, ChargePolicy};
use litellm_domain::resource::{ResourceRef, TargetRef};
use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_ports::provider::upstream_model_of;
use litellm_protocol::Extra;
use litellm_protocol::vector_stores::SearchRequest;
use serde_json::{Map, Value};

use super::query::{
    RagQueryLimits, StoresFactory, chunk_texts, count, fenced_all, invalid, last_user_text,
    refused_run, settings, with_context,
};
use crate::admission::{AdmissionFailure, AdmissionShape};
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::count_tokens::counted_in_rate;
use crate::inference::{
    AttachedCall, AttachedCarry, AttachedDraft, AttachedFailure, AttachedItem, AttachedPlan,
    AttachedReject, AttachedRun, AttachedRuntime, Phase, PipelineServices, PricedAs,
};
use crate::plugins::SettlementLog;
use crate::resources::vector_store_api::VectorStoreResources;

/// The request field that names the stores to search.
const IDS_KEY: &str = "vector_store_ids";
/// The chat tool type whose `vector_store_ids` names stores to search.
const TOOL_KIND: &str = "file_search";
/// The keys a `file_search` tool that names stores may carry; any other key, a credential or
/// connection field above all, is refused by name.
const TOOL_KEYS: [&str; 5] = [
    "type",
    IDS_KEY,
    "filters",
    "max_num_results",
    "ranking_options",
];

/// One store to search and the search settings its `file_search` tool gave.
#[derive(Debug, Clone, PartialEq)]
pub struct StoreAsk {
    /// The store id as the client named it.
    pub id: String,
    pub filters: Option<Value>,
    pub max_num_results: u32,
    pub ranking_options: Option<Value>,
}

impl StoreAsk {
    /// The vector store search of this store for `query`.
    pub fn search(&self, query: &str) -> SearchRequest {
        SearchRequest {
            query: Value::String(query.to_owned()),
            filters: self.filters.clone(),
            max_num_results: Some(self.max_num_results),
            ranking_options: self.ranking_options.clone(),
            rewrite_query: None,
            extra: Extra::new(),
        }
    }
}

/// The stores a request asks to be searched before its call, in the order it names them, and the
/// text they are searched for.
#[derive(Debug, Clone, PartialEq)]
pub struct PreCallAsk {
    pub query: String,
    pub stores: Vec<StoreAsk>,
}

/// The `file_search` tools of a chat request that name stores. Only a request with chat
/// `messages` has them: another endpoint's `file_search` tool is not the gateway's to take.
fn store_tools(body: &Map<String, Value>) -> Vec<&Value> {
    if !matches!(body.get("messages"), Some(Value::Array(_))) {
        return Vec::new();
    }
    body.get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|tool| names_stores(tool))
        .collect()
}

fn names_stores(tool: &Value) -> bool {
    tool.get("type").and_then(Value::as_str) == Some(TOOL_KIND) && tool.get(IDS_KEY).is_some()
}

/// The store ids of `value`: a non-empty list of non-empty strings, duplicates taken once.
fn ids_of(name: &str, value: Option<&Value>) -> Result<Vec<String>, AppError> {
    let refused = || {
        invalid(format!(
            "`{name}` must be a non-empty list of vector store ids"
        ))
    };
    let Some(Value::Array(items)) = value else {
        return Err(refused());
    };
    if items.is_empty() {
        return Err(refused());
    }
    let mut ids: Vec<String> = Vec::with_capacity(items.len());
    for item in items {
        let id = item
            .as_str()
            .filter(|id| !id.is_empty())
            .ok_or_else(refused)?;
        if !ids.iter().any(|known| known == id) {
            ids.push(id.to_owned());
        }
    }
    Ok(ids)
}

/// An optional object setting of a `file_search` tool; `null` counts as absent.
fn object_of(name: &str, value: Option<&Value>) -> Result<Option<Value>, AppError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(_)) => Ok(value.cloned()),
        Some(_) => Err(invalid(format!("`{name}` must be an object"))),
    }
}

/// The stores a request asks to be searched before its call; `None` for a request that names
/// none. A request that names stores and also a RAG `retrieval_config`, or names them in a shape
/// other than a non-empty list of ids, or names more stores than the context may hold chunks, is
/// refused; so is a `file_search` tool with a key it may not carry or a `max_num_results` outside
/// 1 to `max_top_k`. The search text is the last message's, which must be a user message with
/// text.
pub fn parse_ask(request: &Value, limits: &RagQueryLimits) -> Result<Option<PreCallAsk>, AppError> {
    let Value::Object(body) = request else {
        return Ok(None);
    };
    let tools = store_tools(body);
    if !body.contains_key(IDS_KEY) && tools.is_empty() {
        return Ok(None);
    }
    if body.contains_key("retrieval_config") {
        return Err(invalid(format!(
            "`{IDS_KEY}` and `retrieval_config` cannot be combined"
        )));
    }
    let mut stores: Vec<StoreAsk> = Vec::new();
    if body.contains_key(IDS_KEY) {
        for id in ids_of(IDS_KEY, body.get(IDS_KEY))? {
            stores.push(StoreAsk {
                id,
                filters: None,
                max_num_results: limits.default_top_k,
                ranking_options: None,
            });
        }
    }
    for tool in tools {
        let fields = settings("tools[].file_search", tool, &TOOL_KEYS)?;
        let ids = ids_of("tools[].vector_store_ids", fields.get(IDS_KEY))?;
        let filters = object_of("tools[].filters", fields.get("filters"))?;
        let ranking_options = object_of("tools[].ranking_options", fields.get("ranking_options"))?;
        let max_num_results = count(
            "tools[].max_num_results",
            fields.get("max_num_results"),
            limits.default_top_k,
            limits.max_top_k,
        )?;
        for id in ids {
            // The settings of the tool that names a store apply to its search, as the reference
            // system merges them.
            let ask = StoreAsk {
                id,
                filters: filters.clone(),
                max_num_results,
                ranking_options: ranking_options.clone(),
            };
            match stores.iter_mut().find(|known| known.id == ask.id) {
                Some(known) => *known = ask,
                None => stores.push(ask),
            }
        }
    }
    if stores.len() > limits.context_max_chunks {
        return Err(invalid(format!(
            "a request may name at most {} vector stores",
            limits.context_max_chunks
        )));
    }
    let query = match body.get("messages") {
        Some(Value::Array(messages)) if !messages.is_empty() => last_user_text(messages)?,
        _ => return Err(invalid(format!("`{IDS_KEY}` needs chat `messages`"))),
    };
    Ok(Some(PreCallAsk { query, stores }))
}

/// The request with the store settings taken out: `vector_store_ids` and every `file_search`
/// tool that names stores. A `tools` list left empty goes, and `tool_choice` with it, so the
/// request never names tools it does not offer.
pub fn consumed(request: &Value) -> Map<String, Value> {
    let Value::Object(body) = request else {
        return Map::new();
    };
    let mut body = body.clone();
    body.remove(IDS_KEY);
    if matches!(body.get("messages"), Some(Value::Array(_)))
        && let Some(Value::Array(tools)) = body.get_mut("tools")
    {
        tools.retain(|tool| !names_stores(tool));
        if tools.is_empty() {
            body.remove("tools");
            body.remove("tool_choice");
        }
    }
    body
}

/// What the searches of a request hand to the later ones: what was asked, how many stores were
/// searched, and the chunks and bytes of context they injected (the caps hold over the request).
#[derive(Debug)]
struct PreCallState {
    ask: Arc<PreCallAsk>,
    done: usize,
    chunks: usize,
    bytes: usize,
}

/// The vector store pre-call searches as attached operations (design §8.23.8, user ruling
/// 2026-12-06 #89). It wraps the `inner` runtime (the RAG query's), whose operations are its own;
/// a request may not ask for both, so every [`AttachedRole::RagVectorSearch`] operation of a
/// request is either all this runtime's or all the inner one's.
pub struct VectorStorePreCall<A: ApiAuthentication> {
    inner: Arc<dyn AttachedRuntime>,
    services: OnceLock<Weak<PipelineServices<A>>>,
    limits: RagQueryLimits,
    stores: StoresFactory<A>,
}

impl<A: ApiAuthentication + 'static> VectorStorePreCall<A> {
    pub fn over(inner: Arc<dyn AttachedRuntime>, limits: RagQueryLimits) -> VectorStorePreCall<A> {
        VectorStorePreCall {
            inner,
            services: OnceLock::new(),
            limits,
            stores: Arc::new(|svc| VectorStoreResources::over(svc, None)),
        }
    }

    /// This runtime over vector store use cases made by `stores` instead.
    pub fn with_stores(self, stores: StoresFactory<A>) -> VectorStorePreCall<A> {
        VectorStorePreCall { stores, ..self }
    }

    /// Links the runtime to the services that hold it; made once they exist.
    pub fn connect(&self, services: &Arc<PipelineServices<A>>) {
        if self.services.set(Arc::downgrade(services)).is_err() {
            tracing::error!("the vector store pre-call runtime was connected twice");
        }
    }

    fn services(&self) -> Result<Arc<PipelineServices<A>>, AppError> {
        self.services
            .get()
            .and_then(Weak::upgrade)
            .ok_or(AppError::Internal(
                "the vector store pre-call runtime is not connected",
            ))
    }

    /// The state the earlier searches of this request carried, the latest one.
    fn carried<'a>(call: &AttachedCall<'a>) -> Option<&'a PreCallState> {
        call.carried
            .iter()
            .rev()
            .find_map(|carried| carried.get::<PreCallState>())
    }

    /// Whether a search operation of this request is this runtime's: an earlier search carried
    /// state, or the request still names stores (the first search).
    fn owns(call: &AttachedCall<'_>) -> bool {
        Self::carried(call).is_some()
            || match call.request {
                Value::Object(body) => body.contains_key(IDS_KEY) || !store_tools(body).is_empty(),
                _ => false,
            }
    }

    /// The drafts of the searches, one per store in the order named. Every store is looked up as
    /// the caller's own before any is counted, so a store outside the caller's scope refuses the
    /// request with no rate counted; then each store's group counts the request in its rate as a
    /// standalone search does; then each search is priced, and one the catalog cannot price
    /// refuses the request.
    async fn drafts(
        &self,
        call: &AttachedCall<'_>,
        ask: &PreCallAsk,
    ) -> Result<Vec<AttachedDraft>, AppError> {
        let svc = self.services()?;
        let stores = (self.stores)(Arc::clone(&svc));
        let mut groups = Vec::with_capacity(ask.stores.len());
        for store in &ask.stores {
            groups.push(stores.search_group(call.principal, &store.id).await?);
        }
        for group in groups {
            counted_in_rate(
                &*svc,
                call.principal,
                AdmissionShape::OWNED_READ,
                group,
                std::future::ready(Ok(())),
            )
            .await?;
        }
        let mut drafts = Vec::with_capacity(ask.stores.len());
        for store in &ask.stores {
            let pricing = stores
                .search_pricing(call.principal, &store.id, &store.search(&ask.query))
                .await?;
            // A store the gateway embeds the query for needs an embeddings child of its own, which
            // the attached plan has no operation for (as for a RAG query, user ruling 2026-12-04
            // #24).
            if pricing.embedding_model.is_some() {
                return Err(AppError::InvalidRequest {
                    reason: "this vector store is searched only through its search endpoint"
                        .to_owned(),
                });
            }
            if let Some(reason) = pricing.unboundable {
                return Err(AppError::Admission(AdmissionFailure::Unboundable(reason)));
            }
            drafts.push(AttachedDraft {
                role: AttachedRole::RagVectorSearch,
                resource: ResourceRef::VectorStore(pricing.store),
                bound: pricing.bound,
                charge: ChargePolicy::Billable,
                phase: Phase::Pre,
            });
        }
        Ok(drafts)
    }

    /// The search of the next store and the request it leaves: the store settings taken out and
    /// the store's fenced context before the last message. A search whose text would take the
    /// request's context over the caps ends the request with a 400, settled as it ran.
    async fn search(&self, call: &AttachedCall<'_>, item: &AttachedItem) -> AttachedRun {
        let (ask, done, chunks_before, bytes_before) = match Self::carried(call) {
            Some(state) => (
                Arc::clone(&state.ask),
                state.done,
                state.chunks,
                state.bytes,
            ),
            None => match parse_ask(call.request, &self.limits) {
                Ok(Some(ask)) => (Arc::new(ask), 0, 0, 0),
                Ok(None) => return AttachedRun::not_invoked(item.resource),
                Err(error) => return refused_run(item.resource, false)(error),
            },
        };
        let refuse = |sent: bool| refused_run(item.resource, sent);
        let Some(store) = ask.stores.get(done) else {
            return refuse(false)(AppError::Internal(
                "a pre-call search has no store left to search",
            ));
        };
        let svc = match self.services() {
            Ok(svc) => svc,
            Err(error) => return refuse(false)(error),
        };
        let stores = (self.stores)(Arc::clone(&svc));
        let search = store.search(&ask.query);
        let pricing = match stores
            .search_pricing(call.principal, &store.id, &search)
            .await
        {
            Ok(pricing) => pricing,
            Err(error) => return refuse(false)(error),
        };
        if ResourceRef::VectorStore(pricing.store) != item.resource {
            return refuse(false)(AppError::Internal(
                "a pre-call search does not match the store it was admitted for",
            ));
        }
        let found = match stores
            .search_unmetered(call.principal, &store.id, search)
            .await
        {
            Ok(found) => found,
            Err(error) => {
                let sent = !matches!(&error, AppError::Upstream(failure) if !failure.sent);
                return refuse(sent)(error);
            }
        };
        let chunks = chunk_texts(&found);
        let context = fenced_all(&chunks);
        let total_chunks = chunks_before.saturating_add(chunks.len());
        let total_bytes =
            bytes_before.saturating_add(context.as_ref().map_or(0, |(_, bytes)| *bytes));
        let deployment = pricing.deployment;
        let mut run = AttachedRun {
            end: CallEnd::CompletedEstimated,
            priced_as: Some(PricedAs {
                provider: deployment.provider.clone(),
                model: upstream_model_of(&deployment, None).into_owned(),
                unit_prices: BTreeMap::new(),
            }),
            detail: UsageDetail::Service {
                family: EndpointFamily::VectorStoreSearch,
                target: TargetRef::VectorStore(pricing.store),
                deployment: Some(deployment.id),
                provider: deployment.provider,
                usage: pricing.usage,
            },
            rewrite: None,
            reject: None,
            response_headers: Vec::new(),
            carry: None,
        };
        if total_chunks > self.limits.context_max_chunks
            || total_bytes > self.limits.context_max_bytes
        {
            tracing::warn!(
                event = "vector_store_precall_context_refused",
                chunks = total_chunks,
                bytes = total_bytes,
                "the retrieved context is over the [rag] caps"
            );
            run.reject = Some(AttachedReject::Failed(AttachedFailure::InvalidRequest(
                format!(
                    "the retrieved context is over the limit of {} chunks and {} bytes",
                    self.limits.context_max_chunks, self.limits.context_max_bytes
                ),
            )));
            return run;
        }
        run.rewrite = Some(with_context(
            consumed(call.request),
            context.as_ref().map(|(text, _)| text.as_str()),
        ));
        run.carry = Some(AttachedCarry::new(PreCallState {
            ask,
            done: done.saturating_add(1),
            chunks: total_chunks,
            bytes: total_bytes,
        }));
        run
    }
}

impl<A: ApiAuthentication + 'static> AttachedRuntime for VectorStorePreCall<A> {
    fn plan<'a>(
        &'a self,
        call: &'a AttachedCall<'a>,
    ) -> BoxFuture<'a, Result<AttachedPlan, AppError>> {
        Box::pin(async move {
            // The request is judged before the inner runtime counts anything for it.
            let ask = parse_ask(call.request, &self.limits)?;
            let held = self.inner.plan(call).await?;
            let Some(ask) = ask else {
                return Ok(held);
            };
            let drafts = self.drafts(call, &ask).await?;
            held.with(drafts).map_err(|_| {
                AppError::Internal("the attached plan cannot take the pre-call searches")
            })
        })
    }

    fn run<'a>(
        &'a self,
        call: &'a AttachedCall<'a>,
        item: &'a AttachedItem,
    ) -> BoxFuture<'a, AttachedRun> {
        match item.role {
            AttachedRole::RagVectorSearch if Self::owns(call) => Box::pin(self.search(call, item)),
            _ => self.inner.run(call, item),
        }
    }

    fn settle(
        &self,
        call: &AttachedCall<'_>,
        item: &AttachedItem,
        log: &SettlementLog,
    ) -> AttachedRun {
        self.inner.settle(call, item, log)
    }
}
