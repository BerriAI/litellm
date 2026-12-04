//! Search-only vector stores (user rulings 2026-12-04 #24 and #25, design §8.18.3 C table): a
//! store is an index or collection that already exists upstream, and the deployment that serves it
//! names it in [`PARAM_VECTOR_STORE_ID`]. Creating a store registers that name as the provider
//! reference of a gateway store without any upstream call; the name never comes from the client,
//! so a client cannot reach another index under the deployment's credential. Every write is
//! refused (no file is attached, nothing is ingested), deleting a store only removes the
//! registration, and the upstream index is never touched by it.
//!
//! The pieces here are what every such adapter shares: the registration, the refusals, the caps
//! of a search (they refuse, never clamp) and the shape of a search answer.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::SystemTime;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use http::{HeaderMap, HeaderValue, Method};
use litellm_domain::cost::bound::Unboundable;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_ports::provider::{
    Call, Capabilities, CostBoundProvider, Created, DeleteOutcome, DeploymentView, FamilyPorts,
    PARAM_EMBEDDING_MODEL, ParamMatrix, ProtocolSet, ProviderFuture, ProviderPorts,
    ProviderResourceRef, ResolvedCredentials, UnaryResult, UpstreamError, VectorQuery,
    VectorStoresProvider,
};
use litellm_protocol::vector_stores::{
    CreateRequest, SearchRequest, SearchResponse, SearchResult, UpdateRequest, VectorStore,
};
use litellm_protocol::{Extra, Nullable};
use litellm_util::secret::SecretValue;
use serde_json::Value;
use url::Url;

use crate::send::Sender;
use crate::transport::PodRoute;

/// Deployment parameter: the upstream index, collection or knowledge base the deployment serves.
pub const PARAM_VECTOR_STORE_ID: &str = "vector_store_id";
/// The results a search returns when it names no `max_num_results`.
pub const DEFAULT_MAX_RESULTS: u32 = 10;
/// The most results a search may ask for; more is refused, not clamped.
pub const MAX_RESULTS: u32 = 50;
/// The largest search answer read.
pub const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
/// The longest upstream store name.
const MAX_NAME_BYTES: usize = 255;
const BEARER_PREFIX: &str = "Bearer ";
const JSON: &str = "application/json";

/// A request the adapter refuses before anything is sent.
pub fn refused() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::BadRequest,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

/// A deployment the adapter cannot serve (a configuration the operator must fix); nothing is
/// sent.
pub fn misconfigured(what: &'static str) -> UpstreamError {
    tracing::error!(what, "vector_store_deployment_misconfigured");
    UpstreamError {
        class: UpstreamErrorClass::Server,
        ..refused()
    }
}

/// An answer that is not the protocol's shape.
pub fn malformed() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Server,
        sent: true,
        ..refused()
    }
}

/// A name that may be used as an upstream index, collection or path segment: 1 to 255 bytes of
/// ASCII letters, digits and `.`, `_`, `-`, `:`, not `.` or `..` and not starting with `-`.
pub fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_NAME_BYTES
        && name != "."
        && name != ".."
        && !name.starts_with('-')
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-' | b':'))
}

/// The deployment parameter `name`, which must be a [`valid_name`] when it is set.
pub fn named_param<'a>(
    d: &'a DeploymentView<'_>,
    name: &'static str,
) -> Result<Option<&'a str>, UpstreamError> {
    match d.provider_params.get(name).map(String::as_str) {
        None => Ok(None),
        Some(value) if valid_name(value) => Ok(Some(value)),
        Some(_) => Err(misconfigured(name)),
    }
}

/// The upstream store the deployment names.
pub fn store_of<'a>(d: &'a DeploymentView<'_>) -> Result<&'a str, UpstreamError> {
    named_param(d, PARAM_VECTOR_STORE_ID)?.ok_or_else(|| misconfigured(PARAM_VECTOR_STORE_ID))
}

/// The upstream name a stored reference holds, checked again before it is used.
pub fn reference_name(store: &ProviderResourceRef) -> Result<&str, UpstreamError> {
    let name = store.expose();
    if valid_name(name) {
        Ok(name)
    } else {
        Err(misconfigured("stored vector store reference"))
    }
}

/// The view of a registered store; the gateway row keeps its name and metadata.
pub fn view_of(store: &str, name: Option<String>) -> VectorStore {
    VectorStore {
        id: store.to_owned(),
        object: Some("vector_store".to_owned()),
        status: Some("completed".to_owned()),
        name,
        usage_bytes: None,
        file_counts: None,
        extra: Extra::new(),
    }
}

/// Registers the store the deployment names. The request may carry a name, a description and
/// metadata only: files, a chunking strategy, an expiry or any other field would ask the
/// upstream for a write, and are refused. `embeds` is whether the gateway embeds the query, in
/// which case the deployment must declare its embedding model; `required` are the further
/// deployment parameters the adapter cannot search without.
pub fn register(
    call: &Call<'_, CreateRequest>,
    embeds: bool,
    required: &[&'static str],
) -> Result<Created<VectorStore>, UpstreamError> {
    let request = &call.request;
    if request.file_ids.is_some()
        || request.chunking_strategy.is_some()
        || request.expires_after.is_some()
        || !request.extra.is_empty()
    {
        tracing::debug!("search_only_vector_store_create_carries_a_write");
        return Err(refused());
    }
    let d = call.deployment;
    let store = store_of(d)?;
    if embeds
        && d.provider_params
            .get(PARAM_EMBEDDING_MODEL)
            .is_none_or(|model| model.trim().is_empty())
    {
        return Err(misconfigured(PARAM_EMBEDDING_MODEL));
    }
    if let Some(missing) = required
        .iter()
        .copied()
        .find(|name| d.provider_params.get(*name).is_none_or(String::is_empty))
    {
        return Err(misconfigured(missing));
    }
    Ok(Created {
        reference: ProviderResourceRef::new(store),
        view: view_of(store, request.name.clone()),
    })
}

/// `register` as the port's future.
pub fn registered<'a>(
    call: Call<'a, CreateRequest>,
    embeds: bool,
    required: &'a [&'static str],
) -> ProviderFuture<'a, Created<VectorStore>> {
    Box::pin(std::future::ready(register(&call, embeds, required)))
}

/// The current view of a registered store, without an upstream call.
pub fn current(store: &ProviderResourceRef) -> ProviderFuture<'_, VectorStore> {
    Box::pin(std::future::ready(
        reference_name(store).map(|name| view_of(name, None)),
    ))
}

/// An update changes the gateway row only; a field that would change the upstream is refused.
pub fn renamed<'a>(
    store: &'a ProviderResourceRef,
    request: &'a UpdateRequest,
) -> ProviderFuture<'a, VectorStore> {
    let renamed = if request.expires_after.is_some() || !request.extra.is_empty() {
        Err(refused())
    } else {
        reference_name(store).map(|name| view_of(name, request.name.clone()))
    };
    Box::pin(std::future::ready(renamed))
}

/// Deleting a store removes the registration only; the upstream index stays as it is.
pub fn unregistered<'a>() -> ProviderFuture<'a, DeleteOutcome> {
    Box::pin(std::future::ready(Ok(DeleteOutcome::Deleted)))
}

/// Files are never attached to a search-only store: the ingest is refused before anything is
/// sent.
pub fn ingest_refused<'a, T: Send + 'a>() -> BoxFuture<'a, Result<T, UpstreamError>> {
    tracing::debug!("search_only_vector_store_ingest_refused");
    Box::pin(std::future::ready(Err(refused())))
}

/// A search-only adapter serves no model protocol and forwards no parameter.
pub fn capabilities() -> Capabilities {
    Capabilities {
        native: ProtocolSet::EMPTY,
        params: ParamMatrix::default(),
        usage_source: BTreeMap::new(),
        max_batch: None,
        tokenizer: None,
        count_tokens_native: false,
        assistant_prefill: false,
    }
}

/// A search is priced by the gateway from the store's catalog entry, never through a model
/// call's bound.
pub fn not_a_model_call() -> Unboundable {
    Unboundable {
        unit: "vector_store",
        reason: "not_a_model_call",
    }
}

/// The query text of a request ([`VectorQuery::text_of`]); a query that is not text, is blank or
/// is too long is refused.
pub fn query_text(request: &SearchRequest) -> Result<String, UpstreamError> {
    VectorQuery::text_of(request).ok_or_else(refused)
}

/// The results a search asks for: [`DEFAULT_MAX_RESULTS`] when unnamed, refused outside 1 to
/// [`MAX_RESULTS`].
pub fn max_results(request: &SearchRequest) -> Result<u32, UpstreamError> {
    match request.max_num_results {
        None => Ok(DEFAULT_MAX_RESULTS),
        Some(count) if (1..=MAX_RESULTS).contains(&count) => Ok(count),
        Some(_) => Err(refused()),
    }
}

/// Refuses every optional field of `request` the adapter does not map: `filters`,
/// `ranking_options` and `rewrite_query` unless listed in `mapped`, and any field beyond the
/// OpenAI ones unless listed in `extra`.
pub fn only(
    request: &SearchRequest,
    mapped: &[&str],
    extra: &[&str],
) -> Result<(), UpstreamError> {
    let set = [
        ("filters", request.filters.is_some()),
        ("ranking_options", request.ranking_options.is_some()),
        ("rewrite_query", request.rewrite_query.is_some()),
    ];
    let unmapped = set
        .iter()
        .find(|(name, present)| *present && !mapped.contains(name))
        .map(|(name, _)| *name)
        .or_else(|| {
            request
                .extra
                .keys()
                .map(String::as_str)
                .find(|name| !extra.contains(name))
        });
    match unmapped {
        Some(name) => {
            tracing::debug!(field = name, "vector_store_search_field_refused");
            Err(refused())
        }
        None => Ok(()),
    }
}

/// The query vector of a search, refused when it is empty or holds a value that is not finite.
pub fn checked_vector(vector: &[f32]) -> Result<&[f32], UpstreamError> {
    if vector.is_empty() || !vector.iter().all(|value| value.is_finite()) {
        return Err(refused());
    }
    Ok(vector)
}

/// One hit of an answer: its text parts become the `content` list.
pub fn hit(
    file_id: Option<String>,
    filename: Option<String>,
    score: Option<f64>,
    texts: impl IntoIterator<Item = String>,
    attributes: Option<Value>,
) -> SearchResult {
    SearchResult {
        file_id: file_id.map_or(Nullable::Null, Nullable::Value),
        filename,
        score,
        attributes,
        content: Some(Value::Array(
            texts
                .into_iter()
                .map(|text| serde_json::json!({ "type": "text", "text": text }))
                .collect(),
        )),
        extra: Extra::new(),
    }
}

/// A search answer of one page.
pub fn page(query: &str, data: Vec<SearchResult>) -> SearchResponse {
    SearchResponse {
        object: Some("vector_store.search_results.page".to_owned()),
        search_query: Some(Value::String(query.to_owned())),
        data,
        has_more: Some(false),
        next_page: Nullable::Absent,
        extra: Extra::new(),
    }
}

/// The usage a search reports: one request, estimated. The gateway settles the search on the
/// units it priced at admission.
pub fn search_usage() -> Usage {
    Usage {
        requests: 1,
        ..Usage::estimated()
    }
}

/// The search of a store searched by a gateway query vector without one: refused before anything
/// is sent (the gateway routes such a store to `search_vector_on`).
pub fn vector_required<'a>() -> UnaryResult<'a, SearchResponse> {
    tracing::debug!("vector_store_search_without_query_vector_refused");
    Box::pin(std::future::ready(Err(refused())))
}

/// The provider ports of a search-only adapter: its vector store family and its bound.
pub fn ports_of<A>(adapter: A) -> ProviderPorts
where
    A: VectorStoresProvider + CostBoundProvider + 'static,
{
    let adapter = Arc::new(adapter);
    ProviderPorts {
        chat: None,
        messages: None,
        responses: None,
        completions: None,
        embeddings: None,
        count_tokens: None,
        models: None,
        families: FamilyPorts {
            vector_stores: Some(Arc::clone(&adapter) as Arc<dyn VectorStoresProvider>),
            ..FamilyPorts::default()
        },
        bound: adapter,
    }
}

/// The bearer credential of `key`; `None` for a blank key.
pub fn bearer(key: &SecretValue) -> Option<ResolvedCredentials> {
    let raw = key.expose().trim();
    let token = raw.strip_prefix(BEARER_PREFIX).unwrap_or(raw).trim();
    (!token.is_empty()).then(|| ResolvedCredentials::Header {
        name: AUTHORIZATION,
        value: SecretValue::new(format!("{BEARER_PREFIX}{token}")),
    })
}

/// Puts the deployment's header credential on `headers`. A call without one, or with a
/// credential of another kind, is refused before anything is sent: the upstream index is never
/// searched without the deployment owner's own credential.
pub fn authorized(
    headers: &mut HeaderMap,
    credentials: &ResolvedCredentials,
) -> Result<(), UpstreamError> {
    let ResolvedCredentials::Header { name, value } = credentials else {
        tracing::error!("vector_store_credential_kind_refused");
        return Err(auth_refused());
    };
    let mut value = HeaderValue::from_str(value.expose()).map_err(|_| auth_refused())?;
    value.set_sensitive(true);
    headers.insert(name.clone(), value);
    Ok(())
}

/// Signs `request` with the deployment's AWS credential for `service` in `region`; any other
/// credential kind is refused before anything is sent.
pub async fn aws_signed(
    request: &mut http::Request<Bytes>,
    credentials: &ResolvedCredentials,
    service: &str,
    region: &str,
    at: SystemTime,
) -> Result<(), UpstreamError> {
    let ResolvedCredentials::AwsSigV4(signer) = credentials else {
        tracing::error!(service, "vector_store_credential_kind_refused");
        return Err(auth_refused());
    };
    signer
        .sign(request, service, region, at)
        .await
        .map_err(|error| {
            tracing::error!(%error, service, "vector_store_request_signing_failed");
            auth_refused()
        })
}

/// A JSON `POST` of `body` to `url` with `headers` beside the content type and accept.
pub fn json_post(
    url: &Url,
    mut headers: HeaderMap,
    body: &Value,
) -> Result<http::Request<Bytes>, UpstreamError> {
    let bytes = serde_json::to_vec(body).map_err(|_| misconfigured("search request encoding"))?;
    headers.insert(CONTENT_TYPE, HeaderValue::from_static(JSON));
    headers.insert(ACCEPT, HeaderValue::from_static(JSON));
    let mut request = http::Request::builder()
        .method(Method::POST)
        .uri(url.as_str())
        .body(Bytes::from(bytes))
        .map_err(|_| misconfigured("search request"))?;
    *request.headers_mut() = headers;
    Ok(request)
}

/// One search exchange of `call` through the deployment's `Transport` (its URL policy and
/// egress), within the attempt's window: the body of a 2xx answer of at most
/// [`MAX_RESPONSE_BYTES`].
pub async fn exchange<R>(
    sender: &Sender,
    call: &Call<'_, R>,
    request: http::Request<Bytes>,
) -> Result<Bytes, UpstreamError> {
    let out = sender.wrap(call.deployment, PodRoute::of(call), request)?;
    sender
        .exchange(out, &call.timeouts, call.request_budget, MAX_RESPONSE_BYTES)
        .await
}

fn auth_refused() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Auth,
        ..refused()
    }
}

/// Implements [`VectorStoresProvider`] for a search-only adapter: registration, the synthesized
/// views, the unregistering delete and the refused file ingest of this module, plus the search
/// methods the adapter writes in the braces. `embeds` is whether the gateway embeds the query
/// (the deployment must then declare its embedding model); `required` lists the deployment
/// parameters a store cannot be registered without.
#[macro_export]
macro_rules! search_only_vector_store {
    ($adapter:ty, embeds: $embeds:expr, required: $required:expr, { $($search:tt)* }) => {
        impl ::litellm_ports::provider::VectorStoresProvider for $adapter {
            fn create_on<'a>(
                &'a self,
                call: ::litellm_ports::provider::Call<
                    'a,
                    ::litellm_protocol::vector_stores::CreateRequest,
                >,
            ) -> ::litellm_ports::provider::ProviderFuture<
                'a,
                ::litellm_ports::provider::Created<::litellm_protocol::vector_stores::VectorStore>,
            > {
                $crate::vector_search::registered(call, $embeds, $required)
            }

            fn get_on<'a>(
                &'a self,
                _: &'a ::litellm_ports::provider::DeploymentView<'a>,
                _: &'a ::litellm_ports::provider::ResolvedCredentials,
                store: &'a ::litellm_ports::provider::ProviderResourceRef,
            ) -> ::litellm_ports::provider::ProviderFuture<
                'a,
                ::litellm_protocol::vector_stores::VectorStore,
            > {
                $crate::vector_search::current(store)
            }

            fn update_on<'a>(
                &'a self,
                _: &'a ::litellm_ports::provider::DeploymentView<'a>,
                _: &'a ::litellm_ports::provider::ResolvedCredentials,
                store: &'a ::litellm_ports::provider::ProviderResourceRef,
                request: &'a ::litellm_protocol::vector_stores::UpdateRequest,
            ) -> ::litellm_ports::provider::ProviderFuture<
                'a,
                ::litellm_protocol::vector_stores::VectorStore,
            > {
                $crate::vector_search::renamed(store, request)
            }

            fn delete_on<'a>(
                &'a self,
                _: &'a ::litellm_ports::provider::DeploymentView<'a>,
                _: &'a ::litellm_ports::provider::ResolvedCredentials,
                _: &'a ::litellm_ports::provider::ProviderResourceRef,
            ) -> ::litellm_ports::provider::ProviderFuture<
                'a,
                ::litellm_ports::provider::DeleteOutcome,
            > {
                $crate::vector_search::unregistered()
            }

            fn create_file_on<'a>(
                &'a self,
                _: &'a ::litellm_ports::provider::ProviderResourceRef,
                _: ::litellm_ports::provider::Call<
                    'a,
                    ::litellm_protocol::vector_stores::CreateFileRequest,
                >,
            ) -> ::litellm_ports::provider::ProviderFuture<
                'a,
                ::litellm_ports::provider::Created<
                    ::litellm_protocol::vector_stores::VectorStoreFile,
                >,
            > {
                $crate::vector_search::ingest_refused()
            }

            fn get_file_on<'a>(
                &'a self,
                _: &'a ::litellm_ports::provider::DeploymentView<'a>,
                _: &'a ::litellm_ports::provider::ResolvedCredentials,
                _: &'a ::litellm_ports::provider::ProviderResourceRef,
                _: &'a ::litellm_ports::provider::ProviderResourceRef,
            ) -> ::litellm_ports::provider::ProviderFuture<
                'a,
                ::litellm_protocol::vector_stores::VectorStoreFile,
            > {
                $crate::vector_search::ingest_refused()
            }

            fn delete_file_on<'a>(
                &'a self,
                _: &'a ::litellm_ports::provider::DeploymentView<'a>,
                _: &'a ::litellm_ports::provider::ResolvedCredentials,
                _: &'a ::litellm_ports::provider::ProviderResourceRef,
                _: &'a ::litellm_ports::provider::ProviderResourceRef,
            ) -> ::litellm_ports::provider::ProviderFuture<
                'a,
                ::litellm_ports::provider::DeleteOutcome,
            > {
                $crate::vector_search::ingest_refused()
            }

            $($search)*
        }
    };
}
