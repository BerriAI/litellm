//! Azure AI Search as a search-only vector store of `azure_ai` (plan P5 Task 20b, user ruling
//! 2026-12-04 #24), per the Python reference `litellm/llms/azure_ai/vector_stores/transformation.py`
//! (baseline `a713ed6bab`, read 2026-12-05, not recorded against the vendor).
//!
//! The store is an index that already exists upstream; the deployment names it in
//! `vector_store_id` (`litellm_infra_providers_core::vector_search`). The gateway embeds the query
//! with the deployment's `embedding_model` and the adapter sends `POST
//! {base}/indexes/{index}/docs/search?api-version=2024-07-01` with the reference's body: `search:
//! "*"`, one vector query over the deployment's vector field (`azure_search_vector_field`, the
//! reference's `contentVector` when unset), `select: "id,content"` and `top` = `k` =
//! `max_num_results`. The deployment's base URL is the search endpoint
//! (`https://{service}.search.windows.net`, the reference's `api_base`); the reference's
//! `azure_search_service_name` is not read, since a call only goes to the deployment's own origin.
//!
//! The key travels in `api-key`, the reference's only credential. An Azure AD token is refused
//! before anything is sent: the host identity's token is scoped to Cognitive Services, not to
//! Search. `filters`, `ranking_options`, query rewriting and any other field are refused (the
//! reference sends none of them). A hit's `content` is its text, `@search.score` its score, the
//! other fields (the vector field and `contentVector` excepted) its attributes with `document_id`;
//! the hit carries no `file_id`, since a document id is not a gateway file.

use http::{HeaderMap, HeaderValue};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_infra_providers_core::adapter::CompatDeps;
use litellm_infra_providers_core::search_only_vector_store;
use litellm_infra_providers_core::send::Sender;
use litellm_infra_providers_core::vector_search::{
    checked_vector, exchange, hit, json_post, malformed, max_results, misconfigured, named_param,
    only, page, reference_name, search_usage, vector_required,
};
use litellm_ports::provider::{
    Call, ProviderResourceRef, ResolvedCredentials, UnaryResult, UpstreamError, VectorQuery,
};
use litellm_protocol::vector_stores::{SearchRequest, SearchResponse};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use crate::{AzureAiAdapter, is_api_key, refused};

/// Deployment parameter: the vector field of the index searched.
pub const PARAM_VECTOR_FIELD: &str = "azure_search_vector_field";
/// The reference's vector field when the deployment names none.
pub const DEFAULT_VECTOR_FIELD: &str = "contentVector";
/// The search API version the reference sends.
pub const SEARCH_API_VERSION: &str = "2024-07-01";
const SELECT: &str = "id,content";
const SCORE: &str = "@search.score";
/// Fields of a hit that are neither an attribute nor kept: its id, its text and its score.
const SYSTEM_FIELDS: [&str; 3] = ["id", "content", SCORE];

/// The Azure AI Search sender of the `azure_ai` adapter.
pub struct AzureSearch {
    sender: Sender,
}

impl AzureSearch {
    pub fn new(deps: &CompatDeps) -> AzureSearch {
        AzureSearch {
            sender: Sender::new(
                deps.http.clone(),
                deps.global_policy.clone(),
                std::sync::Arc::clone(&deps.clock),
                Vec::new(),
                no_code,
            ),
        }
    }
}

fn no_code(_: u16, _: &HeaderMap, _: &[u8]) -> Option<String> {
    None
}

/// `{base}/indexes/{index}/docs/search?api-version=2024-07-01`, the index as one path segment.
pub fn search_url(base: &Url, index: &str) -> Result<Url, UpstreamError> {
    let mut url = base.clone();
    url.set_query(None);
    url.set_fragment(None);
    url.path_segments_mut()
        .map_err(|()| misconfigured("azure ai search endpoint"))?
        .pop_if_empty()
        .extend(["indexes", index, "docs", "search"]);
    url.query_pairs_mut()
        .append_pair("api-version", SEARCH_API_VERSION);
    Ok(url)
}

/// The deployment's `api-key` credential on `headers`; any other credential is refused before
/// anything is sent.
fn api_key(
    headers: &mut HeaderMap,
    credentials: &ResolvedCredentials,
) -> Result<(), UpstreamError> {
    let auth = || {
        tracing::error!("azure_ai_search_credential_kind_refused");
        refused(UpstreamErrorClass::Auth)
    };
    let ResolvedCredentials::Header { name, value } = credentials else {
        return Err(auth());
    };
    if !is_api_key(name) {
        return Err(auth());
    }
    let mut value = HeaderValue::from_str(value.expose()).map_err(|_| auth())?;
    value.set_sensitive(true);
    headers.insert(name.clone(), value);
    Ok(())
}

#[derive(Deserialize)]
struct Answer {
    #[serde(default)]
    value: Vec<Map<String, Value>>,
}

/// The id of a hit as text: a string as it is, a number written out.
fn document_id(found: &Map<String, Value>) -> String {
    match found.get("id") {
        Some(Value::String(id)) => id.clone(),
        Some(Value::Number(id)) => id.to_string(),
        _ => String::new(),
    }
}

/// Azure AI Search's answer as a search page.
pub fn answer_of(
    bytes: &[u8],
    query: &str,
    vector_field: &str,
) -> Result<SearchResponse, UpstreamError> {
    let answer: Answer = serde_json::from_slice(bytes).map_err(|_| {
        tracing::warn!(
            provider = crate::PROVIDER_ID,
            "vector_store_answer_unreadable"
        );
        malformed()
    })?;
    let data = answer
        .value
        .into_iter()
        .map(|found| {
            let id = document_id(&found);
            let text = found
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let score = found.get(SCORE).and_then(Value::as_f64).or(Some(0.0));
            let mut attributes: Map<String, Value> = found
                .into_iter()
                .filter(|(key, _)| {
                    !SYSTEM_FIELDS.contains(&key.as_str())
                        && key != DEFAULT_VECTOR_FIELD
                        && key != vector_field
                })
                .collect();
            attributes.insert("document_id".to_owned(), json!(id));
            hit(
                None,
                Some(format!("Document {id}")),
                score,
                [text],
                Some(Value::Object(attributes)),
            )
        })
        .collect();
    Ok(page(query, data))
}

impl AzureAiAdapter {
    async fn search_index(
        &self,
        store: &ProviderResourceRef,
        call: Call<'_, VectorQuery>,
    ) -> Result<(SearchResponse, Usage), UpstreamError> {
        let index = reference_name(store)?;
        let d = call.deployment;
        let request: &SearchRequest = &call.request.request;
        only(request, &[], &[])?;
        let top = max_results(request)?;
        let vector = checked_vector(&call.request.vector)?;
        let field = named_param(d, PARAM_VECTOR_FIELD)?.unwrap_or(DEFAULT_VECTOR_FIELD);
        let mut headers = HeaderMap::new();
        api_key(&mut headers, call.credentials)?;
        let body = json!({
            "search": "*",
            "vectorQueries": [{"vector": vector, "fields": field, "kind": "vector", "k": top}],
            "select": SELECT,
            "top": top,
        });
        let url = search_url(d.base_url, index)?;
        let outgoing = json_post(&url, headers, &body)?;
        let bytes = exchange(&self.search.sender, &call, outgoing).await?;
        Ok((
            answer_of(&bytes, &call.request.text, field)?,
            search_usage(),
        ))
    }
}

search_only_vector_store!(AzureAiAdapter, embeds: true, required: &[], {
    fn searches_by_vector(&self) -> bool {
        true
    }

    fn search_on<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: Call<'a, SearchRequest>,
    ) -> UnaryResult<'a, SearchResponse> {
        vector_required()
    }

    fn search_vector_on<'a>(
        &'a self,
        store: &'a ProviderResourceRef,
        call: Call<'a, VectorQuery>,
    ) -> UnaryResult<'a, SearchResponse> {
        Box::pin(self.search_index(store, call))
    }
});
