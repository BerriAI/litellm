//! Azure AI Search as the search-only vector store of `azure_ai` (plan P5 Task 20b, user ruling
//! 2026-12-04 #24). The upstream is a local fake whose answers these tests write (D2
//! vendor-boundary exception): the request shape follows the Python reference
//! `litellm/llms/azure_ai/vector_stores/transformation.py` at `a713ed6bab`, and no reply is
//! claimed to be the vendor's bytes.

use std::sync::Arc;

use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::DeploymentParams;
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_providers_azure_ai::AzureAiAdapter;
use litellm_infra_providers_azure_ai::vector_stores::{
    DEFAULT_VECTOR_FIELD, PARAM_VECTOR_FIELD, SEARCH_API_VERSION,
};
use litellm_infra_providers_core::adapter::CompatDeps;
use litellm_infra_providers_core::vector_search::PARAM_VECTOR_STORE_ID;
use litellm_ports::provider::{
    PARAM_EMBEDDING_MODEL, ProviderResourceRef, ResolvedCredentials, UpstreamError, VectorQuery,
    VectorStoresProvider,
};
use litellm_protocol::vector_stores::SearchRequest;
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::azure_ai::{FixedClock, RealCatalog, loopback};
use super::wire::{SECRET, Target, bearer, call, header};

const INDEX: &str = "docs-index";
const VECTOR: [f32; 2] = [0.25, -0.5];

fn adapter() -> AzureAiAdapter {
    AzureAiAdapter::new(&CompatDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: loopback(),
        quirks: litellm_infra_providers_compat::quirks::builtin_registry(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        estimate_margin_permille: 100,
        ids: Arc::new(litellm_app::UlidGen),
    })
    .unwrap()
}

fn api_key() -> ResolvedCredentials {
    header("api-key", SECRET)
}

fn target(base: &str, pairs: &[(&str, &str)]) -> Target {
    let params = DeploymentParams {
        provider: pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect(),
        ..DeploymentParams::default()
    };
    Target::owned("azure_ai", base, "azure-search", None, params)
}

fn query(body: Value) -> VectorQuery {
    let request: SearchRequest = serde_json::from_value(body).unwrap();
    let text = VectorQuery::text_of(&request).unwrap();
    VectorQuery {
        request,
        text,
        vector: VECTOR.to_vec(),
    }
}

async fn search(
    target: &Target,
    body: Value,
    credentials: &ResolvedCredentials,
) -> Result<Value, UpstreamError> {
    let view = target.view();
    let span = tracing::Span::none();
    let store = ProviderResourceRef::new(INDEX);
    let (page, _) = adapter()
        .search_vector_on(&store, call(query(body), &view, credentials, &span))
        .await?;
    Ok(serde_json::to_value(&page).unwrap())
}

#[tokio::test]
async fn azure_ai_search_posts_the_index_vector_query_with_the_api_key_and_reads_the_hits() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"value": [{
            "id": "doc-1",
            "content": "Azure text",
            "@search.score": 0.91,
            "contentVector": [0.1, 0.2],
            "title": "T",
        }]}),
    ));
    let t = target(&server.base_url(), &[]);
    let page = search(&t, json!({"query": "q", "max_num_results": 4}), &api_key())
        .await
        .unwrap();
    let sent = server.requests();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        (sent[0].method.as_str(), sent[0].path.as_str()),
        ("POST", "/indexes/docs-index/docs/search")
    );
    assert_eq!(
        sent[0].query.as_deref(),
        Some(format!("api-version={SEARCH_API_VERSION}").as_str())
    );
    assert_eq!(sent[0].header("api-key"), Some(SECRET));
    assert_eq!(sent[0].header("authorization"), None);
    assert_eq!(
        sent[0].json(),
        json!({
            "search": "*",
            "vectorQueries": [{
                "vector": [0.25, -0.5],
                "fields": DEFAULT_VECTOR_FIELD,
                "kind": "vector",
                "k": 4,
            }],
            "select": "id,content",
            "top": 4,
        })
    );
    let found = &page["data"][0];
    assert_eq!(
        found["file_id"],
        Value::Null,
        "a document id is not a gateway file"
    );
    assert_eq!(found["filename"], json!("Document doc-1"));
    assert_eq!(found["score"], json!(0.91));
    assert_eq!(
        found["content"],
        json!([{"type": "text", "text": "Azure text"}])
    );
    assert_eq!(
        found["attributes"],
        json!({"title": "T", "document_id": "doc-1"})
    );
    assert_eq!(page["search_query"], json!("q"));
}

#[tokio::test]
async fn azure_ai_search_takes_the_deployment_vector_field_and_the_default_result_count() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &json!({"value": []})));
    let t = target(&server.base_url(), &[(PARAM_VECTOR_FIELD, "embedding")]);
    search(&t, json!({"query": ["two", "words"]}), &api_key())
        .await
        .unwrap();
    let body = server.requests()[0].json();
    assert_eq!(body["vectorQueries"][0]["fields"], json!("embedding"));
    assert_eq!(body["vectorQueries"][0]["k"], json!(10));
    assert_eq!(body["top"], json!(10));
}

#[tokio::test]
async fn azure_ai_search_refuses_unmapped_fields_and_counts_outside_the_cap_before_sending() {
    let server = RecordingServer::start().await.unwrap();
    let t = target(&server.base_url(), &[]);
    for body in [
        json!({"query": "q", "filters": {"key": "a", "type": "eq", "value": 1}}),
        json!({"query": "q", "ranking_options": {"ranker": "auto"}}),
        json!({"query": "q", "rewrite_query": true}),
        json!({"query": "q", "vectorQueries": []}),
        json!({"query": "q", "max_num_results": 51}),
        json!({"query": "q", "max_num_results": 0}),
    ] {
        let error = search(&t, body.clone(), &api_key()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{body}"
        );
    }
    let t = target(&server.base_url(), &[(PARAM_VECTOR_FIELD, "a/b")]);
    let error = search(&t, json!({"query": "q"}), &api_key())
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, false)
    );
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn azure_ai_search_refuses_a_credential_other_than_the_api_key_before_sending() {
    let server = RecordingServer::start().await.unwrap();
    let t = target(&server.base_url(), &[]);
    for credentials in [
        ResolvedCredentials::AzureAd(SecretValue::new("ad-token")),
        bearer(),
        ResolvedCredentials::None,
    ] {
        let error = search(&t, json!({"query": "q"}), &credentials)
            .await
            .unwrap_err();
        assert_eq!((error.class, error.sent), (UpstreamErrorClass::Auth, false));
    }
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn azure_ai_search_answer_that_is_not_json_fails_as_sent() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::bytes("text/plain", b"not json"));
    let t = target(&server.base_url(), &[]);
    let error = search(&t, json!({"query": "q"}), &api_key())
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
}

#[tokio::test]
async fn azure_ai_vector_store_registers_the_named_index_and_refuses_ingest_and_text_search() {
    let server = RecordingServer::start().await.unwrap();
    let a = adapter();
    assert!(a.searches_by_vector());
    let span = tracing::Span::none();
    let credentials = api_key();

    let t = target(
        &server.base_url(),
        &[
            (PARAM_VECTOR_STORE_ID, INDEX),
            (PARAM_EMBEDDING_MODEL, "embed-group"),
        ],
    );
    let view = t.view();
    let created = a
        .create_on(call(
            serde_json::from_value(json!({"name": "docs"})).unwrap(),
            &view,
            &credentials,
            &span,
        ))
        .await
        .unwrap();
    assert_eq!(created.reference.expose(), INDEX);

    let without_model = target(&server.base_url(), &[(PARAM_VECTOR_STORE_ID, INDEX)]);
    let view = without_model.view();
    let error = a
        .create_on(call(
            serde_json::from_value(json!({"name": "docs"})).unwrap(),
            &view,
            &credentials,
            &span,
        ))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, false)
    );

    let view = t.view();
    let error = a
        .create_on(call(
            serde_json::from_value(json!({"name": "docs", "file_ids": ["file-1"]})).unwrap(),
            &view,
            &credentials,
            &span,
        ))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );

    let store = ProviderResourceRef::new(INDEX);
    let error = a
        .create_file_on(
            &store,
            call(
                serde_json::from_value(json!({"file_id": "file-1"})).unwrap(),
                &view,
                &credentials,
                &span,
            ),
        )
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );

    let request: SearchRequest = serde_json::from_value(json!({"query": "q"})).unwrap();
    let error = a
        .search_on(&store, call(request, &view, &credentials, &span))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert!(server.requests().is_empty(), "nothing was sent upstream");
}

#[test]
fn azure_ai_ports_carry_the_vector_store_family() {
    assert!(adapter().ports().families.vector_stores.is_some());
}
