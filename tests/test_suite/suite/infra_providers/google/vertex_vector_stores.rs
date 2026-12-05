//! Vertex AI vector stores (ruling 44): the RAG Engine corpus create, `:retrieveContexts`
//! search and `ragFiles:import` attach of the references
//! `litellm/llms/vertex_ai/vector_stores/rag_api/transformation.py` and
//! `litellm/llms/vertex_ai/rag_engine/ingestion.py`, and the Vertex AI Search (Discovery Engine)
//! `:search` of `litellm/llms/vertex_ai/vector_stores/search_api/transformation.py`. Doc examples
//! (https://cloud.google.com/vertex-ai/generative-ai/docs/rag-engine/rag-api-v1,
//! https://cloud.google.com/generative-ai-app-builder/docs/reference/rest/v1/projects.locations.collections.dataStores.servingConfigs/search),
//! not recorded; served by the parent module's `Upstream`. Live acceptance is debt in
//! `docs/superpowers/live-acceptance-register.md`.

use litellm_infra_providers_google::vertex_vector_stores::{
    DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, chunking, corpus_of, is_plain_id,
    search_api_results, search_url,
};
use litellm_ports::provider::{DeleteOutcome, ProviderResourceRef, VectorStoresProvider};
use litellm_protocol::vector_stores;

use super::*;

const CORPUS: &str = "456";
const BUCKET: &str = "litellm-bucket";
const FILE: &str = "litellm/files/01abc";
const LOCATIONS: &str = "/v1/projects/proj-1/locations/us-central1";

fn rag(base: &str) -> Target {
    Target::vertex(base, GEMINI_MODEL, &[("gcs_bucket", BUCKET)])
}

fn search_api(base: &str, params: &[(&str, &str)]) -> Target {
    let mut all = vec![("vector_store_id", "ds-1")];
    all.extend_from_slice(params);
    Target::vertex(base, "search_api", &all)
}

fn search_request(fields: Value) -> vector_stores::SearchRequest {
    let mut body = json!({"query": "what is the refund policy"});
    for (name, value) in fields.as_object().unwrap() {
        body[name] = value.clone();
    }
    serde_json::from_value(body).unwrap()
}

fn attach(fields: Value) -> vector_stores::CreateFileRequest {
    let mut body = json!({"file_id": FILE});
    for (name, value) in fields.as_object().unwrap() {
        body[name] = value.clone();
    }
    serde_json::from_value(body).unwrap()
}

/// A `:retrieveContexts` answer: one context from a gateway file, one from elsewhere. Doc
/// example.
fn retrieved() -> Value {
    json!({"contexts": {"contexts": [
        {"text": "Refunds within 30 days.", "sourceUri": format!("gs://{BUCKET}/{FILE}"),
         "sourceDisplayName": "policy.pdf", "score": 0.8, "pageSpan": {"firstPage": 1, "lastPage": 2}},
        {"text": "Other.", "sourceUri": "gs://other-bucket/a.pdf"}
    ]}})
}

/// A Discovery Engine `:search` answer with two document hits and one chunk hit. Doc example.
fn searched() -> Value {
    json!({"results": [
        {"id": "doc-1", "document": {"structData": {"lang": "en"}, "derivedStructData": {
            "title": "Policy", "link": "gs://b/policy.pdf",
            "extractive_segments": [{"content": "Seg A"}, {"content": ""}, {"content": "Seg B"}],
            "snippets": [{"snippet": "snip"}]}}},
        {"id": "doc-2", "document": {"derivedStructData": {
            "snippets": [{"htmlSnippet": "<b>x</b>"}, {"snippet": "y"}]}}},
        {"chunk": {"id": "c1",
            "name": "projects/p/locations/global/collections/default_collection/dataStores/ds-1/branches/0/documents/doc-3/chunks/c1",
            "content": "chunk text", "documentMetadata": {"uri": "", "title": "Guide"},
            "relevanceScore": 0.42}}
    ]})
}

#[tokio::test]
async fn a_rag_engine_create_posts_a_corpus_and_keeps_the_corpus_id_of_its_operation() {
    let operation =
        json!({"name": "projects/123/locations/us-central1/ragCorpora/456/operations/789"});
    let upstream = Upstream::start(Reply::json(200, &operation)).await;
    let target = rag(&upstream.base());
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    let request =
        serde_json::from_value(json!({"name": "docs", "metadata": {"team": "a"}})).unwrap();
    let created = VertexAdapter::new(deps())
        .create_on(call(request, &view, &creds, &span))
        .await
        .unwrap();
    assert_eq!(created.reference.expose(), CORPUS);
    assert_eq!(created.view.name.as_deref(), Some("docs"));
    let seen = upstream.only_request();
    assert_eq!(
        (seen.method.as_str(), seen.path.clone()),
        ("POST", format!("{LOCATIONS}/ragCorpora"))
    );
    assert_eq!(seen.headers["authorization"], format!("Bearer {TOKEN}"));
    assert_eq!(
        seen.body,
        json!({"display_name": "docs", "description": "Vector store created via LiteLLM"}),
        "the metadata stays on the gateway row"
    );
}

#[tokio::test]
async fn a_rag_engine_create_that_asks_for_an_ingest_or_answers_no_corpus_fails() {
    let upstream = Upstream::start(Reply::json(
        200,
        &json!({"name": "projects/1/locations/x/ragCorpora/../y"}),
    ))
    .await;
    let target = rag(&upstream.base());
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    let adapter = VertexAdapter::new(deps());
    for fields in [
        json!({"file_ids": ["file-1"]}),
        json!({"chunking_strategy": {"type": "auto"}}),
        json!({"expires_after": {"anchor": "last_active_at", "days": 1}}),
        json!({"labels": {"a": "b"}}),
    ] {
        let request = serde_json::from_value(fields.clone()).unwrap();
        let error = adapter
            .create_on(call(request, &view, &creds, &span))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{fields}"
        );
    }
    assert_eq!(upstream.requests(), 0);
    let request = serde_json::from_value(json!({})).unwrap();
    let error = adapter
        .create_on(call(request, &view, &creds, &span))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
    assert_eq!(
        upstream.only_request().body["display_name"],
        json!("litellm-vector-store")
    );
}

#[tokio::test]
async fn a_rag_engine_search_retrieves_contexts_of_the_corpus_and_names_gateway_files() {
    let upstream = Upstream::start(Reply::json(200, &retrieved())).await;
    let target = rag(&upstream.base());
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    let (response, usage) = VertexAdapter::new(deps())
        .search_on(
            &ProviderResourceRef::new(CORPUS),
            call(
                search_request(json!({"max_num_results": 3})),
                &view,
                &creds,
                &span,
            ),
        )
        .await
        .unwrap();
    let seen = upstream.only_request();
    assert_eq!(seen.path, format!("{LOCATIONS}:retrieveContexts"));
    assert_eq!(
        seen.body,
        json!({
            "vertex_rag_store": {"rag_resources": [
                {"rag_corpus": "projects/proj-1/locations/us-central1/ragCorpora/456"}
            ]},
            "query": {"text": "what is the refund policy", "rag_retrieval_config": {"top_k": 3}}
        })
    );
    assert_eq!(
        serde_json::to_value(&response.data).unwrap(),
        json!([
            {"file_id": FILE, "filename": "policy.pdf", "score": 0.8,
             "attributes": {"sourceUri": format!("gs://{BUCKET}/{FILE}"), "sourceDisplayName": "policy.pdf",
                            "pageSpan": {"firstPage": 1, "lastPage": 2}},
             "content": [{"type": "text", "text": "Refunds within 30 days."}]},
            {"file_id": null, "filename": "Unknown Document",
             "attributes": {"sourceUri": "gs://other-bucket/a.pdf"},
             "content": [{"type": "text", "text": "Other."}]}
        ])
    );
    assert_eq!(
        (usage.requests, usage.usage_source),
        (1, UsageSource::Estimated),
        "the gateway settles the search on its per-query price"
    );
}

#[tokio::test]
async fn a_search_without_a_number_of_results_sends_no_retrieval_config() {
    let upstream = Upstream::start(Reply::json(200, &retrieved())).await;
    let target = rag(&upstream.base());
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    VertexAdapter::new(deps())
        .search_on(
            &ProviderResourceRef::new(CORPUS),
            call(search_request(json!({})), &view, &creds, &span),
        )
        .await
        .unwrap();
    let body = upstream.only_request().body;
    assert_eq!(body["query"], json!({"text": "what is the refund policy"}));
}

#[tokio::test]
async fn a_search_refuses_filters_extra_fields_caps_and_a_foreign_host_before_sending() {
    let upstream = Upstream::start(Reply::json(200, &retrieved())).await;
    let adapter = VertexAdapter::new(deps());
    let creds = bearer();
    let span = tracing::Span::none();
    for target in [rag(&upstream.base()), search_api(&upstream.base(), &[])] {
        let view = target.view();
        for fields in [
            json!({"filters": {"type": "eq", "key": "lang", "value": "en"}}),
            json!({"ranking_options": {"ranker": "auto"}}),
            json!({"rewrite_query": true}),
            json!({"max_num_results": 51}),
            json!({"query": ""}),
            json!({"boostSpec": {}}),
        ] {
            let error = adapter
                .search_on(
                    &ProviderResourceRef::new(CORPUS),
                    call(search_request(fields.clone()), &view, &creds, &span),
                )
                .await
                .unwrap_err();
            assert_eq!(
                (error.class, error.sent),
                (UpstreamErrorClass::BadRequest, false),
                "{fields}"
            );
        }
        let error = adapter
            .search_on(
                &ProviderResourceRef::new("../456"),
                call(search_request(json!({})), &view, &creds, &span),
            )
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, false)
        );
    }
    let foreign = Target::vertex("https://example.com", GEMINI_MODEL, &[]);
    let view = foreign.view();
    let error = adapter
        .search_on(
            &ProviderResourceRef::new(CORPUS),
            call(search_request(json!({})), &view, &creds, &span),
        )
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, false)
    );
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn attaching_a_gateway_file_imports_its_object_from_the_configured_bucket() {
    let operation = json!({"name": "projects/123/locations/us-central1/operations/9"});
    let upstream = Upstream::start(Reply::json(200, &operation)).await;
    let target = rag(&upstream.base());
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    let request = attach(json!({"chunking_strategy": {"type": "static",
        "static": {"max_chunk_size_tokens": 800, "chunk_overlap_tokens": 400}}}));
    let created = VertexAdapter::new(deps())
        .create_file_on(
            &ProviderResourceRef::new(CORPUS),
            call(request, &view, &creds, &span),
        )
        .await
        .unwrap();
    assert_eq!(created.reference.expose(), FILE);
    assert_eq!(created.view.status.as_deref(), Some("in_progress"));
    let seen = upstream.only_request();
    assert_eq!(
        seen.path,
        format!("{LOCATIONS}/ragCorpora/456/ragFiles:import")
    );
    assert_eq!(
        seen.body,
        json!({"import_rag_files_config": {
            "gcs_source": {"uris": [format!("gs://{BUCKET}/{FILE}")]},
            "rag_file_transformation_config": {"rag_file_chunking_config": {
                "fixed_length_chunking": {"chunk_size": 800, "chunk_overlap": 400}}}
        }})
    );
}

#[tokio::test]
async fn an_attach_refuses_a_client_address_attributes_and_unexpressible_chunking_before_sending() {
    let upstream = Upstream::start(Reply::json(200, &json!({"name": "op"}))).await;
    let target = rag(&upstream.base());
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    let adapter = VertexAdapter::new(deps());
    let store = ProviderResourceRef::new(CORPUS);
    for fields in [
        json!({"file_id": "gs://attacker-bucket/secret.pdf"}),
        json!({"file_id": "litellm/batches/x"}),
        json!({"file_id": "litellm/files/../x"}),
        json!({"attributes": {"lang": "en"}}),
        json!({"chunking_strategy": {"type": "auto", "extra": 1}}),
        json!({"chunking_strategy": {"type": "static",
            "static": {"max_chunk_size_tokens": 800, "chunk_overlap_tokens": 401}}}),
        json!({"chunking_strategy": {"type": "static",
            "static": {"max_chunk_size_tokens": 99, "chunk_overlap_tokens": 0}}}),
        json!({"chunking_strategy": {"chunk_size": 1000}}),
        json!({"priority": "high"}),
    ] {
        let error = adapter
            .create_file_on(&store, call(attach(fields.clone()), &view, &creds, &span))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{fields}"
        );
    }
    let unbucketed = Target::vertex(&upstream.base(), GEMINI_MODEL, &[]);
    let view = unbucketed.view();
    let error = adapter
        .create_file_on(&store, call(attach(json!({})), &view, &creds, &span))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, false),
        "the bucket is the deployment's configuration only"
    );
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn an_attached_file_reports_its_rag_file_status_and_deleting_it_deletes_that_rag_file() {
    let files_path = format!("{LOCATIONS}/ragCorpora/456/ragFiles");
    let listing = json!({"ragFiles": [
        {"name": "projects/123/locations/us-central1/ragCorpora/456/ragFiles/111",
         "gcsSource": {"uris": ["gs://litellm-bucket/litellm/files/other"]},
         "fileStatus": {"state": "ACTIVE"}},
        {"name": "projects/123/locations/us-central1/ragCorpora/456/ragFiles/777",
         "gcsSource": {"uris": [format!("gs://{BUCKET}/{FILE}")]},
         "fileStatus": {"state": "ERROR", "errorStatus": "unsupported file type"}}
    ]});
    let routes = vec![
        Route {
            method: "GET",
            path: files_path.clone(),
            query: Some("pageSize=100"),
            reply: Reply::json(200, &listing),
        },
        Route {
            method: "DELETE",
            path: format!("{files_path}/777"),
            query: None,
            reply: Reply::json(200, &json!({"name": "op"})),
        },
    ];
    let upstream = Upstream::routed(routes).await;
    let target = rag(&upstream.base());
    let (view, creds) = (target.view(), bearer());
    let adapter = VertexAdapter::new(deps());
    let (store, file) = (
        ProviderResourceRef::new(CORPUS),
        ProviderResourceRef::new(FILE),
    );
    let got = adapter
        .get_file_on(&view, &creds, &store, &file)
        .await
        .unwrap();
    assert_eq!(got.status.as_deref(), Some("failed"));
    assert_eq!(
        serde_json::to_value(&got).unwrap()["last_error"],
        json!({"code": "server_error", "message": "unsupported file type"})
    );
    assert_eq!(
        adapter
            .delete_file_on(&view, &creds, &store, &file)
            .await
            .unwrap(),
        DeleteOutcome::Deleted
    );
    let missing = ProviderResourceRef::new("litellm/files/gone");
    let error = adapter
        .get_file_on(&view, &creds, &store, &missing)
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.status),
        (UpstreamErrorClass::NotFound, Some(404))
    );
    assert_eq!(
        adapter
            .delete_file_on(&view, &creds, &store, &missing)
            .await
            .unwrap(),
        DeleteOutcome::AlreadyGone
    );
    assert_eq!(
        upstream.requests(),
        5,
        "two lookups, one delete, two lookups"
    );
}

#[tokio::test]
async fn deleting_a_rag_store_forces_the_corpus_delete_and_a_missing_one_is_already_gone() {
    let routes = vec![Route {
        method: "DELETE",
        path: format!("{LOCATIONS}/ragCorpora/{CORPUS}"),
        query: Some("force=true"),
        reply: Reply::json(200, &json!({"name": "op"})),
    }];
    let upstream = Upstream::routed(routes).await;
    let target = rag(&upstream.base());
    let (view, creds) = (target.view(), bearer());
    let adapter = VertexAdapter::new(deps());
    assert_eq!(
        adapter
            .delete_on(&view, &creds, &ProviderResourceRef::new(CORPUS))
            .await
            .unwrap(),
        DeleteOutcome::Deleted
    );
    assert_eq!(
        adapter
            .delete_on(&view, &creds, &ProviderResourceRef::new("999"))
            .await
            .unwrap(),
        DeleteOutcome::AlreadyGone
    );
    let got = adapter
        .get_on(&view, &creds, &ProviderResourceRef::new(CORPUS))
        .await
        .unwrap();
    assert_eq!(got.id, CORPUS);
    assert_eq!(upstream.requests(), 2, "a view is the gateway's own");
}

#[tokio::test]
async fn a_search_api_store_is_registered_and_searched_on_its_data_store() {
    let upstream = Upstream::start(Reply::json(200, &searched())).await;
    let target = search_api(&upstream.base(), &[]);
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    let adapter = VertexAdapter::new(deps());
    let request = serde_json::from_value(json!({"name": "kb"})).unwrap();
    let created = adapter
        .create_on(call(request, &view, &creds, &span))
        .await
        .unwrap();
    assert_eq!(created.reference.expose(), "ds-1");
    assert_eq!(
        upstream.requests(),
        0,
        "a registration writes nothing upstream"
    );
    let (response, _) = adapter
        .search_on(
            &created.reference,
            call(
                search_request(json!({"max_num_results": 3})),
                &view,
                &creds,
                &span,
            ),
        )
        .await
        .unwrap();
    assert_eq!(response.data.len(), 3);
    let seen = upstream.only_request();
    assert_eq!(
        seen.path,
        format!(
            "{LOCATIONS}/collections/default_collection/dataStores/ds-1/servingConfigs/default_config:search"
        )
    );
    assert_eq!(seen.headers["authorization"], format!("Bearer {TOKEN}"));
    assert_eq!(
        seen.body,
        json!({"query": "what is the refund policy", "pageSize": 3})
    );
}

#[tokio::test]
async fn a_search_api_deployment_with_an_engine_searches_through_the_app_of_its_collection() {
    let upstream = Upstream::start(Reply::json(200, &searched())).await;
    let target = search_api(
        &upstream.base(),
        &[
            ("vertex_engine_id", "app-1"),
            ("vertex_collection_id", "coll_2"),
        ],
    );
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    VertexAdapter::new(deps())
        .search_on(
            &ProviderResourceRef::new("ds-1"),
            call(search_request(json!({})), &view, &creds, &span),
        )
        .await
        .unwrap();
    let seen = upstream.only_request();
    assert_eq!(
        seen.path,
        format!(
            "{LOCATIONS}/collections/coll_2/engines/app-1/servingConfigs/default_serving_config:search"
        )
    );
    assert_eq!(seen.body["pageSize"], json!(10));
    let steered = search_api(&upstream.base(), &[("vertex_engine_id", "../x")]);
    let view = steered.view();
    let error = VertexAdapter::new(deps())
        .search_on(
            &ProviderResourceRef::new("ds-1"),
            call(search_request(json!({})), &view, &creds, &span),
        )
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, false)
    );
}

#[test]
fn a_google_endpoint_searches_on_discovery_engine_and_its_multi_region_host() {
    for (location, host) in [
        ("global", "https://discoveryengine.googleapis.com"),
        ("us", "https://us-discoveryengine.googleapis.com"),
        ("eu", "https://eu-discoveryengine.googleapis.com"),
    ] {
        let target = Target::of(row(
            "vertex_ai",
            "https://aiplatform.googleapis.com",
            "search_api",
            &[
                ("project", "proj-1"),
                ("location", location),
                ("vector_store_id", "ds-1"),
            ],
        ));
        let url = search_url(&target.view(), "ds-1").unwrap();
        assert_eq!(
            url.as_str(),
            format!(
                "{host}/v1/projects/proj-1/locations/{location}/collections/default_collection/dataStores/ds-1/servingConfigs/default_config:search"
            )
        );
    }
}

#[test]
fn search_api_results_read_documents_in_the_reference_order_and_chunks_by_relevance() {
    let results = search_api_results(searched().to_string().as_bytes(), 10).unwrap();
    assert_eq!(
        serde_json::to_value(&results).unwrap(),
        json!([
            {"file_id": "gs://b/policy.pdf", "filename": "Policy", "score": 1.0,
             "attributes": {"document_id": "doc-1", "link": "gs://b/policy.pdf", "title": "Policy",
                            "structData": {"lang": "en"}},
             "content": [{"type": "text", "text": "Seg A\n\nSeg B"}]},
            {"file_id": "doc-2", "filename": "Unknown Document", "score": 0.5,
             "attributes": {"document_id": "doc-2"},
             "content": [{"type": "text", "text": "<b>x</b> y"}]},
            {"file_id": "doc-3", "filename": "Guide", "score": 0.42,
             "attributes": {"document_id": "doc-3", "chunk_id": "c1", "title": "Guide"},
             "content": [{"type": "text", "text": "chunk text"}]}
        ])
    );
    assert_eq!(
        search_api_results(searched().to_string().as_bytes(), 2)
            .unwrap()
            .len(),
        2
    );
    assert!(search_api_results(b"not json", 10).is_err());
}

#[tokio::test]
async fn a_search_api_store_takes_no_files_and_deleting_it_only_unregisters() {
    let upstream = Upstream::start(Reply::json(200, &json!({}))).await;
    let target = search_api(&upstream.base(), &[]);
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    let adapter = VertexAdapter::new(deps());
    let store = ProviderResourceRef::new("ds-1");
    let error = adapter
        .create_file_on(&store, call(attach(json!({})), &view, &creds, &span))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    let file = ProviderResourceRef::new(FILE);
    assert!(
        adapter
            .get_file_on(&view, &creds, &store, &file)
            .await
            .is_err()
    );
    assert!(
        adapter
            .delete_file_on(&view, &creds, &store, &file)
            .await
            .is_err()
    );
    assert_eq!(
        adapter.delete_on(&view, &creds, &store).await.unwrap(),
        DeleteOutcome::Deleted
    );
    assert_eq!(upstream.requests(), 0);
}

#[test]
fn corpus_names_ids_and_chunking_follow_their_grammar() {
    let named = |name: &str| corpus_of(json!({"name": name}).to_string().as_bytes());
    assert_eq!(named("projects/p/locations/l/ragCorpora/42").unwrap(), "42");
    assert_eq!(
        named("projects/p/locations/l/ragCorpora/42/operations/7").unwrap(),
        "42"
    );
    for name in [
        "projects/p/locations/l/ragCorpora/",
        "projects/p/locations/l/ragCorpora/a.b",
        "projects/p/locations/l/ragFiles/42",
        "projects/p/locations/l/ragCorpora/42/ragFiles/1",
        "42",
    ] {
        assert!(named(name).is_err(), "{name}");
    }
    assert!(is_plain_id("ds-1_a") && !is_plain_id("..") && !is_plain_id("a/b") && !is_plain_id(""));
    assert!(!is_plain_id(&"a".repeat(129)));
    let defaults = (DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP);
    assert_eq!(chunking(None).unwrap(), defaults);
    assert_eq!(chunking(Some(&json!({"type": "auto"}))).unwrap(), defaults);
    let static_of = |size: u64, overlap: u64| json!({"type": "static", "static": {"max_chunk_size_tokens": size, "chunk_overlap_tokens": overlap}});
    assert_eq!(
        chunking(Some(&static_of(4096, 2048))).unwrap(),
        (4096, 2048)
    );
    assert_eq!(chunking(Some(&static_of(100, 0))).unwrap(), (100, 0));
    for refused in [
        static_of(4097, 0),
        static_of(100, 51),
        json!({"type": "other"}),
        json!("auto"),
    ] {
        assert!(chunking(Some(&refused)).is_err(), "{refused}");
    }
}

#[test]
fn a_search_api_model_declares_no_model_protocol_and_vertex_declares_vector_stores() {
    let target = search_api("http://127.0.0.1:1", &[]);
    let adapter = VertexAdapter::new(deps());
    assert!(
        adapter
            .capabilities(&target.view())
            .native
            .iter()
            .next()
            .is_none()
    );
    assert!(adapter.ports().families.vector_stores.is_some());
}
