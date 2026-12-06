//! RAGFlow datasets as the vector stores of `ragflow` (plan P5 Task 43): dataset management only,
//! joined to the compat `ragflow` adapter. The upstream is a local fake whose answers these tests
//! write (D2 vendor-boundary exception): the request shapes follow the Python reference
//! `litellm/llms/ragflow/vector_stores/transformation.py` and the generic vector store handlers at
//! `a713ed6bab`, and no reply is claimed to be the vendor's bytes.

use std::sync::Arc;

use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_native::ragflow::{PROVIDER_ID, joined};
use litellm_infra_providers_native::rest::RestDeps;
use litellm_ports::provider::{
    DeleteOutcome, ProviderId, ProviderPorts, ProviderRegistry, ProviderResourceRef,
    ResolvedCredentials, UpstreamError, VectorStoresProvider,
};
use litellm_protocol::vector_stores::{SearchRequest, UpdateRequest, VectorStore};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::p5_assembly::{builtin_specs, compat_deps};
use super::wire::{FixedClock, RealCatalog, SECRET, Target, Ulids, call, http, loopback};

const DATASET: &str = "b7f0c1d2e3";

fn ports() -> Vec<ProviderPorts> {
    joined(
        litellm_infra_providers_compat::all(&compat_deps(), &builtin_specs()).unwrap(),
        &RestDeps {
            http: http(),
            global_policy: loopback(),
            prices: Arc::new(RealCatalog),
            clock: Arc::new(FixedClock),
            ids: Arc::new(Ulids),
        },
    )
}

fn ragflow() -> ProviderPorts {
    ports()
        .into_iter()
        .find(|port| port.provider().id().0 == PROVIDER_ID)
        .unwrap()
}

fn stores() -> Arc<dyn VectorStoresProvider> {
    ragflow().families.vector_stores.unwrap()
}

/// The deployment's key as the compat `ragflow` adapter formats it.
fn key() -> ResolvedCredentials {
    ragflow()
        .provider()
        .credentials_for(&SecretValue::new(SECRET))
        .unwrap()
}

fn target(server: &RecordingServer) -> Target {
    Target::new(PROVIDER_ID, &server.base_url(), "datasets")
}

fn created(id: &str) -> Value {
    json!({"code": 0, "data": {"id": id, "name": "kb", "create_time": 1_745_836_841_611_i64}})
}

async fn create(
    target: &Target,
    body: Value,
    credentials: &ResolvedCredentials,
) -> Result<(String, VectorStore), UpstreamError> {
    let view = target.view();
    let span = tracing::Span::none();
    let created = stores()
        .create_on(call(
            serde_json::from_value(body).unwrap(),
            &view,
            credentials,
            &span,
        ))
        .await?;
    Ok((created.reference.expose().to_owned(), created.view))
}

fn unsent(error: &UpstreamError) -> (UpstreamErrorClass, bool) {
    (error.class, error.sent)
}

#[test]
fn ragflow_vector_store_port_joins_the_compat_adapter_in_one_registry_entry() {
    let registry = ProviderRegistry::new(ports()).unwrap();
    let ragflow = registry.get(&ProviderId(PROVIDER_ID.to_owned())).unwrap();
    assert!(ragflow.families.vector_stores.is_some());
    assert!(
        ragflow.chat.is_some(),
        "the compat adapter keeps the chat endpoint"
    );
    assert!(
        !ragflow
            .families
            .vector_stores
            .as_ref()
            .unwrap()
            .searches_by_vector()
    );
}

#[tokio::test]
async fn ragflow_create_posts_the_dataset_name_and_metadata_fields_with_the_default_chunk_method() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &created(DATASET)));
    let t = target(&server);
    let (reference, view) = create(
        &t,
        json!({
            "name": "kb",
            "metadata": {
                "description": "handbook",
                "embedding_model": "BAAI/bge-large-zh-v1.5@BAAI",
                "parser_config": {"chunk_token_num": 512},
                "team": "gateway-only tag",
            },
        }),
        &key(),
    )
    .await
    .unwrap();
    let sent = server.requests();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        (sent[0].method.as_str(), sent[0].path.as_str()),
        ("POST", "/api/v1/datasets")
    );
    assert_eq!(
        sent[0].header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    assert_eq!(
        sent[0].json(),
        json!({
            "name": "kb",
            "description": "handbook",
            "embedding_model": "BAAI/bge-large-zh-v1.5@BAAI",
            "parser_config": {"chunk_token_num": 512},
            "chunk_method": "naive",
        })
    );
    assert_eq!(reference, DATASET);
    assert_eq!(view.id, DATASET);
    assert_eq!(view.name.as_deref(), Some("kb"));
    assert_eq!(
        view.extra.get("created_at"),
        Some(&json!(1_745_836_841_i64))
    );
}

#[tokio::test]
async fn ragflow_create_keeps_a_pipeline_and_refuses_a_pipeline_with_a_chunk_method() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &created(DATASET)));
    let t = target(&server);
    create(
        &t,
        json!({"name": "kb", "metadata": {"pipeline_id": "p-1"}}),
        &key(),
    )
    .await
    .unwrap();
    assert_eq!(
        server.requests()[0].json(),
        json!({"name": "kb", "pipeline_id": "p-1"})
    );
    let error = create(
        &t,
        json!({"name": "kb", "metadata": {"pipeline_id": "p-1", "chunk_method": "book"}}),
        &key(),
    )
    .await
    .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    assert_eq!(server.requests().len(), 1);
}

#[tokio::test]
async fn ragflow_create_refuses_unmapped_fields_and_a_missing_name_before_sending() {
    let server = RecordingServer::start().await.unwrap();
    let t = target(&server);
    for body in [
        json!({}),
        json!({"name": ""}),
        json!({"name": "kb", "file_ids": ["file-1"]}),
        json!({"name": "kb", "chunking_strategy": {"type": "auto"}}),
        json!({"name": "kb", "expires_after": {"anchor": "last_active_at", "days": 1}}),
        json!({"name": "kb", "description": "top-level"}),
        json!({"name": "kb", "dataset_id": "another"}),
        json!({"name": "kb", "metadata": "not an object"}),
    ] {
        let error = create(&t, body.clone(), &key()).await.unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{body}"
        );
    }
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn ragflow_answer_with_a_nonzero_or_missing_code_fails_with_that_provider_code() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"code": 102, "message": "Dataset name already exists"}),
    ));
    server.queue(Reply::json(200, &json!({"data": {"id": DATASET}})));
    let t = target(&server);
    let error = create(&t, json!({"name": "kb"}), &key()).await.unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
    assert_eq!(error.provider_code.as_deref(), Some("102"));
    let error = create(&t, json!({"name": "kb"}), &key()).await.unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
    assert_eq!(error.provider_code, None);
}

#[tokio::test]
async fn ragflow_create_answer_without_a_plain_dataset_id_is_unreadable() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"code": 0, "data": {"name": "kb"}}),
    ));
    server.queue(Reply::json(200, &created("../other")));
    let t = target(&server);
    for _ in 0..2 {
        let error = create(&t, json!({"name": "kb"}), &key()).await.unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
    }
}

#[tokio::test]
async fn ragflow_retrieve_and_delete_use_the_dataset_url_and_a_missing_dataset_is_already_gone() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &created(DATASET)));
    server.queue(Reply::json(200, &json!({"code": 0})));
    server.queue(Reply::json(
        404,
        &json!({"code": 404, "message": "not found"}),
    ));
    server.queue(Reply::json(200, &created("another")));
    let t = target(&server);
    let view = t.view();
    let credentials = key();
    let store = ProviderResourceRef::new(DATASET);
    let stores = stores();
    let read = stores.get_on(&view, &credentials, &store).await.unwrap();
    assert_eq!(read.id, DATASET);
    assert_eq!(
        stores.delete_on(&view, &credentials, &store).await.unwrap(),
        DeleteOutcome::Deleted
    );
    assert_eq!(
        stores.delete_on(&view, &credentials, &store).await.unwrap(),
        DeleteOutcome::AlreadyGone
    );
    let error = stores
        .get_on(&view, &credentials, &store)
        .await
        .unwrap_err();
    assert_eq!(
        unsent(&error),
        (UpstreamErrorClass::Server, true),
        "an answer naming another dataset is refused"
    );
    let sent = server.requests();
    let calls: Vec<(&str, &str)> = sent
        .iter()
        .map(|request| (request.method.as_str(), request.path.as_str()))
        .collect();
    let path = format!("/api/v1/datasets/{DATASET}");
    assert_eq!(
        calls,
        [
            ("GET", path.as_str()),
            ("DELETE", path.as_str()),
            ("DELETE", path.as_str()),
            ("GET", path.as_str()),
        ]
    );
    assert!(sent.iter().all(
        |request| request.header("authorization") == Some(format!("Bearer {SECRET}").as_str())
    ));
}

#[tokio::test]
async fn ragflow_search_update_files_and_a_stored_reference_that_is_not_a_name_are_refused_before_sending()
 {
    let server = RecordingServer::start().await.unwrap();
    let t = target(&server);
    let view = t.view();
    let credentials = key();
    let span = tracing::Span::none();
    let stores = stores();
    let store = ProviderResourceRef::new(DATASET);
    let request: SearchRequest = serde_json::from_value(json!({"query": "q"})).unwrap();
    let error = stores
        .search_on(&store, call(request, &view, &credentials, &span))
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    let update: UpdateRequest = serde_json::from_value(json!({"name": "renamed"})).unwrap();
    let error = stores
        .update_on(&view, &credentials, &store, &update)
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    let error = stores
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
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    let file = ProviderResourceRef::new("file-1");
    let error = stores
        .delete_file_on(&view, &credentials, &store, &file)
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    // [用户裁定 2026-12-06：ruling 91] file update and content are the OpenAI wire's only.
    let attributes = serde_json::from_value(json!({"attributes": {"team": "red"}})).unwrap();
    let error = stores
        .update_file_on(&view, &credentials, &store, &file, &attributes)
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    let error = stores
        .file_content_on(&view, &credentials, &store, &file)
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    let traversal = ProviderResourceRef::new("../admin");
    let error = stores
        .get_on(&view, &credentials, &traversal)
        .await
        .unwrap_err();
    assert!(!error.sent);
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn ragflow_vector_store_calls_use_the_ragflow_credential_only() {
    let server = RecordingServer::start().await.unwrap();
    let t = target(&server);
    let view = t.view();
    let store = ProviderResourceRef::new(DATASET);
    let stores = stores();
    for credentials in [
        ResolvedCredentials::None,
        ResolvedCredentials::AzureAd(SecretValue::new("ad-token")),
        ResolvedCredentials::GcpToken(SecretValue::new("gcp-token")),
    ] {
        let error = create(&t, json!({"name": "kb"}), &credentials)
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false));
        let error = stores
            .get_on(&view, &credentials, &store)
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false));
        let error = stores
            .delete_on(&view, &credentials, &store)
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false));
    }
    assert!(server.requests().is_empty());
    assert!(matches!(
        key(),
        ResolvedCredentials::Header { ref name, ref value }
            if name.as_str() == "authorization" && value.expose() == format!("Bearer {SECRET}")
    ));
}
