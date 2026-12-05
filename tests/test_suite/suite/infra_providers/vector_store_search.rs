//! The search-only vector stores the gateway embeds the query for (user ruling 2026-12-04 #24):
//! MongoDB through its search sidecar, OpenSearch k-NN, Valkey `FT.SEARCH` and Milvus. The
//! upstreams are local fakes whose answers these tests write (D2 vendor-boundary exception): the
//! request shapes follow the Python reference at `a713ed6bab`, and no reply is claimed to be a
//! vendor's bytes.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::SystemTime;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::ids::OrgId;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::DeploymentParams;
use litellm_infra_providers_core::vector_search::{MAX_RESULTS, PARAM_VECTOR_STORE_ID};
use litellm_infra_providers_vector::VectorDeps;
use litellm_infra_providers_vector::milvus::MilvusAdapter;
use litellm_infra_providers_vector::mongodb::MongoDbAdapter;
use litellm_infra_providers_vector::opensearch::{OpenSearchAdapter, aws_target};
use litellm_infra_providers_vector::valkey::ValkeyAdapter;
use litellm_ports::provider::{
    AwsCredentials, AwsSessionKeys, DeleteOutcome, PARAM_EMBEDDING_MODEL, Provider,
    ProviderResourceRef, ResolvedCredentials, SigningError, UpstreamError, VectorQuery,
    VectorStoresProvider,
};
use litellm_protocol::vector_stores::{SearchRequest, SearchResponse};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use ulid::Ulid;

use super::wire::{FixedClock, SECRET, Target, bearer, call, http, loopback};

const STORE: &str = "idx_1";
const VECTOR: [f32; 2] = [0.25, -0.5];
const MONGO: [(&str, &str); 2] = [("mongodb_database", "rag"), ("mongodb_collection", "docs")];
const MILVUS: [(&str, &str); 4] = [
    ("milvus_anns_field", "vec"),
    ("milvus_text_field", "body"),
    ("milvus_db_name", "prod"),
    ("milvus_partition_names", "p1, p2"),
];
const REGION: (&str, &str) = ("region", "us-east-1");

fn deps() -> VectorDeps {
    VectorDeps {
        http: http(),
        global_policy: loopback(),
        clock: Arc::new(FixedClock),
    }
}

fn target(provider: &str, base: &str, pairs: &[(&str, &str)]) -> Target {
    let params = DeploymentParams {
        provider: pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect(),
        ..DeploymentParams::default()
    };
    Target::owned(provider, base, "registered-index", None, params)
}

fn with(
    pairs: &[(&'static str, &'static str)],
    more: &[(&'static str, &'static str)],
) -> Vec<(&'static str, &'static str)> {
    pairs.iter().chain(more).copied().collect()
}

fn unsent(error: &UpstreamError) -> (UpstreamErrorClass, bool) {
    (error.class, error.sent)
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

async fn search<A: VectorStoresProvider>(
    adapter: &A,
    target: &Target,
    store: &str,
    body: Value,
    credentials: &ResolvedCredentials,
) -> Result<Value, UpstreamError> {
    let view = target.view();
    let span = tracing::Span::none();
    let store = ProviderResourceRef::new(store);
    let (page, _) = adapter
        .search_vector_on(&store, call(query(body), &view, credentials, &span))
        .await?;
    Ok(serde_json::to_value(&page).unwrap())
}

async fn text_search<A: VectorStoresProvider>(
    adapter: &A,
    target: &Target,
) -> Result<SearchResponse, UpstreamError> {
    let view = target.view();
    let span = tracing::Span::none();
    let store = ProviderResourceRef::new(STORE);
    let request: SearchRequest = serde_json::from_value(json!({"query": "q"})).unwrap();
    adapter
        .search_on(&store, call(request, &view, &bearer(), &span))
        .await
        .map(|(page, _)| page)
}

async fn register<A: VectorStoresProvider>(
    adapter: &A,
    target: &Target,
    body: Value,
) -> Result<(String, Value), UpstreamError> {
    let view = target.view();
    let span = tracing::Span::none();
    let credentials = bearer();
    let created = adapter
        .create_on(call(
            serde_json::from_value(body).unwrap(),
            &view,
            &credentials,
            &span,
        ))
        .await?;
    Ok((
        created.reference.expose().to_owned(),
        serde_json::to_value(&created.view).unwrap(),
    ))
}

// ---- Registration and the refused writes, shared by every adapter of the crate ----

#[tokio::test]
async fn registering_a_search_only_store_names_the_deployment_index_and_sends_nothing() {
    let server = RecordingServer::start().await.unwrap();
    let adapter = MongoDbAdapter::new(&deps());
    let full = with(
        &MONGO,
        &[
            (PARAM_VECTOR_STORE_ID, STORE),
            (PARAM_EMBEDDING_MODEL, "query-embedder"),
        ],
    );
    let t = target("mongodb", &server.base_url(), &full);
    let (reference, view) = register(
        &adapter,
        &t,
        json!({"name": "Docs", "description": "the docs", "metadata": {"team": "a"}}),
    )
    .await
    .unwrap();
    assert_eq!(reference, STORE);
    assert_eq!(
        (view["id"].clone(), view["name"].clone()),
        (json!(STORE), json!("Docs"))
    );
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn registering_with_files_chunking_expiry_or_an_unknown_field_is_refused() {
    let adapter = MongoDbAdapter::new(&deps());
    let full = with(
        &MONGO,
        &[
            (PARAM_VECTOR_STORE_ID, STORE),
            (PARAM_EMBEDDING_MODEL, "query-embedder"),
        ],
    );
    let t = target("mongodb", "https://sidecar.example.com", &full);
    for body in [
        json!({"file_ids": ["file-1"]}),
        json!({"chunking_strategy": {"type": "auto"}}),
        json!({"expires_after": {"anchor": "last_active_at", "days": 1}}),
        json!({"vector_store_id": "other_index"}),
    ] {
        let error = register(&adapter, &t, body.clone()).await.unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{body}"
        );
    }
}

#[tokio::test]
async fn registering_without_the_index_the_embedding_model_or_a_required_parameter_is_misconfigured()
 {
    let adapter = MongoDbAdapter::new(&deps());
    let cases: [Vec<(&str, &str)>; 5] = [
        with(&MONGO, &[(PARAM_EMBEDDING_MODEL, "query-embedder")]),
        with(&MONGO, &[(PARAM_VECTOR_STORE_ID, STORE)]),
        with(
            &MONGO,
            &[
                (PARAM_VECTOR_STORE_ID, STORE),
                (PARAM_EMBEDDING_MODEL, "  "),
            ],
        ),
        with(
            &MONGO[..1],
            &[(PARAM_VECTOR_STORE_ID, STORE), (PARAM_EMBEDDING_MODEL, "e")],
        ),
        with(
            &MONGO,
            &[
                (PARAM_VECTOR_STORE_ID, "../admin"),
                (PARAM_EMBEDDING_MODEL, "e"),
            ],
        ),
    ];
    for pairs in cases {
        let t = target("mongodb", "https://sidecar.example.com", &pairs);
        let error = register(&adapter, &t, json!({"name": "Docs"}))
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{pairs:?}"
        );
    }
}

#[tokio::test]
async fn a_registered_store_is_read_renamed_and_unregistered_without_an_upstream_call_and_ingest_is_refused()
 {
    let server = RecordingServer::start().await.unwrap();
    let adapter = MongoDbAdapter::new(&deps());
    let t = target("mongodb", &server.base_url(), &MONGO);
    let view = t.view();
    let credentials = bearer();
    let store = ProviderResourceRef::new(STORE);
    let current = adapter.get_on(&view, &credentials, &store).await.unwrap();
    assert_eq!(current.id, STORE);
    let rename = serde_json::from_value(json!({"name": "Renamed"})).unwrap();
    let renamed = adapter
        .update_on(&view, &credentials, &store, &rename)
        .await
        .unwrap();
    assert_eq!(renamed.name.as_deref(), Some("Renamed"));
    let expiry =
        serde_json::from_value(json!({"expires_after": {"anchor": "last_active_at", "days": 1}}))
            .unwrap();
    let error = adapter
        .update_on(&view, &credentials, &store, &expiry)
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    let deleted = adapter
        .delete_on(&view, &credentials, &store)
        .await
        .unwrap();
    assert!(matches!(deleted, DeleteOutcome::Deleted));
    let span = tracing::Span::none();
    let file = serde_json::from_value(json!({"file_id": "file-1"})).unwrap();
    let error = adapter
        .create_file_on(&store, call(file, &view, &credentials, &span))
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn every_adapter_here_searches_by_the_gateway_vector_and_refuses_a_text_search() {
    let t = target("any", "https://store.example.com", &[]);
    let mongodb = MongoDbAdapter::new(&deps());
    let opensearch = OpenSearchAdapter::new(&deps());
    let valkey = ValkeyAdapter::new(&deps());
    let milvus = MilvusAdapter::new(&deps());
    assert!(mongodb.searches_by_vector());
    assert!(opensearch.searches_by_vector());
    assert!(valkey.searches_by_vector());
    assert!(milvus.searches_by_vector());
    for error in [
        text_search(&mongodb, &t).await.unwrap_err(),
        text_search(&opensearch, &t).await.unwrap_err(),
        text_search(&valkey, &t).await.unwrap_err(),
        text_search(&milvus, &t).await.unwrap_err(),
    ] {
        assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    }
}

// ---- MongoDB ----

fn sidecar_page(data: Value) -> Reply {
    Reply::json(
        200,
        &json!({"object": "vector_store.search_results.page", "search_query": "what is rust", "data": data}),
    )
}

#[tokio::test]
async fn mongodb_search_posts_the_query_vector_to_the_sidecar_with_the_bearer_key_and_reads_its_page()
 {
    let server = RecordingServer::start().await.unwrap();
    server.queue(sidecar_page(json!([{
        "score": 0.9,
        "content": [{"type": "text", "text": "Rust is a language"}],
        "file_id": "file-1",
        "filename": "rust.md",
    }])));
    let t = target("mongodb", &server.base_url(), &MONGO);
    let body = json!({"query": "what is rust", "max_num_results": 3});
    let page = search(&MongoDbAdapter::new(&deps()), &t, STORE, body, &bearer())
        .await
        .unwrap();
    let sent = server.requests();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        (sent[0].method.as_str(), sent[0].path.as_str()),
        ("POST", "/v1/vector_stores/idx_1/search")
    );
    assert_eq!(
        sent[0].header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    assert_eq!(
        sent[0].json(),
        json!({
            "query": "what is rust",
            "query_vector": [0.25, -0.5],
            "mongodb_database": "rag",
            "mongodb_collection": "docs",
            "mongodb_embedding_field": "embedding",
            "mongodb_text_field": "text",
            "mongodb_num_candidates": 100,
            "max_num_results": 3,
            "timeout_ms": 5000,
        })
    );
    assert_eq!(page["search_query"], "what is rust");
    assert_eq!(page["data"].as_array().map(Vec::len), Some(1));
    let found = &page["data"][0];
    assert_eq!(
        (
            found["file_id"].clone(),
            found["filename"].clone(),
            found["score"].clone()
        ),
        (json!("file-1"), json!("rust.md"), json!(0.9))
    );
    assert_eq!(
        found["content"],
        json!([{"type": "text", "text": "Rust is a language"}])
    );
}

#[tokio::test]
async fn mongodb_answer_outside_the_page_shape_fails_closed_after_sending() {
    let hit = json!({"score": 0.9, "content": [{"type": "text", "text": "x"}], "file_id": null, "filename": null});
    for reply in [
        sidecar_page(
            json!([{"score": 0.9, "content": [{"type": "image", "text": "x"}], "file_id": null, "filename": null}]),
        ),
        Reply::json(200, &json!({"search_query": "q", "data": [hit.clone()]})),
        Reply::json(
            200,
            &json!({"object": "list", "search_query": "q", "data": [hit]}),
        ),
        Reply::json(
            200,
            &json!({"object": "vector_store.search_results.page", "search_query": "q"}),
        ),
    ] {
        let server = RecordingServer::start().await.unwrap();
        server.queue(reply);
        let t = target("mongodb", &server.base_url(), &MONGO);
        let error = search(
            &MongoDbAdapter::new(&deps()),
            &t,
            STORE,
            json!({"query": "q"}),
            &bearer(),
        )
        .await
        .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
        assert_eq!(server.requests().len(), 1);
    }
}

#[tokio::test]
async fn mongodb_sidecar_over_plain_http_off_loopback_or_with_userinfo_query_or_fragment_is_refused()
 {
    for base in [
        "http://sidecar.example.com",
        "http://10.0.0.5:8080",
        "https://user:pw@sidecar.example.com",
        "https://sidecar.example.com/?tenant=x",
        "https://sidecar.example.com/#frag",
    ] {
        let t = target("mongodb", base, &MONGO);
        let error = search(
            &MongoDbAdapter::new(&deps()),
            &t,
            STORE,
            json!({"query": "q"}),
            &bearer(),
        )
        .await
        .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{base}"
        );
    }
}

#[tokio::test]
async fn mongodb_num_candidates_below_the_result_count_or_over_ten_thousand_is_refused() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(sidecar_page(json!([])));
    let adapter = MongoDbAdapter::new(&deps());
    for configured in ["2", "10001", "many"] {
        let pairs = with(&MONGO, &[("mongodb_num_candidates", configured)]);
        let t = target("mongodb", &server.base_url(), &pairs);
        let body = json!({"query": "q", "max_num_results": 3});
        let error = search(&adapter, &t, STORE, body, &bearer())
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{configured}"
        );
    }
    assert!(server.requests().is_empty());
    let pairs = with(&MONGO, &[("mongodb_num_candidates", "3")]);
    let t = target("mongodb", &server.base_url(), &pairs);
    let body = json!({"query": "q", "max_num_results": 3});
    search(&adapter, &t, STORE, body, &bearer()).await.unwrap();
    assert_eq!(server.requests()[0].json()["mongodb_num_candidates"], 3);
}

#[tokio::test]
async fn a_search_carrying_filters_ranking_rewrite_or_an_extra_field_is_refused_before_sending() {
    let server = RecordingServer::start().await.unwrap();
    let t = target("mongodb", &server.base_url(), &MONGO);
    for body in [
        json!({"query": "q", "filters": {"key": "a", "type": "eq", "value": 1}}),
        json!({"query": "q", "ranking_options": {"ranker": "auto"}}),
        json!({"query": "q", "rewrite_query": true}),
        json!({"query": "q", "mongodb_collection": "other"}),
    ] {
        let error = search(
            &MongoDbAdapter::new(&deps()),
            &t,
            STORE,
            body.clone(),
            &bearer(),
        )
        .await
        .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{body}"
        );
    }
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn a_result_count_outside_one_to_fifty_is_refused_not_clamped() {
    let server = RecordingServer::start().await.unwrap();
    let t = target("mongodb", &server.base_url(), &MONGO);
    for count in [0, MAX_RESULTS + 1] {
        let body = json!({"query": "q", "max_num_results": count});
        let error = search(&MongoDbAdapter::new(&deps()), &t, STORE, body, &bearer())
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{count}"
        );
    }
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn a_stored_reference_that_is_not_a_plain_name_is_refused_before_sending() {
    let server = RecordingServer::start().await.unwrap();
    let t = target("mongodb", &server.base_url(), &MONGO);
    for store in ["../admin", "a/b", "", "-x", "a b", "."] {
        let error = search(
            &MongoDbAdapter::new(&deps()),
            &t,
            store,
            json!({"query": "q"}),
            &bearer(),
        )
        .await
        .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{store:?}"
        );
    }
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn a_bearer_store_called_without_a_header_credential_is_refused_before_sending() {
    let server = RecordingServer::start().await.unwrap();
    let t = target("mongodb", &server.base_url(), &MONGO);
    let password = ResolvedCredentials::Query {
        name: "password".to_owned(),
        value: SecretValue::new("pw"),
    };
    for credentials in [ResolvedCredentials::None, password] {
        let error = search(
            &MongoDbAdapter::new(&deps()),
            &t,
            STORE,
            json!({"query": "q"}),
            &credentials,
        )
        .await
        .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false));
    }
    assert!(server.requests().is_empty());
}

// ---- OpenSearch ----

#[derive(Default)]
struct Signer(Mutex<Vec<(String, String, Option<String>)>>);

impl Signer {
    fn new() -> (Arc<Signer>, ResolvedCredentials) {
        let signer = Arc::new(Signer::default());
        let credentials = ResolvedCredentials::AwsSigV4(signer.clone());
        (signer, credentials)
    }

    fn seen(&self) -> Vec<(String, String, Option<String>)> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl AwsCredentials for Signer {
    fn sign<'a>(
        &'a self,
        req: &'a mut http::Request<Bytes>,
        service: &'a str,
        region: &'a str,
        _: SystemTime,
    ) -> BoxFuture<'a, Result<(), SigningError>> {
        Box::pin(async move {
            let digest = req
                .headers()
                .get("x-amz-content-sha256")
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned);
            self.0.lock().unwrap_or_else(PoisonError::into_inner).push((
                service.to_owned(),
                region.to_owned(),
                digest,
            ));
            req.headers_mut().insert(
                "authorization",
                http::HeaderValue::from_static("AWS4-HMAC-SHA256 test-signature"),
            );
            Ok(())
        })
    }

    fn session_keys(&self) -> BoxFuture<'_, Result<AwsSessionKeys, SigningError>> {
        Box::pin(std::future::ready(Err(SigningError(
            "the test signer only signs".to_owned(),
        ))))
    }
}

#[test]
fn opensearch_aws_hosts_name_their_signing_service_and_region() {
    for (host, expected) in [
        (
            "search-docs-abc.us-east-1.es.amazonaws.com",
            Some(("es", "us-east-1")),
        ),
        (
            "abc123.us-west-2.aoss.amazonaws.com",
            Some(("aoss", "us-west-2")),
        ),
        (
            "abc123.us-gov-west-1.aoss-fips.amazonaws.com",
            Some(("aoss", "us-gov-west-1")),
        ),
        (
            "search-docs.cn-north-1.es.amazonaws.com.cn",
            Some(("es", "cn-north-1")),
        ),
        ("abc123.aoss.eu-west-1.on.aws", Some(("aoss", "eu-west-1"))),
        ("docs.aos.ap-south-1.on.aws", Some(("es", "ap-south-1"))),
        (
            "search-docs-abc.us-east-1.es.amazonaws.com.",
            Some(("es", "us-east-1")),
        ),
        ("us-east-1.es.amazonaws.com", None),
        ("docs.US-EAST-1.es.amazonaws.com", None),
        ("docs.us-east-1.s3.amazonaws.com", None),
        ("docs.us-east-1.es.amazonaws.com.evil.example", None),
        ("aoss.eu-west-1.on.aws", None),
        ("search.example.com", None),
    ] {
        assert_eq!(aws_target(host), expected, "{host}");
    }
}

#[tokio::test]
async fn opensearch_search_signs_the_knn_body_with_its_payload_digest_and_maps_scalar_attributes() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"hits": {"hits": [{
            "_id": "doc-1",
            "_score": 0.82,
            "_source": {
                "text": "OpenSearch k-NN",
                "filename": "knn.md",
                "year": 2024,
                "tags": ["a"],
                "meta": {"x": 1},
                "embedding": [0.1, 0.2],
            },
        }]}}),
    ));
    let t = target("opensearch", &server.base_url(), &[REGION]);
    let (signer, credentials) = Signer::new();
    let body = json!({"query": "knn", "max_num_results": 4});
    let page = search(
        &OpenSearchAdapter::new(&deps()),
        &t,
        STORE,
        body,
        &credentials,
    )
    .await
    .unwrap();
    let sent = server.requests();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        (sent[0].method.as_str(), sent[0].path.as_str()),
        ("POST", "/idx_1/_search")
    );
    assert_eq!(
        sent[0].json(),
        json!({
            "size": 4,
            "query": {"knn": {"embedding": {"vector": [0.25, -0.5], "k": 4}}},
            "_source": {"excludes": ["embedding"]},
        })
    );
    let digest = hex::encode(Sha256::digest(&sent[0].body));
    assert_eq!(
        sent[0].header("x-amz-content-sha256"),
        Some(digest.as_str())
    );
    assert_eq!(
        sent[0].header("authorization"),
        Some("AWS4-HMAC-SHA256 test-signature")
    );
    assert_eq!(
        signer.seen(),
        [("es".to_owned(), "us-east-1".to_owned(), Some(digest))]
    );
    let found = &page["data"][0];
    assert_eq!(
        (
            found["file_id"].clone(),
            found["filename"].clone(),
            found["score"].clone()
        ),
        (json!("doc-1"), json!("knn.md"), json!(0.82))
    );
    assert_eq!(
        found["content"],
        json!([{"type": "text", "text": "OpenSearch k-NN"}])
    );
    assert_eq!(
        found["attributes"],
        json!({"filename": "knn.md", "year": 2024})
    );
}

#[tokio::test]
async fn opensearch_without_a_region_or_on_a_serverless_per_account_endpoint_is_refused_before_signing()
 {
    for (base, pairs) in [
        ("https://search.example.com", vec![]),
        ("https://search.example.com", vec![("region", "US-EAST-1")]),
        (
            "https://123456789012.us-east-1.aoss.amazonaws.com",
            vec![REGION],
        ),
    ] {
        let t = target("opensearch", base, &pairs);
        let (signer, credentials) = Signer::new();
        let error = search(
            &OpenSearchAdapter::new(&deps()),
            &t,
            STORE,
            json!({"query": "q"}),
            &credentials,
        )
        .await
        .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{base}"
        );
        assert!(signer.seen().is_empty(), "{base}");
    }
}

#[tokio::test]
async fn opensearch_takes_no_api_key_and_refuses_a_header_credential_before_sending() {
    let server = RecordingServer::start().await.unwrap();
    let adapter = OpenSearchAdapter::new(&deps());
    assert!(!adapter.takes_stored_api_key());
    let t = target("opensearch", &server.base_url(), &[REGION]);
    let error = search(&adapter, &t, STORE, json!({"query": "q"}), &bearer())
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false));
    assert!(server.requests().is_empty());
}

// ---- Valkey ----

/// The `FT.SEARCH` reply of two documents, the nearer one second.
const SEARCH_REPLY: &[u8] = b"*5\r\n:2\r\n\
$5\r\ndoc:1\r\n*4\r\n$4\r\ntext\r\n$5\r\nfirst\r\n$15\r\nvector_distance\r\n$3\r\n0.5\r\n\
$5\r\ndoc:2\r\n*4\r\n$4\r\ntext\r\n$6\r\nsecond\r\n$15\r\nvector_distance\r\n$4\r\n0.25\r\n";

type Commands = Arc<Mutex<Vec<Vec<Vec<u8>>>>>;

/// A local Redis-protocol server: it records every command, answers `FT.SEARCH` with the
/// scripted reply and anything else (the connection's `AUTH`) with `+OK`.
struct Resp {
    port: u16,
    commands: Commands,
    connections: Arc<AtomicUsize>,
    task: tokio::task::JoinHandle<()>,
}

impl Resp {
    async fn start(search_reply: &[u8]) -> Resp {
        let search_reply: Arc<[u8]> = Arc::from(search_reply);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let commands = Commands::default();
        let connections = Arc::new(AtomicUsize::new(0));
        let (seen, accepted) = (Arc::clone(&commands), Arc::clone(&connections));
        let task = tokio::spawn(async move {
            while let Ok((socket, _)) = listener.accept().await {
                accepted.fetch_add(1, Ordering::SeqCst);
                tokio::spawn(serve(socket, Arc::clone(&seen), Arc::clone(&search_reply)));
            }
        });
        Resp {
            port,
            commands,
            connections,
            task,
        }
    }

    fn base(&self) -> String {
        format!("redis://127.0.0.1:{}", self.port)
    }

    fn commands(&self) -> Vec<Vec<Vec<u8>>> {
        self.commands
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Drop for Resp {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn serve(socket: TcpStream, seen: Commands, search_reply: Arc<[u8]>) {
    let (read, mut write) = socket.into_split();
    let mut reader = BufReader::new(read);
    while let Some(command) = read_command(&mut reader).await {
        let is_search = command
            .first()
            .is_some_and(|name| name.eq_ignore_ascii_case(b"FT.SEARCH"));
        seen.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(command);
        let reply: &[u8] = if is_search { &search_reply } else { b"+OK\r\n" };
        if write.write_all(reply).await.is_err() {
            return;
        }
    }
}

/// One command: a RESP array of bulk strings.
async fn read_command<R: tokio::io::AsyncBufRead + Unpin>(reader: &mut R) -> Option<Vec<Vec<u8>>> {
    let mut line = String::new();
    if reader.read_line(&mut line).await.ok()? == 0 {
        return None;
    }
    let count: usize = line.trim_end().strip_prefix('*')?.parse().ok()?;
    let mut args = Vec::with_capacity(count);
    for _ in 0..count {
        line.clear();
        reader.read_line(&mut line).await.ok()?;
        let len: usize = line.trim_end().strip_prefix('$')?.parse().ok()?;
        let mut arg = vec![0; len + 2];
        reader.read_exact(&mut arg).await.ok()?;
        arg.truncate(len);
        args.push(arg);
    }
    Some(args)
}

fn password(value: &str) -> ResolvedCredentials {
    ResolvedCredentials::Query {
        name: "password".to_owned(),
        value: SecretValue::new(value),
    }
}

#[tokio::test]
async fn valkey_search_issues_one_ft_search_with_the_packed_vector_and_orders_hits_by_score() {
    let resp = Resp::start(SEARCH_REPLY).await;
    let t = target("valkey", &resp.base(), &[]);
    let body = json!({"query": "nearest", "max_num_results": 2});
    let page = search(
        &ValkeyAdapter::new(&deps()),
        &t,
        STORE,
        body,
        &password("valkey-pw"),
    )
    .await
    .unwrap();
    let commands = resp.commands();
    let auth: Vec<&Vec<Vec<u8>>> = commands
        .iter()
        .filter(|command| command[0].eq_ignore_ascii_case(b"AUTH"))
        .collect();
    assert_eq!(auth.len(), 1);
    assert_eq!(
        auth[0].last().map(Vec::as_slice),
        Some(b"valkey-pw".as_slice())
    );
    let packed: Vec<u8> = VECTOR
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let args: [&[u8]; 16] = [
        b"FT.SEARCH",
        b"idx_1",
        b"*=>[KNN 2 @embedding $vec AS vector_distance]",
        b"PARAMS",
        b"2",
        b"vec",
        &packed,
        b"RETURN",
        b"2",
        b"text",
        b"vector_distance",
        b"LIMIT",
        b"0",
        b"2",
        b"DIALECT",
        b"2",
    ];
    let expected: Vec<Vec<u8>> = args.iter().map(|arg| arg.to_vec()).collect();
    let others: Vec<&Vec<Vec<u8>>> = commands
        .iter()
        .filter(|command| !command[0].eq_ignore_ascii_case(b"AUTH"))
        .collect();
    assert_eq!(others, [&expected]);
    let data = page["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    assert_eq!(
        (
            data[0]["file_id"].clone(),
            data[0]["filename"].clone(),
            data[0]["score"].clone()
        ),
        (json!("doc:2"), json!("doc:2"), json!(0.75))
    );
    assert_eq!(
        data[0]["content"],
        json!([{"type": "text", "text": "second"}])
    );
    assert_eq!(
        (data[1]["file_id"].clone(), data[1]["score"].clone()),
        (json!("doc:1"), json!(0.5))
    );
}

#[tokio::test]
async fn valkey_reply_that_is_not_a_search_result_fails_closed_after_sending() {
    let resp = Resp::start(b"*2\r\n$5\r\ndoc:1\r\n$1\r\nx\r\n").await;
    let t = target("valkey", &resp.base(), &[]);
    let error = search(
        &ValkeyAdapter::new(&deps()),
        &t,
        STORE,
        json!({"query": "q"}),
        &ResolvedCredentials::None,
    )
    .await
    .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
}

#[tokio::test]
async fn valkey_address_outside_the_deployment_policy_is_refused_before_connecting() {
    let resp = Resp::start(SEARCH_REPLY).await;
    let mut organization = target("valkey", &resp.base(), &[]);
    organization.row.owner_org = Some(OrgId::new(Ulid::new()));
    let spelled = format!("redis://0x7f.0.0.1:{}", resp.port);
    let mut spelled_org = target("valkey", &spelled, &[]);
    spelled_org.row.owner_org = Some(OrgId::new(Ulid::new()));
    let private = target("valkey", "redis://10.0.0.5:6379", &[]);
    for t in [organization, spelled_org, private] {
        let error = search(
            &ValkeyAdapter::new(&deps()),
            &t,
            STORE,
            json!({"query": "q"}),
            &password("pw"),
        )
        .await
        .unwrap_err();
        assert!(!error.sent);
    }
    assert_eq!(resp.connections.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn valkey_userinfo_database_path_query_or_other_scheme_endpoints_are_misconfigured() {
    for base in [
        "rediss://user:pw@127.0.0.1:6380",
        "redis://user:pw@127.0.0.1:6379",
        "redis://127.0.0.1:6379/2",
        "redis://127.0.0.1:6379?db=1",
        "http://127.0.0.1:6379",
    ] {
        let t = target("valkey", base, &[]);
        let error = search(
            &ValkeyAdapter::new(&deps()),
            &t,
            STORE,
            json!({"query": "q"}),
            &password("pw"),
        )
        .await
        .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{base}"
        );
    }
}

#[tokio::test]
async fn valkey_field_names_outside_letters_digits_and_underscore_are_refused() {
    let resp = Resp::start(SEARCH_REPLY).await;
    for pairs in [
        [("valkey_text_field", "a:b")],
        [("valkey_embedding_field", "x.y")],
        [("valkey_embedding_field", "x-y")],
    ] {
        let t = target("valkey", &resp.base(), &pairs);
        let error = search(
            &ValkeyAdapter::new(&deps()),
            &t,
            STORE,
            json!({"query": "q"}),
            &password("pw"),
        )
        .await
        .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{pairs:?}"
        );
    }
    assert_eq!(resp.connections.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn valkey_key_is_the_server_password_and_a_header_credential_is_refused() {
    let adapter = ValkeyAdapter::new(&deps());
    assert!(matches!(
        adapter.credentials_for(&SecretValue::new("pw")),
        Some(ResolvedCredentials::Query { name, value }) if name == "password" && value.expose() == "pw"
    ));
    assert!(adapter.credentials_for(&SecretValue::new("")).is_none());
    let resp = Resp::start(SEARCH_REPLY).await;
    let t = target("valkey", &resp.base(), &[]);
    let error = search(&adapter, &t, STORE, json!({"query": "q"}), &bearer())
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false));
    assert_eq!(resp.connections.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn valkey_plain_tcp_is_refused_for_a_public_address_and_for_every_organization_deployment() {
    let resp = Resp::start(SEARCH_REPLY).await;
    let platform_public = target("valkey", "redis://8.8.8.8:6379", &[]);
    let mut organization_public = target("valkey", "redis://8.8.8.8:6379", &[]);
    organization_public.row.owner_org = Some(OrgId::new(Ulid::new()));
    for t in [platform_public, organization_public] {
        let error = search(
            &ValkeyAdapter::new(&deps()),
            &t,
            STORE,
            json!({"query": "q"}),
            &password("pw"),
        )
        .await
        .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::Server, false));
    }
    assert_eq!(resp.connections.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn valkey_rediss_dials_tls_to_the_checked_address_and_fails_closed_without_a_valid_certificate()
 {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let first = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut byte = [0_u8; 1];
        socket.read_exact(&mut byte).await.unwrap();
        byte[0]
    });
    let t = target("valkey", &format!("rediss://127.0.0.1:{port}"), &[]);
    let error = search(
        &ValkeyAdapter::new(&deps()),
        &t,
        STORE,
        json!({"query": "q"}),
        &password("pw"),
    )
    .await
    .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Connection, false));
    // 0x16 opens a TLS handshake record: the password never went out in the clear.
    assert_eq!(first.await.unwrap(), 0x16);
}

#[tokio::test]
async fn valkey_reply_over_the_size_cap_fails_closed_while_it_is_read() {
    let mut huge = b"*3\r\n:1\r\n$100000000\r\n".to_vec();
    huge.resize(huge.len() + 20 * 1024 * 1024, b'x');
    let resp = Resp::start(&huge).await;
    let t = target("valkey", &resp.base(), &[]);
    let error = search(
        &ValkeyAdapter::new(&deps()),
        &t,
        STORE,
        json!({"query": "q"}),
        &ResolvedCredentials::None,
    )
    .await
    .unwrap_err();
    // Buffering the declared 100 MB would outlast the attempt and end as a timeout instead.
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
}

#[tokio::test]
async fn valkey_reply_with_more_documents_than_asked_for_is_refused() {
    let resp = Resp::start(SEARCH_REPLY).await;
    let t = target("valkey", &resp.base(), &[]);
    let body = json!({"query": "q", "max_num_results": 1});
    let error = search(
        &ValkeyAdapter::new(&deps()),
        &t,
        STORE,
        body,
        &ResolvedCredentials::None,
    )
    .await
    .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
}

#[tokio::test]
async fn valkey_document_with_more_fields_than_returned_is_refused() {
    let resp = Resp::start(
        b"*3\r\n:1\r\n$5\r\ndoc:1\r\n*6\r\n$4\r\ntext\r\n$1\r\na\r\n\
$15\r\nvector_distance\r\n$3\r\n0.5\r\n$5\r\nextra\r\n$1\r\nb\r\n",
    )
    .await;
    let t = target("valkey", &resp.base(), &[]);
    let error = search(
        &ValkeyAdapter::new(&deps()),
        &t,
        STORE,
        json!({"query": "q"}),
        &ResolvedCredentials::None,
    )
    .await
    .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
}

// ---- Milvus ----

#[tokio::test]
async fn milvus_search_posts_the_collection_vector_and_allowed_fields_with_the_bearer_key() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"code": 0, "data": [{"id": 7, "distance": 0.8, "body": "Milvus text", "title": "T"}]}),
    ));
    let t = target("milvus", &server.base_url(), &MILVUS);
    let body = json!({
        "query": "q",
        "max_num_results": 4,
        "filter": "year > 2000",
        "outputFields": ["title"],
        "searchParams": {"nprobe": 8},
        "consistencyLevel": "Strong",
    });
    let page = search(&MilvusAdapter::new(&deps()), &t, "coll", body, &bearer())
        .await
        .unwrap();
    let sent = server.requests();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        (sent[0].method.as_str(), sent[0].path.as_str()),
        ("POST", "/v2/vectordb/entities/search")
    );
    assert_eq!(
        sent[0].header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    assert_eq!(
        sent[0].json(),
        json!({
            "filter": "year > 2000",
            "searchParams": {"nprobe": 8},
            "consistencyLevel": "Strong",
            "collectionName": "coll",
            "data": [[0.25, -0.5]],
            "annsField": "vec",
            "limit": 4,
            "outputFields": ["title", "body"],
            "dbName": "prod",
            "partitionNames": ["p1", "p2"],
        })
    );
    let found = &page["data"][0];
    assert_eq!(
        (found["file_id"].clone(), found["score"].clone()),
        (Value::Null, json!(0.8))
    );
    assert_eq!(
        found["content"],
        json!([{"type": "text", "text": "Milvus text"}])
    );
    assert_eq!(found["attributes"], json!({"title": "T"}));
}

#[tokio::test]
async fn milvus_client_fields_outside_the_allowlist_or_their_bounds_are_refused_before_sending() {
    let server = RecordingServer::start().await.unwrap();
    let t = target("milvus", &server.base_url(), &MILVUS);
    let many: Vec<String> = (0..65).map(|index| format!("f{index}")).collect();
    for body in [
        json!({"query": "q", "collectionName": "other"}),
        json!({"query": "q", "annsField": "other"}),
        json!({"query": "q", "filter": "x".repeat(4097)}),
        json!({"query": "q", "filter": 1}),
        json!({"query": "q", "consistencyLevel": "Weak"}),
        json!({"query": "q", "outputFields": ["a b"]}),
        json!({"query": "q", "outputFields": many}),
        json!({"query": "q", "searchParams": "nprobe"}),
        json!({"query": "q", "filters": {"key": "a", "type": "eq", "value": 1}}),
    ] {
        let error = search(
            &MilvusAdapter::new(&deps()),
            &t,
            "coll",
            body.clone(),
            &bearer(),
        )
        .await
        .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{body}"
        );
    }
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn milvus_answer_with_a_nonzero_code_fails_with_that_provider_code() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"code": 1100, "message": "invalid parameter"}),
    ));
    let t = target("milvus", &server.base_url(), &MILVUS);
    let error = search(
        &MilvusAdapter::new(&deps()),
        &t,
        "coll",
        json!({"query": "q"}),
        &bearer(),
    )
    .await
    .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
    assert_eq!(error.provider_code.as_deref(), Some("1100"));
}

#[tokio::test]
async fn milvus_without_its_vector_or_text_field_is_misconfigured_before_sending() {
    let server = RecordingServer::start().await.unwrap();
    for pairs in [
        &MILVUS[1..],
        &[MILVUS[0]][..],
        &[("milvus_anns_field", "v/x"), MILVUS[1]][..],
    ] {
        let t = target("milvus", &server.base_url(), pairs);
        let error = search(
            &MilvusAdapter::new(&deps()),
            &t,
            "coll",
            json!({"query": "q"}),
            &bearer(),
        )
        .await
        .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{pairs:?}"
        );
    }
    assert!(server.requests().is_empty());
}
