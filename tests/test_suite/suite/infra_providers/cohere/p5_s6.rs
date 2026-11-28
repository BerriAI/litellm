//! P5 Task 23: cohere rerank (design §7.4.2 E-P5T23-3). The request is observed on the wire through
//! a `FaultProxy`, the answers are read from `DocServer` bodies built from the fields of
//! https://docs.cohere.com/reference/rerank (checked 2026-11-12, doc example, not recorded). The
//! facts not verified live are in live register 43.

use litellm_ports::media::MediaBody;
use litellm_ports::provider::RerankProvider;
use litellm_protocol::rerank;

use super::*;

const RERANK_MODEL: &str = "rerank-v3.5";

fn request(extra: Value) -> rerank::Request {
    let mut body = json!({
        "model": "client",
        "query": "which is best",
        "documents": ["alpha", {"text": "beta"}, "gamma"]
    });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(body).unwrap()
}

async fn rerank_once(
    server: &DocServer,
    request: rerank::Request,
) -> Result<(rerank::Response, Usage), UpstreamError> {
    let row = deployment_row(
        "cohere",
        &server.base(""),
        RERANK_MODEL,
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let span = tracing::Span::none();
    let creds = key();
    adapter().rerank(call(request, &view, &creds, &span)).await
}

async fn captured(request: rerank::Request) -> (Result<(), UpstreamError>, Vec<Sent>) {
    let proxy = FaultProxy::start(unused_target(), Fault::CaptureThenReset)
        .await
        .unwrap();
    let row = deployment_row(
        "cohere",
        &format!("http://{}", proxy.addr()),
        RERANK_MODEL,
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let span = tracing::Span::none();
    let creds = key();
    let result = adapter()
        .rerank(call(request, &view, &creds, &span))
        .await
        .map(|_| ());
    (
        result,
        proxy.captured_requests().iter().map(parsed).collect(),
    )
}

#[tokio::test]
async fn the_request_goes_to_v2_rerank_with_string_documents_and_the_forwarded_limits() {
    let (result, mut sent) =
        captured(request(json!({"top_n": 2, "max_tokens_per_doc": 512}))).await;
    let error = result.unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Connection, true)
    );
    let sent = sent.remove(0);
    assert_eq!(sent.path(), "/v2/rerank");
    assert_eq!(
        sent.body,
        json!({
            "model": RERANK_MODEL,
            "query": "which is best",
            "documents": ["alpha", "beta", "gamma"],
            "top_n": 2,
            "max_tokens_per_doc": 512
        })
    );
}

#[tokio::test]
async fn a_request_the_v2_wire_cannot_express_is_refused_before_anything_is_sent() {
    let cases = [
        json!({"documents": []}),
        json!({"documents": [7]}),
        json!({"documents": [{"text": "a", "title": "b"}]}),
        json!({"documents": [{"title": "b"}]}),
        json!({"top_n": 0}),
        json!({"rank_fields": ["title"]}),
        json!({"max_chunks_per_doc": 2}),
        json!({"priority_hint": 1}),
    ];
    for extra in cases {
        let (result, sent) = captured(request(extra.clone())).await;
        let error = result.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{extra}"
        );
        assert!(sent.is_empty(), "{extra}");
    }
}

const RESULTS: &str = r#"{
  "id": "07734bd2-2473-4f8a-af92-a1e1bd2dbd1d",
  "results": [{"index": 2, "relevance_score": 0.91}, {"index": 0, "relevance_score": 0.12}],
  "meta": {"api_version": {"version": "2"}, "billed_units": {"search_units": 2, "input_tokens": 7}}
}"#;

#[tokio::test]
async fn search_units_are_billed_alone_when_the_response_also_reports_input_tokens() {
    let server = DocServer::json(200, RESULTS).await;
    let (response, usage) = rerank_once(&server, request(json!({}))).await.unwrap();
    assert_eq!(server.paths(), ["/v2/rerank"]);
    assert_eq!(
        response.id.as_deref(),
        Some("07734bd2-2473-4f8a-af92-a1e1bd2dbd1d")
    );
    let order: Vec<(u32, f64)> = response
        .results
        .iter()
        .map(|result| (result.index, result.relevance_score))
        .collect();
    assert_eq!(order, [(2, 0.91), (0, 0.12)]);
    assert_eq!(usage.requests, 1);
    assert_eq!(usage.input_uncached, 0);
    assert_eq!(
        usage.service.get(&ServiceUnit::RerankSearchUnits).copied(),
        Some(litellm_domain::money::Quantity::from_u64(2))
    );
    let billed = response.meta.unwrap().billed_units.unwrap();
    assert_eq!(
        (billed.search_units, billed.input_tokens),
        (Some(2), Some(7))
    );
}

#[tokio::test]
async fn a_response_that_reports_only_input_tokens_bills_those_tokens() {
    let body = r#"{"results":[{"index":0,"relevance_score":0.5}],"meta":{"billed_units":{"input_tokens":192}}}"#;
    let server = DocServer::json(200, body).await;
    let (_, usage) = rerank_once(&server, request(json!({}))).await.unwrap();
    assert_eq!(usage.input_uncached, 192);
    assert!(usage.service.is_empty());
}

#[tokio::test]
async fn a_response_without_a_billed_figure_reports_only_the_request() {
    let body = r#"{"results":[{"index":0,"relevance_score":0.5}]}"#;
    let server = DocServer::json(200, body).await;
    let (_, usage) = rerank_once(&server, request(json!({}))).await.unwrap();
    assert_eq!(usage.requests, 1);
    assert_eq!(usage.input_uncached, 0);
    assert!(usage.service.is_empty());
}

#[tokio::test]
async fn a_result_that_names_no_document_or_a_document_twice_is_malformed() {
    for body in [
        r#"{"results":[{"index":3,"relevance_score":0.5}]}"#,
        r#"{"results":[{"index":1,"relevance_score":0.5},{"index":1,"relevance_score":0.4}]}"#,
        r#"{"results":[{"index":-1,"relevance_score":0.5}]}"#,
        r#"{"not":"a rerank answer"}"#,
    ] {
        let server = DocServer::json(200, body).await;
        let error = rerank_once(&server, request(json!({}))).await.unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server, "{body}");
    }
}

#[tokio::test]
async fn returned_documents_are_echoed_from_the_request_not_the_upstream() {
    let server = DocServer::json(200, RESULTS).await;
    let (response, _) = rerank_once(&server, request(json!({"return_documents": true})))
        .await
        .unwrap();
    assert_eq!(response.results[0].document, Some(json!({"text": "gamma"})));
    assert_eq!(response.results[1].document, Some(json!({"text": "alpha"})));
    let (plain, _) = rerank_once(&server, request(json!({"return_documents": false})))
        .await
        .unwrap();
    assert!(plain.results.iter().all(|result| result.document.is_none()));
}

#[test]
fn the_bound_is_one_search_unit_per_started_hundred_documents() {
    let adapter = adapter();
    let base = Url::parse("https://api.cohere.com").unwrap();
    let row = deployment_row(
        "cohere",
        base.as_str(),
        RERANK_MODEL,
        DeploymentParams::default(),
    );
    let view = deployment_view(&row, &base);
    let bound = |documents: usize| {
        let docs: Vec<Value> = (0..documents).map(|n| json!(format!("doc {n}"))).collect();
        let request: rerank::Request =
            serde_json::from_value(json!({"model": "client", "query": "q", "documents": docs}))
                .unwrap();
        adapter
            .bound(
                &view,
                &frozen(FrozenBody::Media(MediaBody::Rerank(request))),
                &price(),
            )
            .unwrap()
            .amount
    };
    assert_eq!(bound(1), bound(100));
    assert!(bound(100) < bound(101));
    assert_eq!(bound(101), bound(200));
    assert!(bound(200) < bound(201));
    assert_eq!(bound(201), bound(300));
}

#[test]
fn a_rerank_model_the_catalog_does_not_price_has_no_bound() {
    let adapter = adapter();
    let base = Url::parse("https://api.cohere.com").unwrap();
    let row = deployment_row(
        "cohere",
        base.as_str(),
        "rerank-unknown-9",
        DeploymentParams::default(),
    );
    let view = deployment_view(&row, &base);
    let request: rerank::Request =
        serde_json::from_value(json!({"model": "client", "query": "q", "documents": ["a"]}))
            .unwrap();
    let error = adapter
        .bound(
            &view,
            &frozen(FrozenBody::Media(MediaBody::Rerank(request))),
            &price(),
        )
        .unwrap_err();
    assert_eq!(error.reason, "price_missing");
}
