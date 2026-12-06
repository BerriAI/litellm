//! P5 Task 22a: vertex_ai rerank and image generation (design §7.4.2 E-P5T22-1 and E-P5T22-2).
//! The upstream is the `Upstream` of the parent module (narrow D2 exception), request bodies follow
//! the Google pages named in the design and are not claimed to be recorded; the facts not
//! verified live are in live register 40.

use litellm_domain::cost::bound::UpperBound;
use litellm_domain::money::Quantity;
use litellm_domain::usage::{ImageQuality, ImageSize, ServiceUnit};
use litellm_infra_providers_google::rerank::{PARAM_RANKING_LOCATION, ranking_url};
use litellm_ports::media::MediaBody;
use litellm_ports::provider::{ImagesProvider, RerankProvider, Upload};
use litellm_protocol::{images, rerank};
use rust_decimal::Decimal;

use super::*;

const RANKER: &str = "semantic-ranker-default-004";
const IMAGEN: &str = "imagen-4.0-generate-001";
const RANK_PATH: &str =
    "/v1/projects/proj-1/locations/global/rankingConfigs/default_ranking_config:rank";
const IMAGEN_PATH: &str = "/v1/projects/proj-1/locations/us-central1/publishers/google/models/imagen-4.0-generate-001:predict";

fn dec(text: &str) -> Decimal {
    text.parse().unwrap()
}

fn rerank_request(documents: Value) -> rerank::Request {
    serde_json::from_value(json!({"model": "client", "query": "q", "documents": documents}))
        .unwrap()
}

fn short_documents(count: usize) -> Value {
    Value::Array((0..count).map(|_| json!("d")).collect())
}

async fn rerank_call(
    target: &Target,
    request: rerank::Request,
) -> Result<(rerank::Response, Usage), UpstreamError> {
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    VertexAdapter::new(deps())
        .rerank(call(request, &view, &creds, &span))
        .await
}

pub(super) fn media_bound(
    target: &Target,
    body: MediaBody,
    prices: &InlinePrices,
) -> Result<UpperBound, litellm_domain::cost::bound::Unboundable> {
    let adapter = VertexAdapter::new(GoogleDeps {
        prices: Arc::new(prices.clone()),
        ..deps()
    });
    adapter.bound(
        &target.view(),
        &FrozenRequest {
            priced_at: jiff::Timestamp::UNIX_EPOCH,
            body: FrozenBody::Media(body),
            raw: bytes::Bytes::new(),
            input_tokens: None,
            n: 1,
            has_images: false,
            image_count: 0,
            tool_schema_bytes: 0,
            streaming: false,
        },
        &price(),
    )
}

#[derive(Clone)]
pub(super) struct InlinePrices(pub(super) Arc<CatalogDocument>);

impl InlinePrices {
    pub(super) fn real() -> InlinePrices {
        InlinePrices(Arc::new(
            parse_document(&std::fs::read(litellm_test_suite::catalog_path()).unwrap()).unwrap(),
        ))
    }

    fn imagen(per_image: &str) -> InlinePrices {
        let doc = json!({
            "vertex_ai/imagen-4.0-generate-001": {
                "litellm_provider": "vertex_ai",
                "mode": "image_generation",
                "output_cost_per_image": per_image.parse::<f64>().unwrap()
            }
        });
        InlinePrices(Arc::new(
            parse_document(doc.to_string().as_bytes()).unwrap(),
        ))
    }
}

impl PriceLookup for InlinePrices {
    fn model(
        &self,
        _: &PriceVersion,
        provider: &ProviderId,
        model: &str,
    ) -> Option<Arc<CatalogEntry>> {
        litellm_app::catalog::lookup(&self.0, &provider.0, model)
            .cloned()
            .map(Arc::new)
    }
}

fn queries_of(usage: &Usage) -> Decimal {
    usage
        .service
        .get(&ServiceUnit::RerankQueries)
        .unwrap()
        .value()
}

fn unsent(error: &UpstreamError) -> (UpstreamErrorClass, bool) {
    (error.class, error.sent)
}

#[tokio::test]
async fn rerank_posts_the_documented_body_with_the_bearer_token() {
    let upstream = Upstream::start(Reply::json(
        200,
        &json!({"records": [{"id": "1", "score": 0.9}, {"id": "0", "score": 0.1}]}),
    ))
    .await;
    let target = Target::vertex(&upstream.base(), RANKER, &[]);
    let (response, usage) = rerank_call(&target, rerank_request(json!(["a", "b"])))
        .await
        .unwrap();
    let sent = upstream.only_request();
    assert_eq!(sent.path, RANK_PATH);
    assert_eq!(
        sent.body,
        json!({
            "model": RANKER,
            "query": "q",
            "records": [{"id": "0", "content": "a"}, {"id": "1", "content": "b"}],
            "ignoreRecordDetailsInResponse": true
        })
    );
    assert_eq!(
        sent.headers["authorization"].to_str().unwrap(),
        format!("Bearer {TOKEN}")
    );
    let ranked: Vec<(u32, f64)> = response
        .results
        .iter()
        .map(|result| (result.index, result.relevance_score))
        .collect();
    assert_eq!(ranked, vec![(1, 0.9), (0, 0.1)]);
    assert!(response.results.iter().all(|r| r.document.is_none()));
    assert_eq!(usage.usage_source, UsageSource::Estimated);
    assert_eq!(usage.requests, 1);
    assert_eq!(queries_of(&usage), dec("1"));
}

#[tokio::test]
async fn rerank_maps_object_documents_top_n_and_echoed_documents() {
    let upstream = Upstream::start(Reply::json(
        200,
        &json!({"records": [{"id": "1", "score": 0.5}, {"id": "0", "score": 0.4}]}),
    ))
    .await;
    let target = Target::vertex(&upstream.base(), RANKER, &[]);
    let request = serde_json::from_value(json!({
        "model": "client", "query": "q", "top_n": 2, "return_documents": true,
        "documents": [{"title": "t", "text": "x"}, {"content": "y"}]
    }))
    .unwrap();
    let (response, _) = rerank_call(&target, request).await.unwrap();
    let sent = upstream.only_request();
    assert_eq!(
        sent.body["records"],
        json!([{"id": "0", "title": "t", "content": "x"}, {"id": "1", "content": "y"}])
    );
    assert_eq!(sent.body["topN"], json!(2));
    let echoed: Vec<Option<Value>> = response.results.into_iter().map(|r| r.document).collect();
    assert_eq!(
        echoed,
        vec![
            Some(json!({"content": "y"})),
            Some(json!({"title": "t", "text": "x"}))
        ]
    );
}

#[tokio::test]
async fn rerank_is_billed_in_queries_of_one_hundred_records() {
    let reply = || Reply::json(200, &json!({"records": []}));
    let queries = |count: usize| async move {
        let upstream = Upstream::start(reply()).await;
        let target = Target::vertex(&upstream.base(), RANKER, &[]);
        let (_, usage) = rerank_call(&target, rerank_request(short_documents(count)))
            .await
            .unwrap();
        queries_of(&usage)
    };
    assert_eq!(queries(100).await, dec("1"));
    assert_eq!(queries(101).await, dec("2"));
    assert_eq!(queries(1000).await, dec("10"));
    let target = Target::vertex("http://127.0.0.1:1", RANKER, &[]);
    let bound = |count: usize| {
        media_bound(
            &target,
            MediaBody::Rerank(rerank_request(short_documents(count))),
            &InlinePrices::real(),
        )
        .unwrap()
        .amount
        .amount()
    };
    assert_eq!(bound(100), dec("0.001"));
    assert_eq!(bound(101), dec("0.002"));
}

#[tokio::test]
async fn rerank_refuses_what_it_cannot_express_before_sending() {
    let upstream = Upstream::start(Reply::json(200, &json!({"records": []}))).await;
    let refused = (UpstreamErrorClass::BadRequest, false);
    let target = Target::vertex(&upstream.base(), RANKER, &[]);
    for documents in [
        json!([]),
        short_documents(1001),
        json!([7]),
        json!([""]),
        json!([{"text": "x", "content": "y"}]),
        json!([{"text": "x", "metadata": 1}]),
        json!([{"text": 3}]),
    ] {
        let error = rerank_call(&target, rerank_request(documents))
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), refused);
    }
    let top_zero =
        serde_json::from_value(json!({"model": "c", "query": "q", "documents": ["a"], "top_n": 0}))
            .unwrap();
    assert_eq!(
        unsent(&rerank_call(&target, top_zero).await.unwrap_err()),
        refused
    );
    let mut strict = row(
        "vertex_ai",
        &upstream.base(),
        RANKER,
        &[("project", "proj-1")],
    );
    strict.params.unsupported_params = UnsupportedPolicy::Reject;
    let extra = serde_json::from_value(
        json!({"model": "c", "query": "q", "documents": ["a"], "max_tokens_per_doc": 8}),
    )
    .unwrap();
    assert_eq!(
        unsent(&rerank_call(&Target::of(strict), extra).await.unwrap_err()),
        refused
    );
    let chat_model = Target::vertex(&upstream.base(), GEMINI_MODEL, &[]);
    assert_eq!(
        unsent(
            &rerank_call(&chat_model, rerank_request(json!(["a"])))
                .await
                .unwrap_err()
        ),
        refused
    );
    let bad_location = Target::vertex(&upstream.base(), RANKER, &[(PARAM_RANKING_LOCATION, "ap")]);
    assert_eq!(
        unsent(
            &rerank_call(&bad_location, rerank_request(json!(["a"])))
                .await
                .unwrap_err()
        ),
        (UpstreamErrorClass::Server, false)
    );
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn rerank_result_id_outside_the_documents_is_a_malformed_answer() {
    for id in ["2", "x", "-1"] {
        let upstream = Upstream::start(Reply::json(
            200,
            &json!({"records": [{"id": id, "score": 0.5}]}),
        ))
        .await;
        let target = Target::vertex(&upstream.base(), RANKER, &[]);
        let error = rerank_call(&target, rerank_request(json!(["a", "b"])))
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true), "{id}");
    }
}

#[test]
fn the_ranking_host_follows_the_ranking_location_not_the_vertex_location() {
    let host_of = |base: &str, params: &[(&str, &str)]| {
        let target = Target::vertex(base, RANKER, params);
        let url = ranking_url(&target.view()).unwrap();
        format!("{}{}", url.host_str().unwrap(), url.path())
    };
    let google = "https://us-central1-aiplatform.googleapis.com";
    assert_eq!(
        host_of(google, &[]),
        format!("discoveryengine.googleapis.com{RANK_PATH}")
    );
    assert_eq!(
        host_of(google, &[(PARAM_RANKING_LOCATION, "eu")]),
        "eu-discoveryengine.googleapis.com/v1/projects/proj-1/locations/eu/rankingConfigs/default_ranking_config:rank"
    );
    assert_eq!(
        host_of("https://proxy.example.com", &[]),
        format!("proxy.example.com{RANK_PATH}")
    );
}

#[test]
fn only_ranker_and_imagen_models_advertise_their_endpoint() {
    let protocols = |model: &str| {
        let target = Target::vertex("http://127.0.0.1:1", model, &[]);
        VertexAdapter::new(deps())
            .capabilities(&target.view())
            .native
            .iter()
            .collect::<Vec<_>>()
    };
    assert_eq!(protocols(RANKER), vec![Protocol::Rerank]);
    assert_eq!(
        protocols(IMAGEN),
        vec![Protocol::ImageGeneration, Protocol::ImageEdit]
    );
    assert!(protocols(GEMINI_MODEL).contains(&Protocol::Chat));
    assert!(!protocols(GEMINI_MODEL).contains(&Protocol::Rerank));
}

fn image_request(extra: Value) -> images::GenerateRequest {
    let mut body = json!({"model": "client", "prompt": "a cat"});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(body).unwrap()
}

async fn generate(
    target: &Target,
    request: images::GenerateRequest,
) -> Result<Outcome<images::Response, litellm_ports::provider::ImageStreamEvent>, UpstreamError> {
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    VertexAdapter::new(deps())
        .generate(call(request, &view, &creds, &span))
        .await
}

fn complete(
    outcome: Outcome<images::Response, litellm_ports::provider::ImageStreamEvent>,
) -> (images::Response, Usage) {
    match outcome {
        Outcome::Complete(response, usage) => (response, usage),
        Outcome::Stream(_) => panic!("a unary answer"),
    }
}

fn flat_count(usage: &Usage) -> Decimal {
    usage
        .service
        .get(&ServiceUnit::ImageCount {
            size: ImageSize::new("auto"),
            quality: ImageQuality::new("auto"),
        })
        .unwrap()
        .value()
}

#[tokio::test]
async fn image_generation_posts_the_imagen_body_and_counts_the_images_returned() {
    let upstream = Upstream::start(Reply::json(
        200,
        &json!({"predictions": [
            {"bytesBase64Encoded": "AAAA", "mimeType": "image/png", "prompt": "a better cat"},
            {"raiFilteredReason": "blocked"},
            {"bytesBase64Encoded": "BBBB", "mimeType": "image/png"}
        ]}),
    ))
    .await;
    let target = Target::vertex(&upstream.base(), IMAGEN, &[]);
    let request = image_request(json!({"n": 3, "size": "1920x1080"}));
    let (response, usage) = complete(generate(&target, request).await.unwrap());
    let sent = upstream.only_request();
    assert_eq!(sent.path, IMAGEN_PATH);
    assert_eq!(
        sent.body,
        json!({
            "instances": [{"prompt": "a cat"}],
            "parameters": {"sampleCount": 3, "aspectRatio": "16:9"}
        })
    );
    let produced: Vec<(Option<String>, Option<String>)> = response
        .data
        .into_iter()
        .map(|image| (image.b64_json, image.revised_prompt))
        .collect();
    assert_eq!(
        produced,
        vec![
            (Some("AAAA".to_owned()), Some("a better cat".to_owned())),
            (Some("BBBB".to_owned()), None)
        ]
    );
    assert_eq!(usage.usage_source, UsageSource::Estimated);
    assert_eq!(flat_count(&usage), dec("2"));
}

#[tokio::test]
async fn image_generation_defaults_to_one_sample_and_no_aspect_ratio() {
    let upstream = Upstream::start(Reply::json(
        200,
        &json!({"predictions": [{"bytesBase64Encoded": "AAAA"}]}),
    ))
    .await;
    let target = Target::vertex(&upstream.base(), IMAGEN, &[]);
    generate(
        &target,
        image_request(json!({"response_format": "b64_json"})),
    )
    .await
    .unwrap();
    assert_eq!(
        upstream.only_request().body["parameters"],
        json!({"sampleCount": 1})
    );
}

#[tokio::test]
async fn image_generation_refuses_what_it_cannot_express_before_sending() {
    let upstream = Upstream::start(Reply::json(200, &json!({"predictions": []}))).await;
    let target = Target::vertex(&upstream.base(), IMAGEN, &[]);
    let refused = (UpstreamErrorClass::BadRequest, false);
    for extra in [
        json!({"n": 0}),
        json!({"n": 5}),
        json!({"size": "1024x1536"}),
        json!({"size": "wide"}),
        json!({"response_format": "url"}),
        json!({"stream": true}),
    ] {
        let error = generate(&target, image_request(extra)).await.err().unwrap();
        assert_eq!(unsent(&error), refused);
    }
    let mut strict = row(
        "vertex_ai",
        &upstream.base(),
        IMAGEN,
        &[("project", "proj-1"), ("location", "us-central1")],
    );
    strict.params.unsupported_params = UnsupportedPolicy::Reject;
    let error = generate(&Target::of(strict), image_request(json!({"quality": "hd"})))
        .await
        .err()
        .unwrap();
    assert_eq!(unsent(&error), refused);
    let chat_model = Target::vertex(&upstream.base(), GEMINI_MODEL, &[]);
    let error = generate(&chat_model, image_request(json!({})))
        .await
        .err()
        .unwrap();
    assert_eq!(unsent(&error), refused);
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn image_generation_with_every_prediction_withheld_is_a_content_policy_failure() {
    let withheld = Upstream::start(Reply::json(
        200,
        &json!({"predictions": [{"raiFilteredReason": "blocked"}]}),
    ))
    .await;
    let target = Target::vertex(&withheld.base(), IMAGEN, &[]);
    let error = generate(&target, image_request(json!({})))
        .await
        .err()
        .unwrap();
    assert_eq!(unsent(&error), (UpstreamErrorClass::ContentPolicy, true));
    let empty = Upstream::start(Reply::json(200, &json!({"predictions": []}))).await;
    let target = Target::vertex(&empty.base(), IMAGEN, &[]);
    let error = generate(&target, image_request(json!({})))
        .await
        .err()
        .unwrap();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
}

#[tokio::test]
async fn an_image_edit_without_an_image_and_any_variation_are_refused_unsent() {
    let upstream = Upstream::start(Reply::json(200, &json!({"predictions": []}))).await;
    let target = Target::vertex(&upstream.base(), IMAGEN, &[]);
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    let adapter = VertexAdapter::new(deps());
    let edit = Upload {
        fields: serde_json::from_value(json!({"model": "c", "prompt": "p"})).unwrap(),
        files: Vec::new(),
    };
    let error = adapter
        .edit(call(edit, &view, &creds, &span))
        .await
        .err()
        .unwrap();
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    let variation = Upload {
        fields: serde_json::from_value(json!({"model": "c"})).unwrap(),
        files: Vec::new(),
    };
    let error = adapter
        .variation(call(variation, &view, &creds, &span))
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    assert_eq!(upstream.requests(), 0);
}

#[test]
fn the_image_bound_is_the_flat_rate_times_the_samples_asked_for() {
    let target = Target::vertex("http://127.0.0.1:1", IMAGEN, &[]);
    let bound = |extra: Value, prices: &InlinePrices| {
        media_bound(
            &target,
            MediaBody::ImageGeneration(image_request(extra)),
            prices,
        )
    };
    let flat = InlinePrices::imagen("0.04");
    assert_eq!(
        bound(json!({"n": 3}), &flat).unwrap().amount.amount(),
        dec("0.12")
    );
    assert_eq!(
        bound(json!({}), &flat).unwrap().amount.amount(),
        dec("0.04")
    );
    let units: Vec<Quantity> = bound(json!({"n": 3}), &flat)
        .unwrap()
        .units
        .values()
        .copied()
        .collect();
    assert_eq!(units, vec![Quantity::from_u64(3)]);
    let missing = bound(json!({}), &InlinePrices::real()).unwrap_err();
    assert_eq!((missing.unit, missing.reason), ("cost", "price_missing"));
    assert!(
        missing.refused_under_every_scope(),
        "refused with or without a hard budget"
    );
    let other = media_bound(
        &target,
        MediaBody::Rerank(rerank_request(json!(["a"]))),
        &flat,
    )
    .unwrap_err();
    assert_eq!((other.unit, other.reason), ("media", "protocol_not_served"));
}
