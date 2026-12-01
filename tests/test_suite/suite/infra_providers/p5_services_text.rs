//! The generic rerank, moderations and OCR services of a compat spec (plan P5 Task 9c, design
//! §7.4.2, §8.18.3 A table): the request each port builds from the spec's declared path and auth,
//! the usage it reports in the unit the spec declares, and the cost bound per declared unit. The
//! upstream is a recording server whose answers the tests write; shapes follow the Cohere rerank
//! reference (https://docs.cohere.com/reference/rerank) and the Mistral OCR reference
//! (https://docs.mistral.ai/api/endpoint/ocr), checked 2026-11-10, doc example, not recorded.
//! Prices come from the real catalog.

use litellm_app::inference::{CallEndpoint, RerankEndpoint};
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::meter::{InputUnit, Meter, TokenKind};
use litellm_domain::decisions::extraction::{self, DropPolicy};
use litellm_domain::decisions::ir::{IrAnswer, IrRequest};
use litellm_domain::decisions::systemone;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_infra_providers_compat::adapter::CompatAdapter;
use litellm_ports::decisions::{DecisionsCall, DecisionsProvider, ExtractionCall};
use litellm_ports::media::{MediaBody, OcrCall};
use litellm_ports::provider::Outcome;
use litellm_ports::provider::{
    CostBoundProvider, FrozenBody, FrozenRequest, ModerationsProvider, OcrProvider, RerankProvider,
    ResolvedCredentials,
};
use litellm_protocol::{moderations, ocr, rerank};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::p5_services::{BASE, adapter, frozen};
use super::wire::{SECRET, Target, call, price};

const SEARCH_UNITS: &str = "\n[services.rerank]\nunits = \"search_units\"\n";
const QUERIES: &str = "\n[services.rerank]\nunits = \"queries\"\n";
const RERANK_TOKENS: &str = "\n[services.rerank]\nunits = \"tokens\"\n";
const MODERATIONS: &str = "\n[services.moderations]\nunits = \"tokens\"\n";
const OCR_PAGES: &str = "\n[services.ocr]\nunits = \"pages\"\n";
const OCR_CREDITS: &str = "\n[services.ocr]\nunits = \"credits\"\n";
const DECISIONS: &str = "\n[services.decisions]\nunits = \"tokens\"\n";
const EXTRACTION: &str = "\n[services.extraction]\nunits = \"tokens\"\n";
const NOVA: &str = "amazon.nova-2-pro-preview-20251202-v1:0";

fn text(id: &str, services: &str) -> String {
    BASE.replace("id = \"mistral\"", &format!("id = \"{id}\""))
        .replace(
            "[endpoint.paths]",
            "[endpoint.paths]\nmoderations = \"/moderations\"\nocr = \"/ocr\"\ndecisions = \"/v1/systemone\"\nextraction = \"/v1/extraction\"",
        )
        .replace(
            "format = \"Bearer {key}\"",
            "format = \"Bearer {key}\"\nstatic_headers = { \"X-Source\" = \"litellm\" }",
        )
        .replace(
            "input = \"context_window\"",
            "input = \"tokenizer:o200k_base\"",
        )
        + services
}

struct Rig {
    server: RecordingServer,
    target: Target,
    adapter: CompatAdapter,
    creds: ResolvedCredentials,
}

impl Rig {
    async fn new(id: &str, model: &str, services: &str) -> Rig {
        let server = RecordingServer::start().await.unwrap();
        let base = format!("{}/v1", server.base_url());
        let adapter = adapter(&text(id, services));
        let creds = adapter
            .credentials_for(None, &SecretValue::new(SECRET))
            .unwrap();
        Rig {
            target: Target::new(id, &base, model),
            server,
            adapter,
            creds,
        }
    }

    fn bound(&self, request: FrozenRequest) -> Result<UpperBound, Unboundable> {
        self.adapter.bound(&self.target.view(), &request, &price())
    }

    fn bound_body(&self, body: MediaBody) -> Result<UpperBound, Unboundable> {
        self.bound(frozen(FrozenBody::Media(body)))
    }
}

fn rerank_request(documents: usize) -> rerank::Request {
    let documents: Vec<Value> = (0..documents).map(|n| json!(format!("doc {n}"))).collect();
    serde_json::from_value(json!({"model": "group", "query": "q", "documents": documents})).unwrap()
}

fn rerank_reply(billed: Value) -> Reply {
    Reply::json(
        200,
        &json!({
            "id": "5a2c",
            "results": [{"index": 0, "relevance_score": 0.9}],
            "meta": {"api_version": {"version": "1"}, "billed_units": billed}
        }),
    )
}

async fn rerank_usage(rig: &Rig, reply: Reply) -> Usage {
    rig.server.queue(reply);
    let span = tracing::Span::none();
    let view = rig.target.view();
    let (_, usage) = rig
        .adapter
        .rerank(call(rerank_request(2), &view, &rig.creds, &span))
        .await
        .unwrap();
    usage
}

fn quantity(usage: &Usage, unit: &ServiceUnit) -> Option<Decimal> {
    usage.service.get(unit).map(|quantity| quantity.value())
}

fn ocr_request(value: Value) -> ocr::Request {
    serde_json::from_value(value).unwrap()
}

fn inline_ocr(extra: Value) -> ocr::Request {
    let mut request = json!({
        "model": "group",
        "document": {"type": "document_url", "document_url": "data:application/pdf;base64,JVBERi0="}
    });
    request
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    ocr_request(request)
}

fn ocr_bound_request(request: ocr::Request, pages: Option<u64>) -> MediaBody {
    MediaBody::Ocr(OcrCall { request, pages })
}

#[tokio::test]
async fn rerank_request_is_built_with_declared_path_and_auth() {
    let rig = Rig::new("cohere", "rerank-english-v3.0", SEARCH_UNITS).await;
    rig.server.queue(rerank_reply(json!({"search_units": 1})));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let mut request = rerank_request(2);
    request.top_n = Some(1);
    let (response, _) = rig
        .adapter
        .rerank(call(request, &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(response.results.len(), 1);
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/rerank");
    assert_eq!(
        sent.header("authorization"),
        Some(&*format!("Bearer {SECRET}"))
    );
    assert_eq!(sent.header("x-source"), Some("litellm"));
    assert_eq!(
        sent.json(),
        json!({"model": "rerank-english-v3.0", "query": "q", "documents": ["doc 0", "doc 1"], "top_n": 1})
    );
}

#[tokio::test]
async fn rerank_billed_units_not_double_counted() {
    let both = json!({"search_units": 3, "input_tokens": 500});

    let by_units = Rig::new("cohere", "rerank-english-v3.0", SEARCH_UNITS).await;
    let usage = rerank_usage(&by_units, rerank_reply(both.clone())).await;
    assert_eq!(
        quantity(&usage, &ServiceUnit::RerankSearchUnits),
        Some(Decimal::from(3))
    );
    assert_eq!(usage.input_uncached, 0);
    assert_eq!(usage.usage_source, UsageSource::Upstream);

    let by_tokens = Rig::new("cohere", "rerank-english-v3.0", RERANK_TOKENS).await;
    let usage = rerank_usage(&by_tokens, rerank_reply(both)).await;
    assert_eq!(usage.input_uncached, 500);
    assert!(usage.service.is_empty());
}

#[tokio::test]
async fn rerank_without_a_billed_figure_reports_the_request_only() {
    let rig = Rig::new("cohere", "rerank-english-v3.0", SEARCH_UNITS).await;
    let usage = rerank_usage(&rig, rerank_reply(json!({}))).await;
    assert_eq!(usage.requests, 1);
    assert!(usage.service.is_empty());
    assert_eq!(usage.input_uncached, 0);
}

#[tokio::test]
async fn rerank_by_queries_counts_the_one_query_as_estimated() {
    let rig = Rig::new("cohere", "rerank-english-v3.0", QUERIES).await;
    let usage = rerank_usage(&rig, rerank_reply(json!({"search_units": 9}))).await;
    assert_eq!(
        quantity(&usage, &ServiceUnit::RerankQueries),
        Some(Decimal::ONE)
    );
    assert_eq!(quantity(&usage, &ServiceUnit::RerankSearchUnits), None);
    assert_eq!(usage.usage_source, UsageSource::Estimated);
}

#[tokio::test]
async fn rerank_search_units_bound_is_one_per_started_hundred_documents() {
    let rig = Rig::new("cohere", "rerank-english-v3.0", SEARCH_UNITS).await;
    let bound = |documents: usize| {
        rig.bound_body(MediaBody::Rerank(rerank_request(documents)))
            .unwrap()
            .amount
            .amount()
    };
    assert!(bound(1) > Decimal::ZERO);
    assert_eq!(bound(100), bound(1));
    assert_eq!(bound(101), bound(1) * Decimal::from(2));
    assert_eq!(bound(250), bound(1) * Decimal::from(3));
}

#[tokio::test]
async fn rerank_queries_bound_is_one_query_whatever_the_documents() {
    let rig = Rig::new("cohere", "rerank-english-v3.0", QUERIES).await;
    let bound = |documents: usize| {
        rig.bound_body(MediaBody::Rerank(rerank_request(documents)))
            .unwrap()
            .amount
            .amount()
    };
    assert!(bound(1) > Decimal::ZERO);
    assert_eq!(bound(500), bound(1));
}

#[tokio::test]
async fn token_declared_services_are_bounded_by_the_request_input() {
    for (services, body) in [
        (RERANK_TOKENS, MediaBody::Rerank(rerank_request(2))),
        (
            MODERATIONS,
            MediaBody::Moderations(serde_json::from_value(json!({"input": "hello"})).unwrap()),
        ),
    ] {
        let rig = Rig::new("mistral", "codestral-latest", services).await;
        let with_tokens = |tokens: u64| {
            rig.bound(FrozenRequest {
                priced_at: jiff::Timestamp::UNIX_EPOCH,
                input_tokens: Some(tokens),
                ..frozen(FrozenBody::Media(body.clone()))
            })
            .unwrap()
            .amount
            .amount()
        };
        let (small, large) = (with_tokens(10), with_tokens(1000));
        assert!(small > Decimal::ZERO);
        assert!(large > small);
    }
}

#[tokio::test]
async fn a_moderation_with_an_image_is_unboundable_when_images_are_unbounded() {
    let rig = Rig::new("mistral", "codestral-latest", MODERATIONS).await;
    let request: moderations::Request = serde_json::from_value(json!({
        "input": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
    }))
    .unwrap();
    let bound = rig.bound(FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        has_images: true,
        image_count: 1,
        ..frozen(FrozenBody::Media(MediaBody::Moderations(request)))
    });
    assert_eq!(
        bound.err(),
        Some(Unboundable {
            unit: "image_in",
            reason: "unbounded"
        })
    );
}

#[tokio::test]
async fn moderations_zero_priced_still_creates_an_operation() {
    let rig = Rig::new("openai", "omni-moderation-latest", MODERATIONS).await;
    rig.server.queue(Reply::json(
        200,
        &json!({
            "id": "modr-1",
            "model": "omni-moderation-latest",
            "results": [{"flagged": false, "categories": {"violence": false}, "category_scores": {"violence": 0.01}}]
        }),
    ));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let request: moderations::Request =
        serde_json::from_value(json!({"input": "hello", "model": "group"})).unwrap();
    let (response, usage) = rig
        .adapter
        .moderate(call(request, &view, &rig.creds, &span))
        .await
        .unwrap();
    assert!(!response.results[0].flagged);
    assert_eq!(usage.requests, 1);
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/moderations");
    assert_eq!(
        sent.json(),
        json!({"input": "hello", "model": "omni-moderation-latest"})
    );
    let bound = rig
        .bound_body(MediaBody::Moderations(
            serde_json::from_value(json!({"input": "hello"})).unwrap(),
        ))
        .unwrap();
    assert_eq!(bound.amount.amount(), Decimal::ZERO);
}

#[tokio::test]
async fn ocr_pages_exact_when_given() {
    let rig = Rig::new("mistral", "mistral-ocr-latest", OCR_PAGES).await;
    rig.server.queue(Reply::json(
        200,
        &json!({
            "pages": [{"index": 0, "markdown": "a"}],
            "model": "mistral-ocr-latest",
            "usage_info": {"pages_processed": 4, "doc_size_bytes": 10}
        }),
    ));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let (_, usage) = rig
        .adapter
        .ocr(call(inline_ocr(json!({})), &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(
        quantity(&usage, &ServiceUnit::OcrPages),
        Some(Decimal::from(4))
    );
    assert_eq!(quantity(&usage, &ServiceUnit::OcrAnnotationPages), None);
    assert_eq!(usage.usage_source, UsageSource::Upstream);
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/ocr");
    assert_eq!(sent.json()["model"], "mistral-ocr-latest");
    assert_eq!(
        sent.json()["document"]["document_url"],
        "data:application/pdf;base64,JVBERi0="
    );
}

#[tokio::test]
async fn ocr_without_a_reported_page_count_reports_the_request_only() {
    let rig = Rig::new("mistral", "mistral-ocr-latest", OCR_PAGES).await;
    rig.server.queue(Reply::json(
        200,
        &json!({"pages": [{"index": 0, "markdown": "a"}]}),
    ));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let (_, usage) = rig
        .adapter
        .ocr(call(inline_ocr(json!({})), &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(usage.requests, 1);
    assert!(usage.service.is_empty());
}

#[tokio::test]
async fn ocr_annotations_are_metered_per_page_too() {
    let rig = Rig::new("mistral", "mistral-ocr-latest", OCR_PAGES).await;
    rig.server.queue(Reply::json(
        200,
        &json!({"pages": [], "usage_info": {"pages_processed": 2}}),
    ));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let request = inline_ocr(json!({"bbox_annotation_format": {"type": "json_schema"}}));
    let (_, usage) = rig
        .adapter
        .ocr(call(request, &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(
        quantity(&usage, &ServiceUnit::OcrAnnotationPages),
        Some(Decimal::from(2))
    );
}

#[tokio::test]
async fn ocr_url_document_goes_through_url_policy() {
    let rig = Rig::new("mistral", "mistral-ocr-latest", OCR_PAGES).await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    for document in [
        json!({"type": "document_url", "document_url": "https://evil.test/a.pdf"}),
        json!({"type": "image_url", "image_url": {"url": "http://127.0.0.1/a.png"}}),
        json!({"type": "file", "file_id": "file-1"}),
        json!("data:application/pdf;base64,AA=="),
    ] {
        let request = ocr_request(json!({"model": "group", "document": document}));
        let Err(error) = rig
            .adapter
            .ocr(call(request, &view, &rig.creds, &span))
            .await
        else {
            panic!("refused: {document}");
        };
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false)
        );
    }
    assert!(
        rig.server.requests().is_empty(),
        "a client address never reaches the upstream"
    );
}

#[tokio::test]
async fn ocr_pages_bound_follows_the_billed_pages_and_annotations() {
    let rig = Rig::new("mistral", "mistral-ocr-latest", OCR_PAGES).await;
    let amount = |request: ocr::Request, pages: Option<u64>| {
        rig.bound_body(ocr_bound_request(request, pages))
            .map(|bound| bound.amount.amount())
    };
    let one = amount(inline_ocr(json!({})), Some(1)).unwrap();
    assert!(one > Decimal::ZERO);
    assert_eq!(
        amount(inline_ocr(json!({})), Some(3)).unwrap(),
        one * Decimal::from(3)
    );
    let annotated = amount(
        inline_ocr(json!({"document_annotation_format": {"type": "json_schema"}})),
        Some(1),
    )
    .unwrap();
    assert!(annotated > one);
    let null_format = amount(
        inline_ocr(json!({"document_annotation_format": null})),
        Some(1),
    )
    .unwrap();
    assert_eq!(null_format, one);
    assert_eq!(
        amount(inline_ocr(json!({})), None).err(),
        Some(Unboundable {
            unit: "ocr_pages",
            reason: "missing_input"
        })
    );
}

#[tokio::test]
async fn ocr_credits_have_no_per_page_ceiling_to_bound_by() {
    let rig = Rig::new("mistral", "mistral-ocr-latest", OCR_CREDITS).await;
    let bound = rig.bound_body(ocr_bound_request(inline_ocr(json!({})), Some(1)));
    assert_eq!(
        bound.err(),
        Some(Unboundable {
            unit: "ocr",
            reason: "units_not_bounded"
        })
    );
}

#[tokio::test]
async fn a_service_without_a_catalog_price_is_unboundable() {
    let rig = Rig::new("cohere", "no-such-reranker", SEARCH_UNITS).await;
    let bound = rig.bound_body(MediaBody::Rerank(rerank_request(1)));
    assert_eq!(
        bound.err(),
        Some(Unboundable {
            unit: "cost",
            reason: "price_missing"
        })
    );
}

const CHUNKED: &str = "\n[services.rerank]\nunits = \"search_units\"\nchunk_tokens = 100\n";

fn sized_rerank_request(query: &str, documents: usize, bytes: usize) -> rerank::Request {
    let documents: Vec<Value> = (0..documents).map(|_| json!("x".repeat(bytes))).collect();
    serde_json::from_value(json!({"model": "group", "query": query, "documents": documents}))
        .unwrap()
}

#[tokio::test]
async fn rerank_search_units_bound_counts_the_chunks_a_long_document_is_split_into() {
    let rig = Rig::new("cohere", "rerank-english-v3.0", CHUNKED).await;
    let bound = |query: &str, documents: usize, bytes: usize| {
        rig.bound_body(MediaBody::Rerank(sized_rerank_request(
            query, documents, bytes,
        )))
        .map(|bound| bound.amount.amount())
    };
    let one = bound("q", 1, 10).unwrap();
    assert!(one > Decimal::ZERO);
    assert_eq!(bound("q", 100, 10).unwrap(), one);
    assert_eq!(bound("q", 100, 196).unwrap(), one * Decimal::from(2));
    assert_eq!(bound("q", 100, 197).unwrap(), one * Decimal::from(3));
    assert_eq!(bound("q", 1, 9898).unwrap(), one);
    assert_eq!(bound("q", 1, 9899).unwrap(), one * Decimal::from(2));
    assert_eq!(
        bound("qqqqqqqqqq", 100, 178).unwrap(),
        one * Decimal::from(2)
    );
    assert_eq!(
        bound("qqqqqqqqqq", 100, 179).unwrap(),
        one * Decimal::from(3)
    );
}

#[tokio::test]
async fn rerank_chunk_bound_fails_closed_when_the_query_fills_the_chunk() {
    let rig = Rig::new("cohere", "rerank-english-v3.0", CHUNKED).await;
    let query = "q".repeat(100);
    let refused = rig
        .bound_body(MediaBody::Rerank(sized_rerank_request(&query, 1, 10)))
        .unwrap_err();
    assert_eq!(refused.reason, "query_exceeds_chunk");
}

#[tokio::test]
async fn rerank_without_a_chunk_size_keeps_one_unit_per_hundred_documents() {
    let rig = Rig::new("cohere", "rerank-english-v3.0", SEARCH_UNITS).await;
    let bound = |bytes: usize| {
        rig.bound_body(MediaBody::Rerank(sized_rerank_request("q", 100, bytes)))
            .unwrap()
            .amount
            .amount()
    };
    assert_eq!(bound(100_000), bound(1));
}

#[tokio::test]
async fn token_metered_rerank_without_a_billed_figure_reports_no_tokens() {
    let rig = Rig::new("cohere", "rerank-english-v3.0", RERANK_TOKENS).await;
    let usage = rerank_usage(&rig, rerank_reply(json!({}))).await;
    assert_eq!(usage.input_uncached, 0);
    assert!(usage.service.is_empty());

    let billed = rerank_usage(&rig, rerank_reply(json!({"input_tokens": 7}))).await;
    assert_eq!(billed.input_uncached, 7);
    assert_eq!(billed.usage_source, UsageSource::Upstream);
}

async fn settled(
    rig: &Rig,
    services: &str,
    request: rerank::Request,
    billed: Value,
) -> (Usage, UpperBound) {
    rig.server.queue(rerank_reply(billed));
    let ports = adapter(&text("cohere", services)).ports();
    let bound = rig.bound_body(MediaBody::Rerank(request.clone())).unwrap();
    let span = tracing::Span::none();
    let view = rig.target.view();
    let pending = RerankEndpoint::invoke(&ports, call(request, &view, &rig.creds, &span)).unwrap();
    let Outcome::Complete(_, usage) = pending.await.unwrap() else {
        panic!("a rerank completes in one piece");
    };
    let usage = if RerankEndpoint::settles_at_bound(&usage) {
        RerankEndpoint::at_bound(usage, &bound)
    } else {
        usage
    };
    (usage, bound)
}

#[tokio::test]
async fn token_metered_rerank_without_a_billed_figure_settles_at_the_upper_bound_not_the_bytes() {
    let rig = Rig::new("cohere", "rerank-english-v3.0", RERANK_TOKENS).await;
    let request = sized_rerank_request("q", 2, 40_000);
    let bytes = u64::try_from(serde_json::to_vec(&request.documents).unwrap().len()).unwrap();
    let (usage, bound) = settled(&rig, RERANK_TOKENS, request, json!({})).await;

    let bound_tokens = bound
        .units
        .get(&Meter::Input(InputUnit::Token(TokenKind::Text)))
        .unwrap()
        .value();
    assert_eq!(Decimal::from(usage.input_uncached), bound_tokens);
    assert_ne!(usage.input_uncached, bytes);
    assert_eq!(usage.usage_source, UsageSource::Estimated);
    assert!(usage.service.is_empty());
}

#[tokio::test]
async fn a_billed_token_figure_is_never_replaced_by_the_bound() {
    let rig = Rig::new("cohere", "rerank-english-v3.0", RERANK_TOKENS).await;
    let (usage, _) = settled(
        &rig,
        RERANK_TOKENS,
        rerank_request(2),
        json!({"input_tokens": 7}),
    )
    .await;
    assert_eq!(usage.input_uncached, 7);
    assert_eq!(usage.usage_source, UsageSource::Upstream);
}

#[tokio::test]
async fn a_search_unit_rerank_keeps_its_estimate_when_the_bound_has_no_tokens() {
    let rig = Rig::new("cohere", "rerank-english-v3.0", SEARCH_UNITS).await;
    let (usage, _) = settled(&rig, SEARCH_UNITS, rerank_request(2), json!({})).await;
    assert_eq!(usage.input_uncached, 0);
    assert_eq!(
        quantity(&usage, &ServiceUnit::RerankSearchUnits),
        Some(Decimal::ONE)
    );
    assert_eq!(usage.usage_source, UsageSource::Estimated);
}

fn decisions_request(extra: Value) -> IrRequest {
    let mut body = json!({
        "state": "the ticket",
        "questions": {
            "urgent": { "type": "noul", "instructions": "Is it urgent?" },
            "kind": { "type": "choice", "instructions": "Which?",
                      "criteria": { "bug": "a defect", "feature": null } },
        },
    });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    systemone::to_ir(&systemone::parse(&body).unwrap())
}

fn decisions_reply() -> Reply {
    Reply::json(
        200,
        &json!({
            "model": "codestral-latest",
            "answers": {
                "urgent": { "type": "noul", "noul": 0.25 },
                "kind": { "type": "choice", "choice": "bug", "confidence": 0.9,
                          "probabilities": { "bug": 0.9, "feature": 0.1 } },
            },
            "usage": { "input_tokens": 100, "output_tokens": 40, "cached_tokens": 30 },
        }),
    )
}

#[tokio::test]
async fn decisions_are_sent_in_the_systemone_wire_to_the_declared_path() {
    let rig = Rig::new("mistral", "codestral-latest", DECISIONS).await;
    rig.server.queue(decisions_reply());
    let span = tracing::Span::none();
    let view = rig.target.view();
    let request = DecisionsCall {
        request: decisions_request(json!({})),
    };
    let (response, usage) = rig
        .adapter
        .decide(call(request, &view, &rig.creds, &span))
        .await
        .unwrap();
    let sent = &rig.server.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/v1/systemone")
    );
    assert_eq!(
        sent.header("authorization"),
        Some(&*format!("Bearer {SECRET}"))
    );
    let body = sent.json();
    assert_eq!(body["model"], "codestral-latest");
    assert_eq!(body["state"], "the ticket");
    assert_eq!(
        body["questions"]
            .as_object()
            .unwrap()
            .keys()
            .collect::<Vec<_>>(),
        ["kind", "urgent"]
    );
    assert!(matches!(response.answers[0], IrAnswer::Choice { .. }));
    assert!(matches!(response.answers[1], IrAnswer::Predicate { .. }));
    assert_eq!(
        (
            usage.input_uncached,
            usage.cache_read,
            usage.output_text,
            usage.requests
        ),
        (70, 30, 40, 1)
    );
    assert_eq!(usage.usage_source, UsageSource::Upstream);
}

#[test]
fn a_spec_without_a_decisions_service_serves_no_decisions_port() {
    assert!(
        adapter(&text("mistral", MODERATIONS))
            .ports()
            .families
            .decisions
            .is_none()
    );
    assert!(
        adapter(&text("mistral", DECISIONS))
            .ports()
            .families
            .decisions
            .is_some()
    );
}

#[tokio::test]
async fn the_decisions_bound_counts_input_tokens_and_the_options_asked_about() {
    let rig = Rig::new("mistral", "codestral-latest", DECISIONS).await;
    let bound = |request: IrRequest, tokens: u64| {
        rig.bound(FrozenRequest {
            priced_at: jiff::Timestamp::UNIX_EPOCH,
            input_tokens: Some(tokens),
            ..frozen(FrozenBody::Media(MediaBody::Decisions(DecisionsCall {
                request,
            })))
        })
        .map(|bound| bound.amount.amount())
    };
    let small = bound(decisions_request(json!({})), 10).unwrap();
    assert!(small > Decimal::ZERO);
    assert!(bound(decisions_request(json!({})), 1000).unwrap() > small);
    let many = json!({ "questions": { "q": { "type": "choice",
        "criteria": (0..200).map(|i| (format!("c{i}"), Value::Null)).collect::<serde_json::Map<_, _>>() } } });
    assert!(bound(decisions_request(many), 10).unwrap() > small);
}

#[tokio::test]
async fn the_decisions_bound_counts_every_image_at_the_same_token_bound() {
    let rig = Rig::new("bedrock_converse", NOVA, DECISIONS).await;
    let image = format!("data:image/png;base64,{}", "A".repeat(8));
    let bound = |images: usize| {
        rig.bound(FrozenRequest {
            priced_at: jiff::Timestamp::UNIX_EPOCH,
            input_tokens: Some(10),
            ..frozen(FrozenBody::Media(MediaBody::Decisions(DecisionsCall {
                request: decisions_request(json!({ "images": vec![image.clone(); images] })),
            })))
        })
        .map(|bound| bound.amount.amount())
    };
    let none = bound(0).unwrap();
    let one = bound(1).unwrap() - none;
    let two = bound(2).unwrap() - none;
    assert!(
        one > Decimal::ZERO,
        "an image is bounded in tokens, never free"
    );
    assert_eq!(two, one * Decimal::from(2));
}

fn extraction_input(fields: Value, images: usize) -> extraction::ExtractionRequest {
    let image = format!("data:image/png;base64,{}", "A".repeat(8));
    extraction::parse(
        &json!({ "state": "invoice", "fields": fields, "images": vec![image; images] }),
        &DropPolicy::default(),
    )
    .unwrap()
    .request
}

#[tokio::test]
async fn the_extraction_bound_counts_input_tokens_images_and_the_fields_asked_for() {
    let rig = Rig::new("bedrock_converse", NOVA, EXTRACTION).await;
    let bound = |fields: Value, images: usize, tokens: u64| {
        rig.bound(FrozenRequest {
            priced_at: jiff::Timestamp::UNIX_EPOCH,
            input_tokens: Some(tokens),
            ..frozen(FrozenBody::Media(MediaBody::Extraction(ExtractionCall {
                request: extraction_input(fields, images),
            })))
        })
        .map(|bound| bound.amount.amount())
        .unwrap()
    };
    let scalar = json!({ "a": { "type": "text" } });
    let base = bound(scalar.clone(), 0, 10);
    assert!(base > Decimal::ZERO);
    assert!(
        bound(scalar.clone(), 0, 1000) > base,
        "input tokens raise the bound"
    );
    let two = bound(
        json!({ "a": { "type": "text" }, "b": { "type": "number" } }),
        0,
        10,
    );
    assert!(two > base, "every field asked for is bounded");
    let listed = bound(json!({ "a": { "type": "list", "items": "text" } }), 0, 10);
    assert!(listed > two, "a list is bounded above two scalar fields");
    let one_image = bound(scalar.clone(), 1, 10) - base;
    let two_images = bound(scalar, 2, 10) - base;
    assert!(
        one_image > Decimal::ZERO,
        "an image is bounded in tokens, never free"
    );
    assert_eq!(two_images, one_image * Decimal::from(2));
}
