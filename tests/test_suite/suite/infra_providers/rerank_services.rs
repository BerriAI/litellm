//! DeepInfra and Hugging Face rerank (reference `litellm/llms/deepinfra/rerank` and
//! `litellm/llms/huggingface/rerank`, read 2026-12-04) and NVIDIA NIM rerank (reference
//! `litellm/llms/nvidia_nim/rerank`, read 2026-12-05). The vendor answers are shaped from the
//! reference's parsing code, not recorded.

use litellm_domain::cost::bound::Unboundable;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::ServiceUnit;
use litellm_ports::media::MediaBody;
use litellm_ports::provider::{CostBoundProvider, FrozenBody, RerankProvider};
use litellm_protocol::rerank;
use litellm_test_suite::recording_server::Reply;
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::p5_services::frozen;
use super::wire::{SECRET, ServiceRig, call, price};

const DEEPINFRA_MODEL: &str = "Qwen/Qwen3-Reranker-4B";

fn request(extra: Value) -> rerank::Request {
    let mut body = json!({"model": "group", "query": "q", "documents": ["a", {"text": "b"}]});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(body).unwrap()
}

#[tokio::test]
async fn deepinfra_rerank_posts_one_query_per_document_beside_the_openai_base_and_bills_the_input_tokens()
 {
    let rig = ServiceRig::new("deepinfra", "/v1/openai", DEEPINFRA_MODEL).await;
    rig.server.queue(Reply::json(
        200,
        &json!({"scores": [0.2, 0.9], "input_tokens": 17, "request_id": "r-1",
            "inference_status": {"status": "succeeded", "cost": 0.0}}),
    ));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let (response, usage) = rig
        .adapter
        .rerank(call(
            request(json!({"instruction": "be strict"})),
            &view,
            &rig.creds,
            &span,
        ))
        .await
        .unwrap();
    assert_eq!(response.id.as_deref(), Some("r-1"));
    let scores: Vec<(u32, f64)> = response
        .results
        .iter()
        .map(|result| (result.index, result.relevance_score))
        .collect();
    assert_eq!(scores, vec![(0, 0.2), (1, 0.9)]);
    assert_eq!(usage.input_uncached, 17);
    let sent = &rig.server.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/v1/inference/Qwen/Qwen3-Reranker-4B")
    );
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    assert_eq!(
        sent.json(),
        json!({
            "queries": ["q", "q"], "documents": ["a", "b"], "instruction": "be strict"
        })
    );
}

#[tokio::test]
async fn deepinfra_rerank_without_a_token_count_bills_no_figure_it_was_not_given() {
    let rig = ServiceRig::new("deepinfra", "/v1/openai", DEEPINFRA_MODEL).await;
    rig.server
        .queue(Reply::json(200, &json!({"scores": [0.5, 0.4]})));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let (_, usage) = rig
        .adapter
        .rerank(call(request(json!({})), &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(usage.input_uncached, 0);
}

#[tokio::test]
async fn deepinfra_rerank_refuses_what_its_wire_cannot_carry_before_sending() {
    let rig = ServiceRig::new("deepinfra", "/v1/openai", DEEPINFRA_MODEL).await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    for extra in [
        json!({"top_n": 1}),
        json!({"return_documents": true}),
        json!({"rank_fields": ["title"]}),
        json!({"webhook": "https://client.example/hook"}),
        json!({"service_tier": "priority"}),
        json!({"instruction": 7}),
        json!({"documents": [7]}),
    ] {
        let error = rig
            .adapter
            .rerank(call(request(extra.clone()), &view, &rig.creds, &span))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{extra}"
        );
    }
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn deepinfra_rerank_refuses_a_model_that_would_change_the_path_before_sending() {
    let span = tracing::Span::none();
    for model in ["../v2/admin", "a//b", "a/./b", "a b"] {
        let rig = ServiceRig::new("deepinfra", "/v1/openai", model).await;
        let view = rig.target.view();
        let error = rig
            .adapter
            .rerank(call(request(json!({})), &view, &rig.creds, &span))
            .await
            .unwrap_err();
        assert!(!error.sent, "{model}");
        assert!(rig.server.requests().is_empty(), "{model}");
    }
}

#[tokio::test]
async fn huggingface_rerank_posts_texts_to_the_endpoint_and_bills_one_search_unit() {
    let rig = ServiceRig::new("huggingface", "", "reranker").await;
    rig.server.queue(Reply::json(
        200,
        &json!([{"index": 1, "score": 0.9, "text": "b"}, {"index": 0, "score": 0.1}]),
    ));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let (response, usage) = rig
        .adapter
        .rerank(call(
            request(json!({"top_n": 2, "return_documents": true, "truncate": true})),
            &view,
            &rig.creds,
            &span,
        ))
        .await
        .unwrap();
    assert_eq!(response.results.len(), 2);
    assert_eq!(response.results[0].index, 1);
    assert_eq!(response.results[0].document, Some(json!({"text": "b"})));
    assert_eq!(response.results[1].document, None);
    let searches: Decimal = usage
        .service
        .iter()
        .filter(|(unit, _)| matches!(unit, ServiceUnit::RerankSearchUnits))
        .map(|(_, quantity)| quantity.value())
        .sum();
    assert_eq!(searches, Decimal::from(1));
    let sent = &rig.server.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/rerank")
    );
    assert_eq!(
        sent.json(),
        json!({
            "raw_scores": false, "truncation_direction": "Right", "query": "q",
            "texts": ["a", "b"], "top_n": 2, "return_text": true, "truncate": true
        })
    );
}

#[tokio::test]
async fn huggingface_rerank_refuses_what_its_wire_cannot_carry_before_sending() {
    let rig = ServiceRig::new("huggingface", "", "reranker").await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    for extra in [
        json!({"rank_fields": ["title"]}),
        json!({"max_tokens_per_doc": 10}),
        json!({"truncate": "yes"}),
        json!({"truncation_direction": "Middle"}),
        json!({"raw_scores": true}),
        json!({"documents": [7]}),
    ] {
        let error = rig
            .adapter
            .rerank(call(request(extra.clone()), &view, &rig.creds, &span))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{extra}"
        );
    }
    assert!(rig.server.requests().is_empty());
}

/// The retrieval route names the model with `_` as the catalog keys it; the body reads it as `.`.
const NIM_MODEL: &str = "nvidia/llama-3_2-nv-rerankqa-1b-v2";

#[tokio::test]
async fn nvidia_nim_rerank_posts_passages_at_the_retrieval_route_with_the_dotted_model_and_bills_one_query()
 {
    let rig = ServiceRig::new("nvidia_nim", "/v1", NIM_MODEL).await;
    rig.server.queue(Reply::json(
        200,
        &json!({"rankings": [{"index": 1, "logit": 4.5}, {"index": 0, "logit": -2.0}],
            "usage": {"total_tokens": 9}}),
    ));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let (response, usage) = rig
        .adapter
        .rerank(call(
            request(json!({"top_n": 2, "truncate": "END"})),
            &view,
            &rig.creds,
            &span,
        ))
        .await
        .unwrap();
    let scores: Vec<(u32, f64)> = response
        .results
        .iter()
        .map(|result| (result.index, result.relevance_score))
        .collect();
    assert_eq!(scores, vec![(1, 4.5), (0, -2.0)]);
    assert!(
        response
            .results
            .iter()
            .all(|result| result.document.is_none())
    );
    assert_eq!(
        usage
            .service
            .get(&ServiceUnit::RerankQueries)
            .map(|q| q.value()),
        Some(Decimal::from(1))
    );
    assert_eq!(usage.input_uncached, 0);
    let sent = &rig.server.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        (
            "POST",
            "/v1/retrieval/nvidia/llama-3_2-nv-rerankqa-1b-v2/reranking"
        )
    );
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    assert_eq!(
        sent.json(),
        json!({
            "model": "nvidia/llama-3.2-nv-rerankqa-1b-v2", "query": {"text": "q"},
            "passages": [{"text": "a"}, {"text": "b"}], "top_k": 2, "truncate": "END"
        })
    );
}

#[tokio::test]
async fn nvidia_nim_ranking_model_posts_at_the_ranking_route_and_refuses_top_n() {
    let rig = ServiceRig::new(
        "nvidia_nim",
        "/v1",
        "ranking/nvidia/llama-3.2-nv-rerankqa-1b-v2",
    )
    .await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    let error = rig
        .adapter
        .rerank(call(request(json!({"top_n": 1})), &view, &rig.creds, &span))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert!(rig.server.requests().is_empty());
    rig.server.queue(Reply::json(
        200,
        &json!({"rankings": [{"index": 0, "logit": 1.0}]}),
    ));
    rig.adapter
        .rerank(call(request(json!({})), &view, &rig.creds, &span))
        .await
        .unwrap();
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/ranking");
    assert_eq!(sent.json()["model"], "nvidia/llama-3.2-nv-rerankqa-1b-v2");
    assert!(sent.json().get("top_k").is_none());
}

#[tokio::test]
async fn nvidia_nim_rerank_refuses_what_its_wire_cannot_carry_before_sending() {
    let rig = ServiceRig::new("nvidia_nim", "/v1", NIM_MODEL).await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    for extra in [
        json!({"return_documents": true}),
        json!({"rank_fields": ["title"]}),
        json!({"max_chunks_per_doc": 2}),
        json!({"truncate": "START"}),
        json!({"top_k": 3}),
        json!({"documents": [{"image": "https://client.example/a.png"}]}),
        json!({"documents": [7]}),
    ] {
        let error = rig
            .adapter
            .rerank(call(request(extra.clone()), &view, &rig.creds, &span))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{extra}"
        );
    }
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn nvidia_nim_rerank_refuses_a_model_that_would_change_the_path_before_sending() {
    let span = tracing::Span::none();
    for model in ["../v2/admin", "a//b", "ranking/../x", "a b"] {
        let rig = ServiceRig::new("nvidia_nim", "/v1", model).await;
        let view = rig.target.view();
        let error = rig
            .adapter
            .rerank(call(request(json!({})), &view, &rig.creds, &span))
            .await
            .unwrap_err();
        assert!(!error.sent, "{model}");
        assert!(rig.server.requests().is_empty(), "{model}");
    }
}

#[tokio::test]
async fn nvidia_nim_rerank_is_bounded_at_the_stated_zero_query_price_and_an_unpriced_model_is_refused()
 {
    let bound_of = |rig: &ServiceRig| {
        let request: rerank::Request =
            serde_json::from_value(json!({"model": "g", "query": "q", "documents": ["a"]}))
                .unwrap();
        rig.adapter.bound(
            &rig.target.view(),
            &frozen(FrozenBody::Media(MediaBody::Rerank(request))),
            &price(),
        )
    };
    let priced = ServiceRig::new("nvidia_nim", "/v1", NIM_MODEL).await;
    assert_eq!(bound_of(&priced).unwrap().amount.amount(), Decimal::ZERO);
    let unpriced = ServiceRig::new("nvidia_nim", "/v1", "nvidia/unlisted-reranker").await;
    assert_eq!(
        bound_of(&unpriced).err(),
        Some(Unboundable {
            unit: "cost",
            reason: "price_missing"
        })
    );
}
