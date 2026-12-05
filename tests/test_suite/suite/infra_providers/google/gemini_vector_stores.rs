//! Gemini File Search stores as vector stores (ruling 44): the `fileSearchStores` create, the
//! `generateContent` search with the `file_search` tool and the results the reference
//! `litellm/llms/gemini/vector_stores/transformation.py` reads from the grounding metadata. Doc
//! example (https://ai.google.dev/gemini-api/docs/file-search), not recorded; served by the parent
//! module's `Upstream`. Live acceptance is debt in `docs/superpowers/live-acceptance-register.md`.

use litellm_infra_providers_google::gemini_vector_stores::{search_results, store_id};
use litellm_ports::provider::{DeleteOutcome, ProviderResourceRef, VectorStoresProvider};
use litellm_protocol::vector_stores;

use super::*;

const STORE: &str = "fileSearchStores/my-store-123";

fn search_request(fields: Value) -> vector_stores::SearchRequest {
    let mut body = json!({"query": "what is the refund policy"});
    for (name, value) in fields.as_object().unwrap() {
        body[name] = value.clone();
    }
    serde_json::from_value(body).unwrap()
}

/// A File Search answer with two chunks and two supports, one repeating a chunk. Doc example.
fn grounded() -> Value {
    json!({
        "candidates": [{
            "content": {"parts": [{"text": "Refunds take 30 days."}]},
            "groundingMetadata": {
                "groundingChunks": [
                    {"retrievedContext": {"text": "Refunds within 30 days.", "uri": "doc-1", "title": "policy.pdf"}},
                    {"retrievedContext": {"text": "Contact support."}},
                    {"web": {"uri": "https://example.com"}}
                ],
                "groundingSupports": [
                    {"segment": {"text": "Refunds within 30 days."}, "groundingChunkIndices": [0], "confidenceScores": [0.9]},
                    {"segment": {"text": "Within a month."}, "groundingChunkIndices": [0, 1], "confidenceScores": [0.7, 0.2]}
                ]
            }
        }],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5}
    })
}

#[tokio::test]
async fn creating_a_store_posts_its_display_name_and_keeps_the_resource_name_as_reference() {
    let answer =
        json!({"name": STORE, "displayName": "docs", "createTime": "2026-12-05T00:00:00Z"});
    let upstream = Upstream::start(Reply::json(200, &answer)).await;
    let target = Target::gemini(&upstream.base());
    let (view, span, creds) = (target.view(), tracing::Span::none(), api_key());
    let request: vector_stores::CreateRequest =
        serde_json::from_value(json!({"name": "docs"})).unwrap();
    let created = GeminiAdapter::new(deps())
        .create_on(call(request, &view, &creds, &span))
        .await
        .unwrap();
    assert_eq!(created.reference.expose(), STORE);
    assert_eq!(created.view.name.as_deref(), Some("docs"));
    let seen = upstream.only_request();
    assert_eq!(
        (seen.method.as_str(), seen.path.as_str()),
        ("POST", "/v1beta/fileSearchStores")
    );
    assert_eq!(seen.headers["x-goog-api-key"], API_KEY);
    assert_eq!(seen.body, json!({"displayName": "docs"}));
}

#[tokio::test]
async fn a_create_that_asks_for_an_ingest_or_answers_an_unaddressable_name_fails() {
    let upstream =
        Upstream::start(Reply::json(200, &json!({"name": "fileSearchStores/../x"}))).await;
    let target = Target::gemini(&upstream.base());
    let (view, span, creds) = (target.view(), tracing::Span::none(), api_key());
    let adapter = GeminiAdapter::new(deps());
    for fields in [
        json!({"file_ids": ["file-1"]}),
        json!({"chunking_strategy": {"type": "auto"}}),
        json!({"expires_after": {"anchor": "last_active_at", "days": 1}}),
        json!({"region": "eu"}),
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
}

#[tokio::test]
async fn a_search_asks_the_deployment_model_with_the_file_search_tool_and_reads_the_grounding() {
    let upstream = Upstream::start(Reply::json(200, &grounded())).await;
    let target = Target::gemini(&upstream.base());
    let (view, span, creds) = (target.view(), tracing::Span::none(), api_key());
    let (response, usage) = GeminiAdapter::new(deps())
        .search_on(
            &ProviderResourceRef::new(STORE),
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
    assert_eq!(
        seen.path,
        format!("/v1beta/models/{GEMINI_MODEL}:generateContent")
    );
    assert_eq!(
        seen.body,
        json!({
            "contents": [{"parts": [{"text": "what is the refund policy"}]}],
            "tools": [{"file_search": {"file_search_store_names": [STORE]}}]
        })
    );
    let data = serde_json::to_value(&response.data).unwrap();
    assert_eq!(
        data,
        json!([
            {"file_id": "doc-1", "filename": "policy.pdf",
             "attributes": {"uri": "doc-1", "title": "policy.pdf"},
             "content": [{"type": "text", "text": "Refunds within 30 days."}]},
            {"file_id": null, "attributes": {"uri": "", "title": ""},
             "content": [{"type": "text", "text": "Contact support."}]},
            {"file_id": null, "score": 0.7, "attributes": {"grounding_chunk_indices": [0, 1]},
             "content": [{"type": "text", "text": "Within a month."}]}
        ])
    );
    assert_eq!(
        response.search_query,
        Some(json!("what is the refund policy"))
    );
    assert_eq!(
        (usage.requests, usage.usage_source),
        (1, UsageSource::Estimated),
        "the gateway settles the search on its per-query price"
    );
}

#[test]
fn search_results_stop_at_the_number_asked_for() {
    let results = search_results(grounded().to_string().as_bytes(), 1).unwrap();
    assert_eq!(results.len(), 1);
    assert!(search_results(b"not json", 10).is_err());
}

#[tokio::test]
async fn a_search_refuses_filters_extra_fields_and_caps_before_sending() {
    let upstream = Upstream::start(Reply::json(200, &grounded())).await;
    let target = Target::gemini(&upstream.base());
    let (view, span, creds) = (target.view(), tracing::Span::none(), api_key());
    let adapter = GeminiAdapter::new(deps());
    for fields in [
        json!({"filters": {"type": "eq", "key": "lang", "value": "en"}}),
        json!({"ranking_options": {"ranker": "auto"}}),
        json!({"rewrite_query": true}),
        json!({"max_num_results": 51}),
        json!({"max_num_results": 0}),
        json!({"query": ""}),
        json!({"model": "gemini-2.5-pro"}),
    ] {
        let error = adapter
            .search_on(
                &ProviderResourceRef::new(STORE),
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
            &ProviderResourceRef::new("corpora/other"),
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
async fn deleting_a_store_deletes_it_upstream_and_a_missing_one_is_already_gone() {
    let routes = vec![Route {
        method: "DELETE",
        path: format!("/v1beta/{STORE}"),
        query: None,
        reply: Reply::json(200, &json!({})),
    }];
    let upstream = Upstream::routed(routes).await;
    let target = Target::gemini(&upstream.base());
    let (view, creds) = (target.view(), api_key());
    let adapter = GeminiAdapter::new(deps());
    assert_eq!(
        adapter
            .delete_on(&view, &creds, &ProviderResourceRef::new(STORE))
            .await
            .unwrap(),
        DeleteOutcome::Deleted
    );
    assert_eq!(
        adapter
            .delete_on(
                &view,
                &creds,
                &ProviderResourceRef::new("fileSearchStores/gone")
            )
            .await
            .unwrap(),
        DeleteOutcome::AlreadyGone
    );
    let view_of = adapter
        .get_on(&view, &creds, &ProviderResourceRef::new(STORE))
        .await
        .unwrap();
    assert_eq!(view_of.id, STORE);
    assert_eq!(upstream.requests(), 2, "a view is the gateway's own");
}

#[test]
fn only_a_plain_file_search_store_name_is_addressable() {
    assert_eq!(store_id(STORE), Some("my-store-123"));
    for name in [
        "fileSearchStores/",
        "fileSearchStores/a/b",
        "fileSearchStores/..",
        "fileSearchStores/a.b",
        "corpora/abc",
        "abc",
    ] {
        assert_eq!(store_id(name), None, "{name}");
    }
}
