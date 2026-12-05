//! The Gemini API's native model listing (design §8.4.2.4), per the reference
//! `litellm/llms/gemini/common_utils.py` (`GeminiModelInfo.get_models`) and the `models.list`
//! field list (https://ai.google.dev/api/models#method:-models.list: `models[].name`,
//! `nextPageToken`), doc example, not recorded; served by the parent module's `Upstream`.

use litellm_infra_providers_google::listing::{MAX_PAGES, listed};
use litellm_ports::provider::ModelListingProvider;

use super::*;

fn page(names: &[&str], next: Option<&str>) -> Value {
    let models: Vec<Value> = names
        .iter()
        .map(|name| json!({"name": name, "displayName": name}))
        .collect();
    match next {
        Some(token) => json!({"models": models, "nextPageToken": token}),
        None => json!({"models": models}),
    }
}

#[tokio::test]
async fn gemini_lists_every_page_with_the_api_key_and_strips_the_models_prefix() {
    let routes = vec![
        Route {
            method: "GET",
            path: "/v1beta/models".to_owned(),
            query: Some("pageToken=tok%2B2"),
            reply: Reply::json(200, &page(&["models/gemini-2.5-pro"], None)),
        },
        Route {
            method: "GET",
            path: "/v1beta/models".to_owned(),
            query: Some("pageSize=1000"),
            reply: Reply::json(200, &page(&["models/gemini-2.5-flash"], Some("tok+2"))),
        },
    ];
    let upstream = Upstream::routed(routes).await;
    let target = Target::gemini(&upstream.base());
    let (view, creds) = (target.view(), api_key());
    let ports = GeminiAdapter::new(deps()).ports();
    let lister = ports.models.expect("the gemini adapter lists models");
    let models = lister.list_models(&view, &creds).await.unwrap();
    let ids: Vec<&str> = models.iter().map(|model| model.id.as_str()).collect();
    assert_eq!(ids, ["gemini-2.5-flash", "gemini-2.5-pro"]);
    let seen = upstream.seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].query.as_deref(), Some("pageSize=1000"));
    assert_eq!(
        seen[1].query.as_deref(),
        Some("pageSize=1000&pageToken=tok%2B2"),
        "the token is sent back encoded"
    );
    for request in &seen {
        assert_eq!(
            request
                .headers
                .get("x-goog-api-key")
                .map(|value| value.to_str().unwrap()),
            Some(API_KEY)
        );
    }
}

#[tokio::test]
async fn gemini_listing_stops_at_the_page_limit_when_the_upstream_keeps_paging() {
    let reply = page(&["models/gemini-2.5-flash"], Some("again"));
    let upstream = Upstream::start(Reply::json(200, &reply)).await;
    let target = Target::gemini(&upstream.base());
    let (view, creds) = (target.view(), api_key());
    let models = GeminiAdapter::new(deps())
        .list_models(&view, &creds)
        .await
        .unwrap();
    assert_eq!(models.len(), MAX_PAGES);
    assert_eq!(upstream.requests(), MAX_PAGES);
}

#[tokio::test]
async fn a_failed_gemini_listing_is_the_upstream_failure() {
    let upstream = Upstream::start(Reply::json(
        403,
        &json!({"error": {"code": 403, "status": "PERMISSION_DENIED"}}),
    ))
    .await;
    let target = Target::gemini(&upstream.base());
    let (view, creds) = (target.view(), api_key());
    let error = GeminiAdapter::new(deps())
        .list_models(&view, &creds)
        .await
        .unwrap_err();
    assert_eq!(error.status, Some(403));
    assert!(error.sent);
}

#[test]
fn a_listed_name_outside_models_or_an_oversized_token_is_unreadable() {
    for body in [
        page(&["tunedModels/mine"], None),
        page(&["models/"], None),
        page(&["models/gemini-2.5-flash"], Some(&"t".repeat(1025))),
        json!({"models": [{"displayName": "no name"}]}),
    ] {
        let error = listed(body.to_string().as_bytes()).unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{body}"
        );
    }
    let (models, token) = listed(page(&[], Some("")).to_string().as_bytes()).unwrap();
    assert!(models.is_empty());
    assert_eq!(token, None, "an empty token ends the listing");
}

#[test]
fn vertex_ai_declares_no_model_listing() {
    assert!(VertexAdapter::new(deps()).ports().models.is_none());
}
