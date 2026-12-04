//! The deepseek search service the shipped spec adds (plan P5 Task 19c, design §7.4.2, §8.23.9).
//! Each call is checked against the spec the gateway ships. The wire comes from
//! https://api-docs.deepseek.com/guides/search, checked 2026-11-11, doc example, not recorded.

use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_infra_providers_compat::BUILTIN_SPECS;
use litellm_infra_providers_compat::adapter::CompatAdapter;
use litellm_ports::provider::ResolvedCredentials;
use litellm_ports::search::SearchProvider;
use litellm_protocol::search;
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::p5_services::adapter;
use super::wire::{SECRET, Target, call};

struct Rig {
    server: RecordingServer,
    target: Target,
    adapter: CompatAdapter,
    creds: ResolvedCredentials,
}

impl Rig {
    async fn new() -> Rig {
        let server = RecordingServer::start().await.unwrap();
        let base = server.base_url();
        let text = BUILTIN_SPECS
            .iter()
            .find(|(spec, _)| *spec == "deepseek")
            .map(|(_, text)| *text)
            .unwrap();
        let adapter = adapter(text);
        let creds = adapter
            .credentials_for(None, &SecretValue::new(SECRET))
            .unwrap();
        Rig {
            target: Target::new("deepseek", &base, "deepseek-search"),
            server,
            adapter,
            creds,
        }
    }

    async fn search(
        &self,
        request: Value,
    ) -> Result<(search::Response, Usage), litellm_ports::provider::UpstreamError> {
        let span = tracing::Span::none();
        let view = self.target.view();
        let request: search::Request = serde_json::from_value(request).unwrap();
        self.adapter
            .search(call(request, &view, &self.creds, &span))
            .await
    }
}

fn queries(usage: &Usage) -> Option<Decimal> {
    usage
        .service
        .get(&ServiceUnit::SearchQueries { tier: None })
        .map(|quantity| quantity.value())
}

fn hit(url: &str) -> Value {
    json!({
        "rerank_score": 2.5, "title": "t", "url": url, "snippet": "s", "summary": "m",
        "content": "", "site_name": null, "site_icon": null, "date": null, "authority": 3
    })
}

#[tokio::test]
async fn deepseek_search_counts_queries_not_results() {
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(
        200,
        &json!({"results": [hit("https://a.test"), hit("https://b.test"), hit("https://c.test")]}),
    ));
    let (response, usage) = rig
        .search(json!({"query": "rust", "max_results": 5}))
        .await
        .unwrap();
    assert_eq!(queries(&usage), Some(Decimal::ONE));
    let results: Vec<Value> = serde_json::from_str(response.results.get()).unwrap();
    assert_eq!(results.len(), 3);
    assert_eq!(results[1]["url"], "https://b.test");
}

#[tokio::test]
async fn deepseek_search_request_matches_declared_service() {
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(
        200,
        &json!({"results": [hit("https://a.test")]}),
    ));
    rig.search(json!({
        "query": "rust site:docs.rs", "max_results": 5, "ori_question": "how to rust",
        "need_content": true
    }))
    .await
    .unwrap();
    let sent = &rig.server.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/v1/tools/search")
    );
    assert_eq!(
        sent.header("authorization"),
        Some(&*format!("Bearer {SECRET}"))
    );
    assert_eq!(
        sent.json(),
        json!({
            "query": "rust site:docs.rs", "count": 5, "ori_question": "how to rust",
            "need_content": true
        })
    );
}

#[tokio::test]
async fn deepseek_search_refuses_what_its_wire_cannot_carry_before_sending() {
    let rig = Rig::new().await;
    for extra in [
        json!({"query": ["a", "b"]}),
        json!({"max_tokens": 100}),
        json!({"max_tokens_per_page": 100}),
        json!({"country": "US"}),
        json!({"search_domain_filter": ["docs.rs"]}),
        json!({"search_recency_filter": "week"}),
        json!({"localization": "203.0.113.9"}),
    ] {
        let mut body = json!({"query": "rust"});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let error = rig.search(body).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false)
        );
    }
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn deepseek_search_without_results_is_not_billed() {
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(200, &json!({"results": []})));
    let (_, usage) = rig.search(json!({"query": "zzzz"})).await.unwrap();
    assert_eq!(queries(&usage), Some(Decimal::ZERO));
}

#[tokio::test]
async fn deepseek_search_with_unreadable_results_settles_at_the_requested_query() {
    let rig = Rig::new().await;
    rig.server
        .queue(Reply::json(200, &json!({"results": {"unexpected": true}})));
    let (_, usage) = rig.search(json!({"query": "rust"})).await.unwrap();
    assert_eq!(queries(&usage), Some(Decimal::ONE));
}

#[tokio::test]
async fn deepseek_search_error_status_and_malformed_body_are_failures() {
    let rig = Rig::new().await;
    rig.server
        .queue(Reply::json(402, &json!({"error": {"message": "balance"}})));
    let error = rig.search(json!({"query": "rust"})).await.unwrap_err();
    assert_eq!(error.status, Some(402));
    rig.server.queue(Reply::json(200, &json!({"nothing": 1})));
    assert!(rig.search(json!({"query": "rust"})).await.is_err());
}

#[test]
fn the_deepseek_spec_exposes_the_search_port() {
    let text = BUILTIN_SPECS
        .iter()
        .find(|(spec, _)| *spec == "deepseek")
        .map(|(_, text)| *text)
        .unwrap();
    assert!(adapter(text).ports().families.search.is_some());
}

struct Case {
    id: &'static str,
    path: &'static str,
    header: &'static str,
    key_prefix: &'static str,
    query: &'static str,
    count: &'static str,
    cap: u32,
    list_query: bool,
    answer: Value,
    results_len: usize,
    expensive: Vec<Value>,
}

fn cases() -> Vec<Case> {
    let row = || json!({"title": "t", "url": "https://a.test"});
    vec![
        Case {
            id: "tavily",
            path: "/search",
            header: "authorization",
            key_prefix: "Bearer ",
            query: "query",
            count: "max_results",
            cap: 20,
            list_query: false,
            answer: json!({"request_id": "r1", "results": [row(), row()]}),
            results_len: 2,
            expensive: vec![
                json!({"search_depth": "advanced"}),
                json!({"include_raw_content": true}),
                json!({"include_answer": true}),
            ],
        },
        Case {
            id: "exa_ai",
            path: "/search",
            header: "authorization",
            key_prefix: "Bearer ",
            query: "query",
            count: "numResults",
            cap: 10,
            list_query: false,
            answer: json!({"requestId": "r1", "results": [row()]}),
            results_len: 1,
            expensive: vec![json!({"type": "deep"}), json!({"contents": {"text": true}})],
        },
        Case {
            id: "firecrawl",
            path: "/v2/search",
            header: "authorization",
            key_prefix: "Bearer ",
            query: "query",
            count: "limit",
            cap: 10,
            list_query: false,
            answer: json!({"success": true, "id": "r1", "data": {"web": [row()]}, "creditsUsed": 2}),
            results_len: 1,
            expensive: vec![
                json!({"sources": ["images", "news"]}),
                json!({"scrapeOptions": {"formats": ["markdown"]}}),
                json!({"categories": ["github"]}),
            ],
        },
        Case {
            id: "linkup",
            path: "/v1/search",
            header: "authorization",
            key_prefix: "Bearer ",
            query: "q",
            count: "maxResults",
            cap: 10,
            list_query: false,
            answer: json!({"results": [row()]}),
            results_len: 1,
            expensive: vec![
                json!({"depth": "deep"}),
                json!({"outputType": "sourcedAnswer"}),
            ],
        },
        Case {
            id: "parallel_ai",
            path: "/v1/search",
            header: "x-api-key",
            key_prefix: "",
            query: "search_queries",
            count: "advanced_settings",
            cap: 10,
            list_query: true,
            answer: json!({"search_id": "s1", "results": [row()], "usage": [{"name": "sku_search", "count": 1}]}),
            results_len: 1,
            expensive: vec![
                json!({"mode": "advanced"}),
                json!({"max_chars_total": 100000}),
            ],
        },
        Case {
            id: "you_com",
            path: "/v1/search",
            header: "x-api-key",
            key_prefix: "",
            query: "query",
            count: "count",
            cap: 10,
            list_query: false,
            answer: json!({"results": {"web": [row()]}, "metadata": {"search_uuid": "u1"}}),
            results_len: 1,
            expensive: vec![json!({"extraction": {"extraction_mode": "full_page"}})],
        },
        Case {
            id: "fastcrw",
            path: "/v1/search",
            header: "authorization",
            key_prefix: "Bearer ",
            query: "query",
            count: "limit",
            cap: 5,
            list_query: false,
            answer: json!({"success": true, "data": [row(), row(), row()]}),
            results_len: 3,
            expensive: vec![json!({"sources": ["news", "images"]})],
        },
        Case {
            id: "serper",
            path: "/search",
            header: "x-api-key",
            key_prefix: "",
            query: "q",
            count: "num",
            cap: 10,
            list_query: false,
            answer: json!({"organic": [row(), row(), row()]}),
            results_len: 3,
            expensive: vec![json!({"num": 100}), json!({"type": "images"})],
        },
        Case {
            id: "nimble",
            path: "/search",
            header: "authorization",
            key_prefix: "Bearer ",
            query: "query",
            count: "max_results",
            cap: 10,
            list_query: false,
            answer: json!({"results": [row()]}),
            results_len: 1,
            expensive: vec![json!({"search_depth": "deep"})],
        },
    ]
}

fn count_of(body: &Value, field: &str) -> Value {
    match field {
        "advanced_settings" => body["advanced_settings"]["max_results"].clone(),
        other => body[other].clone(),
    }
}

async fn rig_for(id: &str) -> Rig {
    let server = RecordingServer::start().await.unwrap();
    let base = server.base_url();
    let text = BUILTIN_SPECS
        .iter()
        .find(|(spec, _)| *spec == id)
        .map(|(_, text)| *text)
        .unwrap();
    let adapter = adapter(text);
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    Rig {
        target: Target::new(id, &base, "search"),
        server,
        adapter,
        creds,
    }
}

#[tokio::test]
async fn the_post_search_providers_send_the_query_and_count_under_their_documented_names() {
    for case in cases() {
        let rig = rig_for(case.id).await;
        rig.server.queue(Reply::json(200, &case.answer));
        let (response, usage) = rig
            .search(json!({"query": "rust", "max_results": 4}))
            .await
            .unwrap();
        assert_eq!(queries(&usage), Some(Decimal::ONE), "{}", case.id);
        let sent = &rig.server.requests()[0];
        assert_eq!(sent.method, "POST", "{}", case.id);
        assert_eq!(sent.path, case.path, "{}", case.id);
        assert_eq!(
            sent.header(case.header),
            Some(format!("{}{SECRET}", case.key_prefix).as_str()),
            "{}",
            case.id
        );
        let body = sent.json();
        let expected_query = if case.list_query {
            json!(["rust"])
        } else {
            json!("rust")
        };
        assert_eq!(body[case.query], expected_query, "{}", case.id);
        assert_eq!(count_of(&body, case.count), json!(4), "{}", case.id);
        let results = serde_json::from_str::<Value>(response.results.get()).unwrap();
        let length = match &results {
            Value::Array(items) => items.len(),
            Value::Object(map) => map
                .values()
                .next()
                .and_then(Value::as_array)
                .map_or(0, Vec::len),
            _ => 0,
        };
        assert_eq!(length, case.results_len, "{}", case.id);
    }
}

#[tokio::test]
async fn the_post_search_providers_refuse_a_field_their_table_does_not_name() {
    for case in cases() {
        for extra in [
            json!({"query": "q", "country": "us"}),
            json!({"query": "q", "search_domain_filter": ["a.test"]}),
            json!({"query": "q", "max_tokens": 5}),
            json!({"query": "q", "not_a_field": 1}),
            json!({"query": ["a", "b"]}),
        ] {
            let rig = rig_for(case.id).await;
            let error = rig.search(extra.clone()).await.unwrap_err();
            assert_eq!(
                (error.class, error.sent),
                (UpstreamErrorClass::BadRequest, false),
                "{} {extra}",
                case.id
            );
            assert!(rig.server.requests().is_empty(), "{} {extra}", case.id);
        }
    }
}

#[tokio::test]
async fn a_request_for_a_dearer_tier_or_more_results_than_the_flat_price_covers_is_refused() {
    for case in cases() {
        for extra in &case.expensive {
            let rig = rig_for(case.id).await;
            let mut request = json!({"query": "q"});
            request
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let error = rig.search(request).await.unwrap_err();
            assert_eq!(
                (error.class, error.sent),
                (UpstreamErrorClass::BadRequest, false),
                "{} {extra}",
                case.id
            );
            assert!(rig.server.requests().is_empty(), "{} {extra}", case.id);
        }
        let rig = rig_for(case.id).await;
        let error = rig
            .search(json!({"query": "q", "max_results": case.cap + 1}))
            .await
            .unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::BadRequest, "{}", case.id);
        assert!(rig.server.requests().is_empty(), "{}", case.id);
        rig.server.queue(Reply::json(200, &case.answer));
        rig.search(json!({"query": "q", "max_results": case.cap}))
            .await
            .unwrap();
        assert_eq!(
            count_of(&rig.server.requests()[0].json(), case.count),
            json!(case.cap),
            "{}",
            case.id
        );
    }
}

#[tokio::test]
async fn the_cheapest_tier_is_pinned_on_the_wire() {
    for (id, field, value) in [
        ("tavily", "search_depth", "basic"),
        ("linkup", "depth", "standard"),
    ] {
        let rig = rig_for(id).await;
        rig.server
            .queue(Reply::json(200, &json!({"results": [], "request_id": "r"})));
        rig.search(json!({"query": "q"})).await.unwrap();
        assert_eq!(rig.server.requests()[0].json()[field], json!(value), "{id}");
    }
    let rig = rig_for("linkup").await;
    rig.server.queue(Reply::json(200, &json!({"results": []})));
    rig.search(json!({"query": "q"})).await.unwrap();
    assert_eq!(
        rig.server.requests()[0].json()["outputType"],
        json!("searchResults")
    );
}

#[tokio::test]
async fn a_search_answer_without_the_results_is_a_failure_after_the_send() {
    for case in cases() {
        let rig = rig_for(case.id).await;
        rig.server
            .queue(Reply::json(200, &json!({"unexpected": true})));
        let error = rig.search(json!({"query": "q"})).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{}",
            case.id
        );
    }
}

#[tokio::test]
async fn parallel_ai_sends_one_query_as_a_list_of_one_and_pins_the_cheap_mode() {
    let rig = rig_for("parallel_ai").await;
    rig.server
        .queue(Reply::json(200, &json!({"search_id": "s", "results": []})));
    rig.search(json!({"query": "a", "objective": "find x"}))
        .await
        .unwrap();
    let body = rig.server.requests()[0].json();
    assert_eq!(body["search_queries"], json!(["a"]));
    assert_eq!(
        (&body["mode"], &body["objective"]),
        (&json!("fast"), &json!("find x"))
    );
}

#[tokio::test]
async fn an_empty_list_a_blank_string_or_a_blank_entry_never_reaches_a_vendor() {
    for id in cases().iter().map(|case| case.id).chain(["deepseek"]) {
        for query in [
            json!([]),
            json!(""),
            json!("   "),
            json!(["a", ""]),
            json!([" "]),
        ] {
            let rig = if id == "deepseek" {
                Rig::new().await
            } else {
                rig_for(id).await
            };
            let error = rig.search(json!({"query": query})).await.unwrap_err();
            assert_eq!(
                (error.class, error.sent),
                (UpstreamErrorClass::BadRequest, false),
                "{id} {query}"
            );
            assert!(rig.server.requests().is_empty(), "{id} {query}");
        }
    }
}

struct GetCase {
    id: &'static str,
    path: &'static str,
    header: &'static str,
    key_prefix: &'static str,
    query: &'static str,
    count: Option<(&'static str, u32)>,
    fixed: Vec<(&'static str, &'static str)>,
    answer: Value,
    results_len: usize,
    expensive: Vec<Value>,
}

fn get_cases() -> Vec<GetCase> {
    let row = || json!({"title": "t", "url": "https://a.test"});
    vec![
        GetCase {
            id: "brave",
            path: "/res/v1/web/search",
            header: "x-subscription-token",
            key_prefix: "",
            query: "q",
            count: Some(("count", 20)),
            fixed: vec![],
            answer: json!({"web": {"results": [row(), row()]}, "news": {"results": [row()]}}),
            results_len: 2,
            expensive: vec![json!({"summary": true}), json!({"result_filter": "news"})],
        },
        GetCase {
            id: "searchapi",
            path: "/api/v1/search",
            header: "authorization",
            key_prefix: "Bearer ",
            query: "q",
            count: Some(("num", 10)),
            fixed: vec![("engine", "google")],
            answer: json!({"organic_results": [row(), row(), row()]}),
            results_len: 3,
            expensive: vec![json!({"engine": "google_maps"}), json!({"api_key": "x"})],
        },
        GetCase {
            id: "searxng",
            path: "/search",
            header: "authorization",
            key_prefix: "Bearer ",
            query: "q",
            count: None,
            fixed: vec![("format", "json")],
            answer: json!({"results": [row()]}),
            results_len: 1,
            expensive: vec![json!({"format": "rss"})],
        },
        GetCase {
            id: "tinyfish",
            path: "/",
            header: "x-api-key",
            key_prefix: "",
            query: "query",
            count: None,
            fixed: vec![],
            answer: json!({"results": [row(), row()]}),
            results_len: 2,
            expensive: vec![json!({"page_size": 100})],
        },
        GetCase {
            id: "apiserpent",
            path: "/api/search/quick",
            header: "x-api-key",
            key_prefix: "",
            query: "q",
            count: Some(("num", 10)),
            fixed: vec![("engine", "google"), ("format", "full")],
            answer: json!({"results": {"organic": [row(), row()]}}),
            results_len: 2,
            expensive: vec![json!({"pages": 10}), json!({"deep": true})],
        },
    ]
}

fn pairs(query: Option<&str>) -> std::collections::BTreeMap<String, String> {
    url::form_urlencoded::parse(query.unwrap_or_default().as_bytes())
        .into_owned()
        .collect()
}

#[tokio::test]
async fn the_get_search_providers_send_their_fields_as_a_query_string_and_the_key_in_a_header() {
    for case in get_cases() {
        let rig = rig_for(case.id).await;
        rig.server.queue(Reply::json(200, &case.answer));
        let mut request = json!({"query": "rust a&b=c"});
        if case.count.is_some() {
            request["max_results"] = json!(4);
        }
        let (response, usage) = rig.search(request).await.unwrap();
        assert_eq!(queries(&usage), Some(Decimal::ONE), "{}", case.id);
        let sent = &rig.server.requests()[0];
        assert_eq!(sent.method, "GET", "{}", case.id);
        assert_eq!(sent.path, case.path, "{}", case.id);
        assert!(sent.body.is_empty(), "{}", case.id);
        assert_eq!(
            sent.header(case.header),
            Some(format!("{}{SECRET}", case.key_prefix).as_str()),
            "{}",
            case.id
        );
        let mut expected: std::collections::BTreeMap<String, String> = case
            .fixed
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect();
        expected.insert(case.query.to_owned(), "rust a&b=c".to_owned());
        if let Some((name, _)) = case.count {
            expected.insert(name.to_owned(), "4".to_owned());
        }
        assert_eq!(pairs(sent.query.as_deref()), expected, "{}", case.id);
        assert!(
            !sent.query.as_deref().unwrap_or_default().contains(SECRET),
            "{}",
            case.id
        );
        let results = serde_json::from_str::<Value>(response.results.get()).unwrap();
        assert_eq!(
            results.as_array().map(Vec::len),
            Some(case.results_len),
            "{}",
            case.id
        );
    }
}

#[tokio::test]
async fn the_get_search_providers_refuse_what_their_table_does_not_name_before_sending() {
    for case in get_cases() {
        let mut refused = vec![
            json!({"query": "q", "country": "us"}),
            json!({"query": "q", "search_domain_filter": ["a.test"]}),
            json!({"query": "q", "not_a_field": 1}),
            json!({"query": "q", "nested": {"a": 1}}),
            json!({"query": ["a", "b"]}),
        ];
        refused.extend(case.expensive.iter().map(|extra| {
            let mut request = json!({"query": "q"});
            request
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            request
        }));
        match case.count {
            Some((_, cap)) => refused.push(json!({"query": "q", "max_results": cap + 1})),
            None => refused.extend([
                json!({"query": "q", "max_results": 0}),
                json!({"query": "q", "max_results": 1}),
            ]),
        }
        for request in refused {
            let rig = rig_for(case.id).await;
            let error = rig.search(request.clone()).await.unwrap_err();
            assert_eq!(
                (error.class, error.sent),
                (UpstreamErrorClass::BadRequest, false),
                "{} {request}",
                case.id
            );
            assert!(rig.server.requests().is_empty(), "{} {request}", case.id);
        }
    }
}

#[tokio::test]
async fn a_get_search_answer_without_the_results_is_a_failure_after_the_send() {
    for case in get_cases() {
        let rig = rig_for(case.id).await;
        rig.server
            .queue(Reply::json(200, &json!({"unexpected": true})));
        let error = rig.search(json!({"query": "q"})).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{}",
            case.id
        );
    }
}

#[tokio::test]
async fn a_get_search_runs_without_a_key_only_where_the_spec_makes_it_optional() {
    for case in get_cases() {
        let rig = rig_for(case.id).await;
        rig.server.queue(Reply::json(200, &case.answer));
        let span = tracing::Span::none();
        let view = rig.target.view();
        let request: search::Request = serde_json::from_value(json!({"query": "rust"})).unwrap();
        let result = rig
            .adapter
            .search(call(request, &view, &ResolvedCredentials::None, &span))
            .await;
        assert_eq!(result.is_ok(), case.id == "searxng", "{}", case.id);
        if case.id == "searxng" {
            assert!(rig.server.requests()[0].header("authorization").is_none());
        }
    }
}

fn dataforseo_answer(items: Value) -> Value {
    json!({
        "status_code": 20000,
        "tasks": [{"status_code": 20000, "result": [{"items": items}]}]
    })
}

#[tokio::test]
async fn dataforseo_sends_one_task_with_defaults_and_keeps_the_organic_items_only() {
    let rig = rig_for("dataforseo").await;
    rig.server.queue(Reply::json(
        200,
        &dataforseo_answer(json!([
            {"type": "organic", "title": "a", "url": "https://a.test", "description": "d"},
            {"type": "people_also_ask", "items": []},
            {"type": "organic", "title": "b", "url": "https://b.test", "description": "e"}
        ])),
    ));
    let (response, usage) = rig
        .search(json!({"query": "rust", "max_results": 4, "device": "mobile"}))
        .await
        .unwrap();
    assert_eq!(queries(&usage), Some(Decimal::ONE));
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.method, "POST");
    assert_eq!(sent.path, "/v3/serp/google/organic/live/advanced");
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Basic {SECRET}").as_str())
    );
    assert_eq!(
        sent.json(),
        json!([{
            "keyword": "rust", "depth": 4, "language_code": "en", "location_code": 2250,
            "device": "mobile"
        }])
    );
    let results = serde_json::from_str::<Vec<Value>>(response.results.get()).unwrap();
    let urls: Vec<&str> = results
        .iter()
        .map(|row| row["url"].as_str().unwrap())
        .collect();
    assert_eq!(urls, ["https://a.test", "https://b.test"]);

    rig.server
        .queue(Reply::json(200, &dataforseo_answer(json!([]))));
    rig.search(json!({"query": "q", "language_code": "de", "location_code": 2276}))
        .await
        .unwrap();
    let body = rig.server.requests()[1].json();
    assert_eq!(body[0]["language_code"], "de");
    assert_eq!(body[0]["location_code"], 2276);
}

#[tokio::test]
async fn dataforseo_refuses_what_moves_its_price_or_its_wire_cannot_carry_before_sending() {
    for request in [
        json!({"query": "q", "max_results": 11}),
        json!({"query": "q", "country": "us"}),
        json!({"query": "q", "search_domain_filter": ["a.test"]}),
        json!({"query": "q", "search_recency_filter": "day"}),
        json!({"query": "q", "max_tokens": 5}),
        json!({"query": "q", "domain": "a.test"}),
        json!({"query": "q", "language_code": 1}),
        json!({"query": "q", "location_code": "2250"}),
        json!({"query": "q", "device": 1}),
        json!({"query": ["a", "b"]}),
    ] {
        let rig = rig_for("dataforseo").await;
        let error = rig.search(request.clone()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{request}"
        );
        assert!(rig.server.requests().is_empty(), "{request}");
    }
}

#[tokio::test]
async fn dataforseo_fails_closed_on_every_body_status_but_the_success_code() {
    for answer in [
        json!({"status_code": 40101, "tasks": []}),
        json!({"status_code": 20000, "tasks": [{"status_code": 40501, "result": null}]}),
        json!({"status_code": 20000, "tasks": [{"status_code": 20100, "result": []}]}),
    ] {
        let rig = rig_for("dataforseo").await;
        rig.server.queue(Reply::json(200, &answer));
        let error = rig.search(json!({"query": "q"})).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{answer}"
        );
        assert!(error.provider_code.is_some(), "{answer}");
    }
    for answer in [
        json!({"status_code": 20000, "tasks": []}),
        json!({"status_code": 20000, "tasks": [
            {"status_code": 20000, "result": []}, {"status_code": 20000, "result": []}
        ]}),
        json!({"status_code": 20000, "tasks": [{"status_code": 20000, "result": null}]}),
        json!({"unexpected": true}),
    ] {
        let rig = rig_for("dataforseo").await;
        rig.server.queue(Reply::json(200, &answer));
        let error = rig.search(json!({"query": "q"})).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent, error.provider_code),
            (UpstreamErrorClass::Server, true, None),
            "{answer}"
        );
    }
}

#[tokio::test]
async fn google_pse_sends_the_key_the_engine_and_the_filters_as_a_get_query_string_and_maps_items()
{
    let rig = rig_for("google_pse").await;
    rig.server.queue(Reply::json(
        200,
        &json!({"kind": "customsearch#search", "items": [
            {"title": "A", "link": "https://a.test", "snippet": "first", "cacheId": "x"},
            {"title": "B", "link": "https://b.test"}
        ]}),
    ));
    let (response, usage) = rig
        .search(json!({
            "query": "rust a&b=c", "max_results": 4, "country": "de",
            "search_domain_filter": ["docs.rs"], "cx": "engine-1", "dateRestrict": "d3"
        }))
        .await
        .unwrap();
    assert_eq!(queries(&usage), Some(Decimal::ONE));
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.method, "GET");
    assert_eq!(sent.path, "/customsearch/v1");
    assert!(sent.body.is_empty());
    assert!(sent.header("authorization").is_none());
    let expected: std::collections::BTreeMap<String, String> = [
        ("q", "rust a&b=c"),
        ("num", "4"),
        ("gl", "DE"),
        ("siteSearch", "docs.rs"),
        ("siteSearchFilter", "i"),
        ("cx", "engine-1"),
        ("dateRestrict", "d3"),
        ("key", SECRET),
    ]
    .into_iter()
    .map(|(name, value)| (name.to_owned(), value.to_owned()))
    .collect();
    assert_eq!(pairs(sent.query.as_deref()), expected);
    let results: Vec<Value> = serde_json::from_str(response.results.get()).unwrap();
    assert_eq!(
        results,
        vec![
            json!({"title": "A", "url": "https://a.test", "snippet": "first", "date": null, "last_updated": null}),
            json!({"title": "B", "url": "https://b.test", "snippet": "", "date": null, "last_updated": null}),
        ]
    );
}

#[tokio::test]
async fn google_pse_answer_without_items_is_an_empty_result_list_that_still_bills_one_query() {
    let rig = rig_for("google_pse").await;
    rig.server.queue(Reply::json(
        200,
        &json!({"kind": "customsearch#search", "searchInformation": {"totalResults": "0"}}),
    ));
    let (response, usage) = rig
        .search(json!({"query": "q", "cx": "engine-1"}))
        .await
        .unwrap();
    assert_eq!(response.results.get(), "[]");
    assert_eq!(queries(&usage), Some(Decimal::ONE));
}

#[tokio::test]
async fn google_pse_refuses_what_its_wire_cannot_carry_before_sending() {
    for extra in [
        json!({"cx": null}),
        json!({"cx": ""}),
        json!({"cx": "e", "max_results": 11}),
        json!({"cx": "e", "max_results": 0}),
        json!({"cx": "e", "search_domain_filter": ["a.test", "b.test"]}),
        json!({"cx": "e", "search_recency_filter": "day"}),
        json!({"cx": "e", "max_tokens": 5}),
        json!({"cx": "e", "max_tokens_per_page": 5}),
        json!({"cx": "e", "country": "us", "gl": "us"}),
        json!({"cx": "e", "search_domain_filter": ["a.test"], "siteSearch": "b.test"}),
        json!({"cx": "e", "search_domain_filter": ["a.test"], "siteSearchFilter": "e"}),
        json!({"cx": "e", "key": "another-key"}),
        json!({"cx": "e", "q": "other"}),
        json!({"cx": "e", "num": 3}),
        json!({"cx": "e", "not_a_field": 1}),
        json!({"cx": "e", "nested": {"a": 1}}),
    ] {
        let mut request = json!({"query": "q"});
        request
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let rig = rig_for("google_pse").await;
        let error = rig.search(request.clone()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{request}"
        );
        assert!(rig.server.requests().is_empty(), "{request}");
    }
    for request in [
        json!({"query": "q"}),
        json!({"query": ["a", "b"], "cx": "e"}),
    ] {
        let rig = rig_for("google_pse").await;
        let error = rig.search(request.clone()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{request}"
        );
        assert!(rig.server.requests().is_empty(), "{request}");
    }
}

#[tokio::test]
async fn google_pse_call_without_a_key_is_refused_before_sending() {
    let rig = rig_for("google_pse").await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    let request: search::Request =
        serde_json::from_value(json!({"query": "q", "cx": "e"})).unwrap();
    let error = rig
        .adapter
        .search(call(request, &view, &ResolvedCredentials::None, &span))
        .await
        .unwrap_err();
    assert_eq!((error.class, error.sent), (UpstreamErrorClass::Auth, false));
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn google_pse_answer_that_is_not_a_result_list_fails_after_the_send() {
    for answer in [
        json!({"items": "none"}),
        json!({"items": ["not an object"]}),
        json!(["not an object"]),
    ] {
        let rig = rig_for("google_pse").await;
        rig.server.queue(Reply::json(200, &answer));
        let error = rig
            .search(json!({"query": "q", "cx": "e"}))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{answer}"
        );
    }
}

#[tokio::test]
async fn duckduckgo_sends_a_get_without_a_key_and_maps_the_abstract_and_every_topic() {
    let rig = rig_for("duckduckgo").await;
    let long = "x".repeat(60);
    rig.server.queue(Reply::json(
        200,
        &json!({
            "Heading": "Rust", "AbstractURL": "https://r.test", "AbstractText": "A language",
            "RelatedTopics": [
                {"FirstURL": "https://a.test", "Text": "Title - the snippet - more"},
                {"FirstURL": "https://b.test", "Text": long},
                {"FirstURL": "https://c.test", "Text": "short"},
                {"Name": "group", "Topics": [
                    {"FirstURL": "https://d.test", "Text": "D - nested"},
                    {"Text": "no link"}
                ]},
                {"Text": "no link either"}
            ]
        }),
    ));
    let (response, usage) = rig
        .search(json!({"query": "rust a&b=c", "no_html": 1, "skip_disambig": 0}))
        .await
        .unwrap();
    assert_eq!(queries(&usage), Some(Decimal::ONE));
    let sent = &rig.server.requests()[0];
    assert_eq!((sent.method.as_str(), sent.path.as_str()), ("GET", "/"));
    assert!(sent.body.is_empty());
    assert!(sent.header("authorization").is_none());
    assert!(!sent.query.as_deref().unwrap_or_default().contains(SECRET));
    let expected: std::collections::BTreeMap<String, String> = [
        ("q", "rust a&b=c"),
        ("format", "json"),
        ("no_html", "1"),
        ("skip_disambig", "0"),
    ]
    .into_iter()
    .map(|(name, value)| (name.to_owned(), value.to_owned()))
    .collect();
    assert_eq!(pairs(sent.query.as_deref()), expected);
    let row = |title: &str, url: &str, snippet: &str| json!({"title": title, "url": url, "snippet": snippet, "date": null, "last_updated": null});
    let results: Vec<Value> = serde_json::from_str(response.results.get()).unwrap();
    assert_eq!(
        results,
        vec![
            row("Rust", "https://r.test", "A language"),
            row("Title", "https://a.test", "the snippet - more"),
            row(&format!("{}...", "x".repeat(50)), "https://b.test", &long),
            row("short", "https://c.test", "short"),
            row("D", "https://d.test", "nested"),
        ]
    );
}

#[tokio::test]
async fn duckduckgo_refuses_what_its_wire_cannot_carry_before_sending() {
    for request in [
        json!({"query": "q", "max_results": 3}),
        json!({"query": "q", "country": "us"}),
        json!({"query": "q", "search_domain_filter": ["a.test"]}),
        json!({"query": "q", "search_recency_filter": "day"}),
        json!({"query": "q", "max_tokens": 5}),
        json!({"query": "q", "max_tokens_per_page": 5}),
        json!({"query": "q", "format": "xml"}),
        json!({"query": "q", "no_html": 2}),
        json!({"query": "q", "pretty": true}),
        json!({"query": "q", "not_a_field": 1}),
        json!({"query": ["a", "b"]}),
    ] {
        let rig = rig_for("duckduckgo").await;
        let error = rig.search(request.clone()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{request}"
        );
        assert!(rig.server.requests().is_empty(), "{request}");
    }
}

#[tokio::test]
async fn duckduckgo_answer_that_is_not_an_object_with_a_topic_list_fails_after_the_send() {
    for answer in [json!(["x"]), json!({"RelatedTopics": "none"})] {
        let rig = rig_for("duckduckgo").await;
        rig.server.queue(Reply::json(200, &answer));
        let error = rig.search(json!({"query": "q"})).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{answer}"
        );
    }
}

#[tokio::test]
async fn duckduckgo_answer_without_topics_is_an_empty_result_list() {
    let rig = rig_for("duckduckgo").await;
    rig.server.queue(Reply::json(
        200,
        &json!({"Heading": "", "AbstractURL": "", "AbstractText": "", "RelatedTopics": []}),
    ));
    let (response, _) = rig.search(json!({"query": "q"})).await.unwrap();
    assert_eq!(response.results.get(), "[]");
}
