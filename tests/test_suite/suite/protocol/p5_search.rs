//! Perplexity-shaped search types (plan P5 Task 17). The field list is the one on the vendor's
//! API reference page for `POST /search` (https://docs.perplexity.ai/api-reference/search-post,
//! checked 2026-11-11). The bodies below are written here from that list, not recorded.

use litellm_protocol::search::{Query, Request, Response};
use serde_json::json;

use super::{assert_known_fields, assert_round_trip, parse};

const REQUEST_FIELDS: [&str; 7] = [
    "query",
    "max_results",
    "max_tokens",
    "max_tokens_per_page",
    "country",
    "search_domain_filter",
    "search_recency_filter",
];

#[test]
fn search_request_keeps_unknown_fields_in_extra() {
    assert_round_trip::<Request>(json!({
        "query": "latest AI developments",
        "max_results": 3,
        "search_type": "fast",
        "search_after_date_filter": "03/01/2025",
        "vendor_new_field": {"a": [1, 2]},
    }));
}

#[test]
fn search_request_names_every_known_field() {
    assert_known_fields::<Request>(
        json!({
            "query": ["a", "b"],
            "max_results": 5,
            "max_tokens": 2000,
            "max_tokens_per_page": 500,
            "country": "US",
            "search_domain_filter": ["example.com"],
            "search_recency_filter": "week",
        }),
        &REQUEST_FIELDS,
    );
}

#[test]
fn a_query_is_one_string_or_an_array_of_strings() {
    let one: Request = parse(json!({"query": "x"}));
    let many: Request = parse(json!({"query": ["x", "y"]}));
    assert_eq!(one.query, Query::One("x".to_owned()));
    assert_eq!(
        many.query,
        Query::Many(vec!["x".to_owned(), "y".to_owned()])
    );
}

#[test]
fn search_response_round_trips_results() {
    assert_round_trip::<Response>(json!({
        "id": "8b3d5f2e-0000-4000-8000-000000000001",
        "results": [
            {"title": "t", "url": "https://example.com/a", "snippet": "s",
             "date": "2025-03-20", "last_updated": "2025-09-19"}
        ],
        "server_time": 0.12,
    }));
    assert_round_trip::<Response>(json!({
        "results": [[{"title": "t1", "url": "https://example.com/1"}], [{"title": "t2", "url": "https://example.com/2"}]],
    }));
}

#[test]
fn search_usage_counts_queries_not_results() {
    let one: Request = parse(json!({"query": "x", "max_results": 50}));
    let three: Request = parse(json!({"query": ["a", "b", "c"], "max_results": 1}));
    let none: Request = parse(json!({"query": []}));
    assert_eq!(one.query_count(), 1);
    assert_eq!(three.query_count(), 3);
    assert_eq!(none.query_count(), 0);
}
