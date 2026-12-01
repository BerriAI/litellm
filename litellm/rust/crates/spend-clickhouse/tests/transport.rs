use std::collections::BTreeMap;

use litellm_http::Client;
use litellm_spend_clickhouse::{
    Config, Error, SpendLogCount, SpendLogFilter, SpendLogLookup, SpendLogPage, SpendLogPayload,
    SpendLogsCount, SpendLogsNewestFirst, SpendLogsOldestFirst, ensure_schema, insert_rows, read,
};
use litellm_storage_clickhouse::Query;
use rstest::{fixture, rstest};
use serde_json::json;
use wiremock::{
    Mock, MockServer, Request, ResponseTemplate,
    matchers::{header, method, query_param},
};

#[rstest]
#[tokio::test]
async fn spend_insert_controls_target_and_retry_settings() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(header("Content-Encoding", "gzip"))
        .and(query_param(
            "query",
            "INSERT INTO `spend_test`.spend_logs FORMAT JSONEachRow",
        ))
        .and(query_param("async_insert", "1"))
        .and(query_param("async_insert_deduplicate", "1"))
        .and(query_param("wait_for_async_insert", "1"))
        .and(query_param("input_format_skip_unknown_fields", "0"))
        .and(query_param("date_time_input_format", "best_effort"))
        .respond_with(ResponseTemplate::new(200))
        .expect(2)
        .mount(&server)
        .await;
    let config = Config::new("spend_test".into(), &format!("{}?query=DROP&async_insert=0&wait_for_async_insert=0&input_format_skip_unknown_fields=1&database=wrong&readonly=1", server.uri()), 7).unwrap();
    let client = Client::for_test();
    let row = BTreeMap::from([
        ("request_id".into(), json!("request")),
        ("start_time".into(), json!(1234)),
    ]);
    insert_rows(
        &client,
        config.storage().writer(),
        "spend_test",
        vec![row.clone()],
    )
    .await
    .unwrap();
    insert_rows(&client, config.storage().writer(), "spend_test", vec![row])
        .await
        .unwrap();
    let requests = server.received_requests().await.unwrap();
    let token = |index: usize| {
        requests[index]
            .url
            .query_pairs()
            .find(|(key, _)| key == "insert_deduplication_token")
            .unwrap()
            .1
            .into_owned()
    };
    assert_eq!(token(0), token(1));
    assert!(
        !requests[0]
            .url
            .query_pairs()
            .any(|(key, _)| matches!(key.as_ref(), "database" | "readonly"))
    );
}

#[rstest]
#[case::denied(403)]
#[case::unavailable(503)]
#[tokio::test]
async fn spend_insert_preserves_storage_failure(#[case] status: u16) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(status))
        .expect(1)
        .mount(&server)
        .await;
    let config = Config::new("spend_test".into(), &server.uri(), 7).unwrap();
    let error = insert_rows(
        &Client::for_test(),
        config.storage().writer(),
        "spend_test",
        vec![BTreeMap::from([("request_id".into(), json!("request"))])],
    )
    .await
    .unwrap_err();
    assert!(
        matches!(error, Error::Storage(litellm_storage_clickhouse::Error::InsertFailed(code)) if code == status)
    );
}

#[rstest]
#[tokio::test]
async fn empty_spend_insert_does_not_contact_storage() {
    let server = MockServer::start().await;
    let config = Config::new("spend_test".into(), &server.uri(), 7).unwrap();
    insert_rows(
        &Client::for_test(),
        config.storage().writer(),
        "spend_test",
        vec![],
    )
    .await
    .unwrap();
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[rstest]
#[tokio::test]
async fn failed_schema_setup_is_reported() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(403))
        .expect(1)
        .mount(&server)
        .await;
    let config = Config::new("spend_test".into(), &server.uri(), 7).unwrap();
    assert!(matches!(
        ensure_schema(&Client::for_test(), &config).await,
        Err(Error::Storage(
            litellm_storage_clickhouse::Error::SchemaFailed(403)
        ))
    ));
}

#[rstest]
#[case::database("bad-name", "http://localhost:8123", 7)]
#[case::retention("spend_test", "http://localhost:8123", 0)]
#[case::url("spend_test", "file:///tmp/storage", 7)]
fn invalid_configuration_is_rejected(
    #[case] database: &str,
    #[case] url: &str,
    #[case] retention: u32,
) {
    assert!(Config::new(database.into(), url, retention).is_err());
}

const HOSTILE: &str = "team' OR '1'='1";

#[fixture]
fn filter() -> SpendLogFilter {
    SpendLogFilter {
        start_ms: 1_000,
        end_ms: 2_000,
        has_api_key: 1,
        api_key: "key-hash".into(),
        has_team_id: 1,
        team_id: HOSTILE.into(),
        has_min_spend: 1,
        min_spend: 0.5,
        excluded_api_keys: vec!["health".into(), "it's".into()],
        span_call_types: vec!["call_mcp_tool".into(), "list_mcp_tools".into()],
        span_excluded: 1,
        session_id: "session-1".into(),
        session_exact: 1,
        has_search: 1,
        search: "needle".into(),
        search_all_time: 1,
        used_client_oauth_token: "true".into(),
        sort_by: "spend".into(),
        ..SpendLogFilter::default()
    }
}

async fn reading_server(body: serde_json::Value) -> (MockServer, Config) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .expect(1)
        .mount(&server)
        .await;
    let config = Config::new(
        "spend_test".into(),
        &format!("{}?database=wrong&readonly=0", server.uri()),
        7,
    )
    .unwrap();
    (server, config)
}

fn sent(request: &Request, name: &str) -> Vec<String> {
    request
        .url
        .query_pairs()
        .filter(|(key, _)| key == name)
        .map(|(_, value)| value.into_owned())
        .collect()
}

async fn only_request(server: &MockServer) -> Request {
    server.received_requests().await.unwrap().remove(0)
}

async fn page_request<Q: Query<Params = SpendLogPage>>(filter: SpendLogFilter) -> Request {
    let (server, config) = reading_server(json!({"data": [{"request_id": "request-1"}]})).await;
    let body = read::<Q>(
        &Client::for_test(),
        &config,
        &SpendLogPage {
            filter,
            limit: 50,
            offset: 100,
        },
    )
    .await
    .unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&body).unwrap()["data"],
        json!([{"request_id": "request-1"}])
    );
    only_request(&server).await
}

fn assert_filter_travels_as_parameters(request: &Request) {
    let sql = String::from_utf8(request.body.clone()).unwrap();
    assert!(!sql.contains(HOSTILE), "{sql}");
    assert!(!sql.contains("key-hash"), "{sql}");
    assert_eq!(sent(request, "readonly"), ["1"]);
    assert_eq!(sent(request, "database"), ["spend_test"]);
    assert_eq!(sent(request, "param_has_team_id"), ["1"]);
    assert_eq!(sent(request, "param_team_id"), [HOSTILE]);
    assert_eq!(sent(request, "param_has_api_key"), ["1"]);
    assert_eq!(sent(request, "param_api_key"), ["key-hash"]);
    assert_eq!(sent(request, "param_has_user_id"), ["0"]);
    assert_eq!(sent(request, "param_user_id"), [""]);
    assert_eq!(sent(request, "param_has_key_alias"), ["0"]);
    assert_eq!(sent(request, "param_has_error_message"), ["0"]);
    assert_eq!(sent(request, "param_start_ms"), ["1000"]);
    assert_eq!(sent(request, "param_end_ms"), ["2000"]);
    assert_eq!(sent(request, "param_has_min_spend"), ["1"]);
    assert_eq!(sent(request, "param_min_spend"), ["0.5"]);
    assert_eq!(sent(request, "param_has_max_spend"), ["0"]);
    assert_eq!(
        sent(request, "param_excluded_api_keys"),
        ["['health','it\\'s']"]
    );
    assert_eq!(
        sent(request, "param_span_call_types"),
        ["['call_mcp_tool','list_mcp_tools']"]
    );
    assert_eq!(sent(request, "param_span_excluded"), ["1"]);
    assert_eq!(sent(request, "param_session_id"), ["session-1"]);
    assert_eq!(sent(request, "param_session_exact"), ["1"]);
    assert_eq!(sent(request, "param_has_search"), ["1"]);
    assert_eq!(sent(request, "param_search"), ["needle"]);
    assert_eq!(sent(request, "param_search_all_time"), ["1"]);
    assert_eq!(sent(request, "param_used_client_oauth_token"), ["true"]);
    assert_eq!(sent(request, "param_sort_by"), ["spend"]);
    assert!(!sql.contains("needle"), "{sql}");
}

#[rstest]
#[tokio::test]
async fn newest_first_page_is_a_readonly_parameterized_read(filter: SpendLogFilter) {
    let request = page_request::<SpendLogsNewestFirst>(filter).await;
    assert_filter_travels_as_parameters(&request);
    assert_eq!(sent(&request, "param_limit"), ["50"]);
    assert_eq!(sent(&request, "param_offset"), ["100"]);
    assert_eq!(sent(&request, "max_result_rows"), ["1000"]);
    assert!(
        String::from_utf8(request.body)
            .unwrap()
            .contains(", start_time DESC, request_id ASC")
    );
}

#[rstest]
#[tokio::test]
async fn oldest_first_page_differs_only_in_direction(filter: SpendLogFilter) {
    let request = page_request::<SpendLogsOldestFirst>(filter).await;
    assert_filter_travels_as_parameters(&request);
    assert!(
        String::from_utf8(request.body)
            .unwrap()
            .contains(", start_time ASC, request_id ASC")
    );
}

#[rstest]
#[tokio::test]
async fn count_sends_the_same_filter_and_its_cap(filter: SpendLogFilter) {
    let (server, config) = reading_server(json!({"data": [{"total": 3}]})).await;
    read::<SpendLogsCount>(
        &Client::for_test(),
        &config,
        &SpendLogCount {
            filter,
            limit: 10_001,
        },
    )
    .await
    .unwrap();
    let request = only_request(&server).await;
    assert_filter_travels_as_parameters(&request);
    assert_eq!(sent(&request, "param_limit"), ["10001"]);
    assert!(sent(&request, "param_offset").is_empty());
}

#[rstest]
#[tokio::test]
async fn payload_lookup_reads_one_row_by_parameter() {
    let (server, config) = reading_server(json!({"data": []})).await;
    read::<SpendLogPayload>(
        &Client::for_test(),
        &config,
        &SpendLogLookup {
            request_id: HOSTILE.into(),
            start_ms: 0,
            end_ms: 9,
        },
    )
    .await
    .unwrap();
    let request = only_request(&server).await;
    assert!(
        !String::from_utf8(request.body.clone())
            .unwrap()
            .contains(HOSTILE)
    );
    assert_eq!(sent(&request, "readonly"), ["1"]);
    assert_eq!(sent(&request, "max_result_rows"), ["1"]);
    assert_eq!(sent(&request, "param_request_id"), [HOSTILE]);
    assert_eq!(sent(&request, "param_start_ms"), ["0"]);
    assert_eq!(sent(&request, "param_end_ms"), ["9"]);
}

#[rstest]
#[case::denied(403)]
#[case::unavailable(503)]
#[tokio::test]
async fn failed_read_is_reported(filter: SpendLogFilter, #[case] status: u16) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(status))
        .expect(1)
        .mount(&server)
        .await;
    let config = Config::new("spend_test".into(), &server.uri(), 7).unwrap();
    let error = read::<SpendLogsCount>(
        &Client::for_test(),
        &config,
        &SpendLogCount { filter, limit: 1 },
    )
    .await
    .unwrap_err();
    assert!(
        matches!(error, Error::Storage(litellm_storage_clickhouse::Error::QueryFailed(code)) if code == status)
    );
}
