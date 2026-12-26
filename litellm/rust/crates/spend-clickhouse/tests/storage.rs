use std::{collections::BTreeMap, time::Duration};

use litellm_http::Client;
use litellm_spend_clickhouse::{
    Config, Error, SessionFilter, SpendLogCount, SpendLogFilter, SpendLogLookup, SpendLogPage,
    SpendLogPayload, SpendLogPickedSessions, SpendLogSessionCount, SpendLogSessionPage,
    SpendLogSessionRequestCount, SpendLogSessionRequests, SpendLogSessionsCount,
    SpendLogSessionsNewestFirst, SpendLogSessionsOldestFirst, SpendLogSessionsPicked,
    SpendLogsCount, SpendLogsNewestFirst, SpendLogsOfSession, SpendLogsOfSessionCount,
    SpendLogsOldestFirst, ensure_schema, insert_rows, read,
};
use litellm_storage_clickhouse::{Query, execute_read, execute_statement};
use rstest::{fixture, rstest};
use serde_json::{Value, json};
use testcontainers_modules::{
    clickhouse::ClickHouse,
    testcontainers::{ContainerAsync, ImageExt, runners::AsyncRunner},
};
use time::OffsetDateTime;

struct Database {
    _container: Option<ContainerAsync<ClickHouse>>,
    config: Config,
    client: Client,
}

impl Database {
    async fn execute(&self, sql: &str) {
        execute_statement(
            &self.client,
            self.config.storage().writer(),
            sql,
            Duration::from_secs(30),
        )
        .await
        .unwrap();
    }

    async fn read(&self, sql: &str) -> Value {
        serde_json::from_str(
            &execute_read(
                &self.client,
                self.config.storage().reader(),
                sql,
                &BTreeMap::new(),
            )
            .await
            .unwrap(),
        )
        .unwrap()
    }

    async fn close(self) {
        self.execute(&format!(
            "DROP DATABASE `{}`",
            self.config.storage().database()
        ))
        .await;
    }
}

#[fixture]
async fn database() -> Database {
    let (container, url) = match std::env::var("CLICKHOUSE_SPEND_TEST_URL") {
        Ok(url) => (None, url),
        Err(_) => {
            let container = ClickHouse::default()
                .with_tag("26.9.6.6@sha256:eb4870e7ca7ed70c259eebfcfbee6cf797017f6b5436c2926bbbfe3d4d28486e")
                .with_env_var("CLICKHOUSE_SKIP_USER_SETUP", "1")
                .start().await.unwrap();
            let url = format!(
                "http://{}:{}",
                container.get_host().await.unwrap(),
                container.get_host_port_ipv4(8123).await.unwrap()
            );
            (Some(container), url)
        }
    };
    Database {
        _container: container,
        config: Config::new(
            format!("spend_test_{}", uuid::Uuid::new_v4().simple()),
            &url,
            7,
        )
        .unwrap(),
        client: Client::for_test(),
    }
}

#[rstest]
#[case::unknown(Value::Null)]
#[case::free(json!(0))]
#[case::paid(json!(0.125))]
#[tokio::test]
async fn spend_rows_preserve_fields_and_retries(
    #[future(awt)] database: Database,
    #[case] spend: Value,
) {
    ensure_schema(&database.client, &database.config)
        .await
        .unwrap();
    let storage = database.config.storage();
    let start = (OffsetDateTime::now_utc().unix_timestamp_nanos() / 1_000_000) as i64;
    let row = BTreeMap::from([
        ("request_id".into(), json!("request-1")),
        ("response_id".into(), json!("response-1")),
        ("provider_request_id".into(), json!("provider-1")),
        ("litellm_call_id".into(), json!("call-1")),
        ("team_id".into(), json!("team-1")),
        ("api_key".into(), json!("key-hash")),
        ("user".into(), json!("user-1")),
        ("start_time".into(), json!(start)),
        ("end_time".into(), json!(start + 1234)),
        ("completion_start_time".into(), Value::Null),
        ("spend".into(), spend.clone()),
        ("prompt_tokens".into(), json!(17)),
        ("completion_tokens".into(), json!(5)),
        ("metadata".into(), json!("{\"message\":\"雪\"}")),
        ("request_tags".into(), json!(["tag-1", "tag-2"])),
        ("EngineReceivedMs".into(), json!(0)),
    ]);
    insert_rows(
        &database.client,
        storage.writer(),
        storage.database(),
        vec![row.clone()],
    )
    .await
    .unwrap();
    insert_rows(
        &database.client,
        storage.writer(),
        storage.database(),
        vec![row],
    )
    .await
    .unwrap();
    let read = database.read("SELECT request_id, response_id, provider_request_id, litellm_call_id, team_id, api_key, user, toString(toUnixTimestamp64Milli(start_time)) AS start_ms, toString(toUnixTimestamp64Milli(end_time)) AS end_ms, completion_start_time, spend, prompt_tokens, completion_tokens, metadata, request_tags, EngineReceivedMs > 0 AS received FROM spend_logs FINAL").await;
    assert_eq!(
        read["data"],
        json!([{
            "request_id":"request-1", "response_id":"response-1", "provider_request_id":"provider-1", "litellm_call_id":"call-1",
            "team_id":"team-1", "api_key":"key-hash", "user":"user-1", "start_ms":start.to_string(), "end_ms":(start+1234).to_string(),
            "completion_start_time":null, "spend":spend, "prompt_tokens":17, "completion_tokens":5,
            "metadata":"{\"message\":\"雪\"}", "request_tags":["tag-1","tag-2"], "received":1
        }])
    );
    database.close().await;
}

#[rstest]
#[tokio::test]
async fn spend_schema_preserves_existing_tables_and_reconciles_retention(
    #[future(awt)] database: Database,
) {
    let storage = database.config.storage();
    let name = storage.database();
    database.execute(&format!("CREATE DATABASE `{name}`")).await;
    database
        .execute(&format!(
            "CREATE TABLE `{name}`.otel_traces (marker String) ENGINE=MergeTree ORDER BY marker"
        ))
        .await;
    database
        .execute(&format!(
            "INSERT INTO `{name}`.otel_traces VALUES ('preserved')"
        ))
        .await;
    database.execute(&format!("CREATE TABLE `{name}`._sqlx_migrations (version Int64, checksum String) ENGINE=MergeTree ORDER BY version")).await;
    database
        .execute(&format!(
            "INSERT INTO `{name}`._sqlx_migrations VALUES (6, 'other-product-checksum')"
        ))
        .await;
    database
        .execute(
            &include_str!("../migrations/0006_spend_logs.sql")
                .replace("{database}", &format!("`{name}`")),
        )
        .await;
    database.execute(&format!("INSERT INTO `{name}`.spend_logs (request_id, start_time, end_time, spend) VALUES ('legacy-spend', now64(3), now64(3), 0.125)")).await;
    ensure_schema(&database.client, &database.config)
        .await
        .unwrap();
    let updated = Config::new(name.into(), storage.writer().url().as_str(), 14).unwrap();
    ensure_schema(&database.client, &updated).await.unwrap();
    ensure_schema(&database.client, &updated).await.unwrap();
    let rows = database.read("SELECT marker FROM otel_traces").await;
    assert_eq!(rows["data"], json!([{"marker":"preserved"}]));
    assert_eq!(
        database
            .read("SELECT request_id, spend FROM spend_logs FINAL")
            .await["data"],
        json!([{"request_id":"legacy-spend","spend":0.125}])
    );
    assert_eq!(
        database.read("SELECT * FROM _sqlx_migrations").await["data"],
        json!([{"version":6,"checksum":"other-product-checksum"}])
    );
    let ddl = database.read(&format!("SELECT create_table_query FROM system.tables WHERE database = '{name}' AND name = 'spend_logs'")).await;
    assert!(
        ddl["data"][0]["create_table_query"]
            .as_str()
            .unwrap()
            .contains("toIntervalDay(14)")
    );
    let applied = database.read("SELECT version, count() AS copies FROM _litellm_spend_migrations GROUP BY version ORDER BY version").await;
    assert_eq!(
        applied["data"],
        json!([
            {"version":6,"copies":1},{"version":7,"copies":1},
            {"version":14,"copies":1},{"version":15,"copies":1},{"version":16,"copies":1},
            {"version":17,"copies":1}
        ])
    );
    database.close().await;
}

#[rstest]
#[tokio::test]
async fn fresh_spend_schema_does_not_create_lens_tables(#[future(awt)] database: Database) {
    ensure_schema(&database.client, &database.config)
        .await
        .unwrap();
    let tables = database.read("SHOW TABLES").await;
    assert_eq!(
        tables["data"],
        json!([{"name":"_litellm_spend_migrations"},{"name":"spend_logs"}])
    );
    database.close().await;
}

#[rstest]
#[tokio::test]
async fn changed_applied_spend_migration_is_rejected(#[future(awt)] database: Database) {
    ensure_schema(&database.client, &database.config)
        .await
        .unwrap();
    database.execute(&format!("ALTER TABLE `{}`._litellm_spend_migrations UPDATE checksum = repeat('00', 48) WHERE version = 6 SETTINGS mutations_sync = 2", database.config.storage().database())).await;
    assert!(matches!(
        ensure_schema(&database.client, &database.config).await,
        Err(Error::Migration(
            sqlx::migrate::MigrateError::VersionMismatch(6)
        ))
    ));
    database.close().await;
}

#[rstest]
#[tokio::test]
async fn unexpected_columns_are_rejected_without_writing_rows(#[future(awt)] database: Database) {
    ensure_schema(&database.client, &database.config)
        .await
        .unwrap();
    let storage = database.config.storage();
    let result = insert_rows(
        &database.client,
        storage.writer(),
        storage.database(),
        vec![BTreeMap::from([
            ("request_id".into(), json!("invalid")),
            ("not_a_spend_column".into(), json!("value")),
        ])],
    )
    .await;
    assert!(matches!(
        result,
        Err(Error::Storage(
            litellm_storage_clickhouse::Error::InsertFailed(_)
        ))
    ));
    assert_eq!(
        database
            .read("SELECT count() AS rows FROM spend_logs")
            .await["data"],
        json!([{"rows":0}])
    );
    database.close().await;
}

const WINDOW_MS: i64 = 2_000;

/// A database holding the rows below, and the start of the window they were written around.
struct Seeded {
    database: Database,
    start: i64,
}

impl Seeded {
    fn window(&self) -> SpendLogFilter {
        SpendLogFilter {
            start_ms: self.start,
            end_ms: self.start + WINDOW_MS,
            ..SpendLogFilter::default()
        }
    }
}

fn spend_row(id: &str, start: i64, fields: Value) -> BTreeMap<String, Value> {
    let mut row = BTreeMap::from([
        ("request_id".to_owned(), json!(format!("req-{id}"))),
        ("litellm_call_id".to_owned(), json!(format!("call-{id}"))),
        ("start_time".to_owned(), json!(start)),
        ("end_time".to_owned(), json!(start + 250)),
        ("messages".to_owned(), json!(format!("messages-{id}"))),
        ("response".to_owned(), json!(format!("response-{id}"))),
    ]);
    row.extend(
        fields
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, value)| (key.clone(), value.clone())),
    );
    row
}

/// `a` and `d` sit on the window bounds, `b` and `c` share a start time, `e` is past the window.
/// The window is recent because the table's TTL deletes rows older than its retention on merge.
#[fixture]
async fn seeded(#[future(awt)] database: Database) -> Seeded {
    let start = (OffsetDateTime::now_utc().unix_timestamp_nanos() / 1_000_000) as i64 - 3_600_000;
    ensure_schema(&database.client, &database.config)
        .await
        .unwrap();
    let storage = database.config.storage();
    insert_rows(
        &database.client,
        storage.writer(),
        storage.database(),
        vec![
            spend_row(
                "a",
                start,
                json!({"call_type":"acompletion","team_id":"team-1","api_key":"key-1","user":"user-1","model":"gpt","model_id":"m1",
                    "model_group":"g1","end_user":"e1","key_alias":"alias-1","session_id":"sess-alpha",
                    "status":"success","cache_hit":true,"spend":0.5,"total_tokens":30,"end_time":start + 900,
                    "completion_start_time":start + 100,"metadata":"{\"used_client_oauth_token\": true}"}),
            ),
            spend_row(
                "b",
                start + 1_000,
                json!({"call_type":"call_mcp_tool","team_id":"team-2","api_key":"key-2","user":"user-2","model":"claude","model_id":"m2",
                    "model_group":"g2","end_user":"e2","key_alias":"alias-2","session_id":"sess-beta",
                    "status":"failure","error_str":"rate limit exceeded","cache_hit":false,"spend":2.5,"total_tokens":10,
                    "metadata":"{\"used_client_oauth_token\": false}"}),
            ),
            spend_row(
                "c",
                start + 1_000,
                json!({"call_type":"asend_message","team_id":"team-1","api_key":"key-health","user":"user-1","model":"gpt",
                    "status":"","spend":null,"total_tokens":20,"completion_start_time":start + 1_050}),
            ),
            spend_row(
                "d",
                start + WINDOW_MS,
                json!({"call_type":"acreate_batch","team_id":"team-1","api_key":"key-1","user":"user-1","model":"gpt",
                    "status":"success","spend":0.25,"total_tokens":40,"completion_start_time":start + WINDOW_MS + 250}),
            ),
            spend_row(
                "e",
                start + WINDOW_MS + 1,
                json!({"team_id":"team-2","api_key":"key-2","user":"user-2","model":"claude",
                    "status":"failure","error_str":"rate limit exceeded","spend":2.0}),
            ),
        ],
    )
    .await
    .unwrap();
    Seeded { database, start }
}

fn request_ids(body: &str) -> Vec<String> {
    serde_json::from_str::<Value>(body).unwrap()["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["request_id"].as_str().unwrap().to_owned())
        .collect()
}

fn total(body: &str) -> u64 {
    match &serde_json::from_str::<Value>(body).unwrap()["data"][0]["total"] {
        Value::String(text) => text.parse::<u64>().unwrap(),
        other => other.as_u64().unwrap(),
    }
}

#[rstest]
#[case::inclusive_window(|_: &mut SpendLogFilter| {}, &["req-d", "req-b", "req-c", "req-a"])]
#[case::team(|filter: &mut SpendLogFilter| { filter.has_team_id = 1; filter.team_id = "team-2".into() }, &["req-b"])]
#[case::api_key(|filter: &mut SpendLogFilter| { filter.has_api_key = 1; filter.api_key = "key-2".into() }, &["req-b"])]
#[case::user(|filter: &mut SpendLogFilter| { filter.has_user_id = 1; filter.user_id = "user-2".into() }, &["req-b"])]
#[case::request_id(|filter: &mut SpendLogFilter| filter.request_id = "req-b".into(), &["req-b"])]
#[case::litellm_call_id(|filter: &mut SpendLogFilter| filter.request_id = "call-a".into(), &["req-a"])]
#[case::model(|filter: &mut SpendLogFilter| { filter.has_model = 1; filter.model = "claude".into() }, &["req-b"])]
#[case::model_id(|filter: &mut SpendLogFilter| { filter.has_model_id = 1; filter.model_id = "m2".into() }, &["req-b"])]
#[case::model_group(|filter: &mut SpendLogFilter| { filter.has_model_group = 1; filter.model_group = "g2".into() }, &["req-b"])]
#[case::end_user(|filter: &mut SpendLogFilter| { filter.has_end_user = 1; filter.end_user = "e2".into() }, &["req-b"])]
#[case::key_alias(|filter: &mut SpendLogFilter| { filter.has_key_alias = 1; filter.key_alias = "alias-2".into() }, &["req-b"])]
#[case::session_substring(|filter: &mut SpendLogFilter| filter.session_id = "beta".into(), &["req-b"])]
#[case::session_is_case_sensitive(|filter: &mut SpendLogFilter| filter.session_id = "BETA".into(), &[])]
#[case::failure(|filter: &mut SpendLogFilter| filter.status = "failure".into(), &["req-b"])]
#[case::success_includes_blank_status(|filter: &mut SpendLogFilter| filter.status = "success".into(), &["req-d", "req-c", "req-a"])]
#[case::cache_hit(|filter: &mut SpendLogFilter| filter.cache_hit = "hit".into(), &["req-a"])]
#[case::cache_miss(|filter: &mut SpendLogFilter| filter.cache_hit = "miss".into(), &["req-d", "req-b", "req-c"])]
#[case::error_substring(|filter: &mut SpendLogFilter| { filter.has_error_message = 1; filter.error_message = "limit".into() }, &["req-b"])]
#[case::blank_error_message_is_any_error(|filter: &mut SpendLogFilter| filter.has_error_message = 1, &["req-b"])]
#[case::blank_team_is_rows_without_a_team(|filter: &mut SpendLogFilter| filter.has_team_id = 1, &[])]
#[case::blank_api_key(|filter: &mut SpendLogFilter| filter.has_api_key = 1, &[])]
#[case::blank_user(|filter: &mut SpendLogFilter| filter.has_user_id = 1, &[])]
#[case::blank_model(|filter: &mut SpendLogFilter| filter.has_model = 1, &[])]
#[case::blank_model_id(|filter: &mut SpendLogFilter| filter.has_model_id = 1, &["req-d", "req-c"])]
#[case::blank_model_group(|filter: &mut SpendLogFilter| filter.has_model_group = 1, &["req-d", "req-c"])]
#[case::blank_end_user(|filter: &mut SpendLogFilter| filter.has_end_user = 1, &["req-d", "req-c"])]
#[case::blank_key_alias_is_not_rows_without_an_alias(|filter: &mut SpendLogFilter| filter.has_key_alias = 1, &[])]
#[case::key_alias_also_names_an_api_key(|filter: &mut SpendLogFilter| { filter.has_key_alias = 1; filter.key_alias = "key-health".into() }, &["req-c"])]
#[case::min_spend(|filter: &mut SpendLogFilter| { filter.has_min_spend = 1; filter.min_spend = 1.0 }, &["req-b"])]
#[case::max_spend(|filter: &mut SpendLogFilter| { filter.has_max_spend = 1; filter.max_spend = 1.0 }, &["req-d", "req-c", "req-a"])]
#[case::zero_min_spend_keeps_unknown_cost_which_the_page_shows_as_zero(
    |filter: &mut SpendLogFilter| filter.has_min_spend = 1,
    &["req-d", "req-b", "req-c", "req-a"]
)]
#[case::excluded_keys(
    |filter: &mut SpendLogFilter| filter.excluded_api_keys = vec!["key-health".into(), "other".into()],
    &["req-d", "req-b", "req-a"]
)]
#[case::mcp_spans(
    |filter: &mut SpendLogFilter| filter.span_call_types = vec!["call_mcp_tool".into(), "list_mcp_tools".into()],
    &["req-b"]
)]
#[case::agent_spans(
    |filter: &mut SpendLogFilter| filter.span_call_types = vec!["asend_message".into()],
    &["req-c"]
)]
#[case::batch_spans(
    |filter: &mut SpendLogFilter| filter.span_call_types = vec!["acreate_batch".into(), "create_batch".into()],
    &["req-d"]
)]
#[case::llm_spans(
    |filter: &mut SpendLogFilter| {
        filter.span_call_types = vec!["call_mcp_tool".into(), "asend_message".into(), "acreate_batch".into()];
        filter.span_excluded = 1
    },
    &["req-a"]
)]
#[case::search_team(|filter: &mut SpendLogFilter| { filter.has_search = 1; filter.search = "team-2".into() }, &["req-b"])]
#[case::search_api_key(|filter: &mut SpendLogFilter| { filter.has_search = 1; filter.search = "key-health".into() }, &["req-c"])]
#[case::search_user(|filter: &mut SpendLogFilter| { filter.has_search = 1; filter.search = "user-2".into() }, &["req-b"])]
#[case::search_end_user(|filter: &mut SpendLogFilter| { filter.has_search = 1; filter.search = "e2".into() }, &["req-b"])]
#[case::search_model_id(|filter: &mut SpendLogFilter| { filter.has_search = 1; filter.search = "m2".into() }, &["req-b"])]
#[case::search_session(|filter: &mut SpendLogFilter| { filter.has_search = 1; filter.search = "sess-beta".into() }, &["req-b"])]
#[case::search_is_exact(|filter: &mut SpendLogFilter| { filter.has_search = 1; filter.search = "beta".into() }, &[])]
#[case::search_litellm_call_id(|filter: &mut SpendLogFilter| { filter.has_search = 1; filter.search = "call-a".into() }, &["req-a"])]
#[case::search_request_id(|filter: &mut SpendLogFilter| { filter.has_search = 1; filter.search = "req-d".into() }, &["req-d"])]
#[case::search_request_id_outside_the_window_when_all_time(
    |filter: &mut SpendLogFilter| { filter.has_search = 1; filter.search_all_time = 1; filter.search = "req-e".into() },
    &["req-e"]
)]
#[case::search_request_id_stays_in_the_window_otherwise(
    |filter: &mut SpendLogFilter| { filter.has_search = 1; filter.search = "req-e".into() },
    &[]
)]
#[case::all_time_without_a_search_stays_in_the_window(
    |filter: &mut SpendLogFilter| { filter.search_all_time = 1; filter.search = "req-e".into() },
    &["req-d", "req-b", "req-c", "req-a"]
)]
#[case::search_other_columns_stay_in_the_window_when_all_time(
    |filter: &mut SpendLogFilter| { filter.has_search = 1; filter.search_all_time = 1; filter.search = "team-2".into() },
    &["req-b"]
)]
#[case::client_oauth_token(|filter: &mut SpendLogFilter| filter.used_client_oauth_token = "true".into(), &["req-a"])]
#[case::deployment_credential(|filter: &mut SpendLogFilter| filter.used_client_oauth_token = "false".into(), &["req-b"])]
#[case::sort_spend(|filter: &mut SpendLogFilter| filter.sort_by = "spend".into(), &["req-b", "req-a", "req-d", "req-c"])]
#[case::sort_total_tokens(|filter: &mut SpendLogFilter| filter.sort_by = "total_tokens".into(), &["req-d", "req-a", "req-c", "req-b"])]
#[case::sort_end_time(|filter: &mut SpendLogFilter| filter.sort_by = "endTime".into(), &["req-d", "req-b", "req-c", "req-a"])]
#[case::sort_duration(|filter: &mut SpendLogFilter| filter.sort_by = "request_duration_ms".into(), &["req-a", "req-d", "req-b", "req-c"])]
#[case::sort_model(|filter: &mut SpendLogFilter| filter.sort_by = "model".into(), &["req-d", "req-c", "req-a", "req-b"])]
#[case::sort_time_to_first_token_puts_rows_without_one_last(
    |filter: &mut SpendLogFilter| filter.sort_by = "ttft_ms".into(),
    &["req-a", "req-c", "req-d", "req-b"]
)]
#[case::quote_in_value_is_data(|filter: &mut SpendLogFilter| { filter.has_team_id = 1; filter.team_id = "team-1' OR '1'='1".into() }, &[])]
#[tokio::test]
async fn spend_log_page_applies_each_filter(
    #[future(awt)] seeded: Seeded,
    #[case] narrow: fn(&mut SpendLogFilter),
    #[case] expected: &[&str],
) {
    let mut window = seeded.window();
    narrow(&mut window);
    let body = read::<SpendLogsNewestFirst>(
        &seeded.database.client,
        &seeded.database.config,
        &SpendLogPage {
            filter: window,
            limit: 1000,
            offset: 0,
        },
    )
    .await
    .unwrap();
    assert_eq!(request_ids(&body), expected);
    seeded.database.close().await;
}

#[rstest]
#[case::start_time_with_request_id_tie_break("startTime", &["req-a", "req-b", "req-c", "req-d"])]
#[case::spend("spend", &["req-c", "req-d", "req-a", "req-b"])]
#[case::model("model", &["req-b", "req-a", "req-c", "req-d"])]
#[case::time_to_first_token_still_puts_rows_without_one_last("ttft_ms", &["req-c", "req-a", "req-b", "req-d"])]
#[tokio::test]
async fn spend_log_page_orders_ascending(
    #[future(awt)] seeded: Seeded,
    #[case] sort_by: &str,
    #[case] expected: &[&str],
) {
    let body = read::<SpendLogsOldestFirst>(
        &seeded.database.client,
        &seeded.database.config,
        &SpendLogPage {
            filter: SpendLogFilter {
                sort_by: sort_by.into(),
                ..seeded.window()
            },
            limit: 1000,
            offset: 0,
        },
    )
    .await
    .unwrap();
    assert_eq!(request_ids(&body), expected);
    seeded.database.close().await;
}

#[rstest]
#[tokio::test]
async fn spend_log_page_honors_limit_and_offset(#[future(awt)] seeded: Seeded) {
    let body = read::<SpendLogsNewestFirst>(
        &seeded.database.client,
        &seeded.database.config,
        &SpendLogPage {
            filter: seeded.window(),
            limit: 2,
            offset: 1,
        },
    )
    .await
    .unwrap();
    assert_eq!(request_ids(&body), ["req-b", "req-c"]);
    seeded.database.close().await;
}

#[rstest]
#[tokio::test]
async fn spend_log_page_returns_the_columns_the_logs_page_shows(#[future(awt)] seeded: Seeded) {
    let mut window = seeded.window();
    window.request_id = "req-b".into();
    let body = read::<SpendLogsNewestFirst>(
        &seeded.database.client,
        &seeded.database.config,
        &SpendLogPage {
            filter: window,
            limit: 1,
            offset: 0,
        },
    )
    .await
    .unwrap();
    let row = &serde_json::from_str::<Value>(&body).unwrap()["data"][0];
    let milliseconds = |name: &str| match &row[name] {
        Value::String(text) => text.parse::<i64>().unwrap(),
        other => other.as_i64().unwrap(),
    };
    assert_eq!(milliseconds("start_ms"), seeded.start + 1_000);
    assert_eq!(milliseconds("end_ms"), seeded.start + 1_250);
    assert_eq!(row["completion_start_ms"], Value::Null);
    assert_eq!(
        json!([
            row["litellm_call_id"],
            row["team_id"],
            row["api_key"],
            row["user"],
            row["model"],
            row["status"],
            row["error_str"],
            row["cache_hit"],
            row["spend"],
            row["session_id"],
            row["request_tags"]
        ]),
        json!([
            "call-b",
            "team-2",
            "key-2",
            "user-2",
            "claude",
            "failure",
            "rate limit exceeded",
            false,
            2.5,
            "sess-beta",
            []
        ])
    );
    assert_eq!(row.get("messages"), None);
    assert_eq!(row.get("response"), None);
    seeded.database.close().await;
}

#[rstest]
#[tokio::test]
async fn request_stored_twice_is_read_once(#[future(awt)] seeded: Seeded) {
    let storage = seeded.database.config.storage();
    insert_rows(
        &seeded.database.client,
        storage.writer(),
        storage.database(),
        vec![spend_row(
            "b",
            seeded.start + 1_000,
            json!({"team_id":"team-2","status":"failure"}),
        )],
    )
    .await
    .unwrap();
    let page = read::<SpendLogsNewestFirst>(
        &seeded.database.client,
        &seeded.database.config,
        &SpendLogPage {
            filter: seeded.window(),
            limit: 1000,
            offset: 0,
        },
    )
    .await
    .unwrap();
    let count = read::<SpendLogsCount>(
        &seeded.database.client,
        &seeded.database.config,
        &SpendLogCount {
            filter: seeded.window(),
            limit: 100,
        },
    )
    .await
    .unwrap();
    assert_eq!(request_ids(&page), ["req-d", "req-b", "req-c", "req-a"]);
    assert_eq!(total(&count), 4);
    seeded.database.close().await;
}

#[rstest]
#[case::under_the_cap(100, 4)]
#[case::stops_at_the_cap(3, 3)]
#[tokio::test]
async fn spend_log_count_stops_at_its_cap(
    #[future(awt)] seeded: Seeded,
    #[case] limit: u64,
    #[case] expected: u64,
) {
    let body = read::<SpendLogsCount>(
        &seeded.database.client,
        &seeded.database.config,
        &SpendLogCount {
            filter: seeded.window(),
            limit,
        },
    )
    .await
    .unwrap();
    assert_eq!(total(&body), expected);
    seeded.database.close().await;
}

#[rstest]
#[case::by_request_id("req-a", json!([{"request_id":"req-a","messages":"messages-a","response":"response-a"}]))]
#[case::by_litellm_call_id("call-b", json!([{"request_id":"req-b","messages":"messages-b","response":"response-b"}]))]
#[case::unknown_id("req-missing", json!([]))]
#[case::by_request_id_outside_the_window("req-e", json!([{"request_id":"req-e","messages":"messages-e","response":"response-e"}]))]
#[case::by_litellm_call_id_outside_the_window("call-e", json!([]))]
#[tokio::test]
async fn spend_log_payload_windows_only_the_call_id_lookup(
    #[future(awt)] seeded: Seeded,
    #[case] request_id: &str,
    #[case] expected: Value,
) {
    let body = read::<SpendLogPayload>(
        &seeded.database.client,
        &seeded.database.config,
        &SpendLogLookup {
            request_id: request_id.into(),
            start_ms: seeded.start,
            end_ms: seeded.start + WINDOW_MS,
        },
    )
    .await
    .unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["data"],
        expected
    );
    seeded.database.close().await;
}

const SESSION_WINDOW_MS: i64 = 10_000;

/// A database holding the sessions below, and the start of the window they were written around.
struct Sessions {
    database: Database,
    start: i64,
}

impl Sessions {
    fn filter(&self) -> SessionFilter {
        SessionFilter {
            filter: SpendLogFilter {
                start_ms: self.start,
                end_ms: self.start + SESSION_WINDOW_MS,
                ..SpendLogFilter::default()
            },
            agent_call_types: vec!["asend_message".into()],
            mcp_call_types: vec!["call_mcp_tool".into(), "list_mcp_tools".into()],
            ..SessionFilter::default()
        }
    }

    async fn page(&self, page: SpendLogSessionPage) -> Vec<Value> {
        self.page_in::<SpendLogSessionsNewestFirst>(page).await
    }

    /// The page as the proxy reads it: the sessions `Q` picks, then those sessions read whole by
    /// name over the same window and filter, in the order they were picked.
    async fn page_in<Q: Query<Params = SpendLogSessionPage>>(
        &self,
        page: SpendLogSessionPage,
    ) -> Vec<Value> {
        let picks = rows(
            &read::<Q>(&self.database.client, &self.database.config, &page)
                .await
                .unwrap(),
        );
        let named: Vec<(&str, &str)> = picks
            .iter()
            .map(|pick| {
                (
                    pick["session_key"].as_str().unwrap(),
                    pick["session_api_key"].as_str().unwrap(),
                )
            })
            .collect();
        let blank: Vec<&str> = picks
            .iter()
            .filter(|pick| integer(&pick["blank"]) == 1)
            .map(|pick| pick["session_key"].as_str().unwrap())
            .collect();
        let whole = self.picked_by(page.sessions, &named, &blank).await;
        named
            .iter()
            .filter_map(|pair| whole.iter().find(|row| session_of(row) == *pair).cloned())
            .collect()
    }

    /// The page rows of the named `(session, api key)` pairs, ordered by `request_id`, each name
    /// also looked up as the `request_id` of a request without a session.
    async fn picked(&self, sessions: SessionFilter, pairs: &[(&str, &str)]) -> Vec<Value> {
        let requests: Vec<&str> = pairs.iter().map(|pair| pair.0).collect();
        self.picked_by(sessions, pairs, &requests).await
    }

    async fn picked_by(
        &self,
        sessions: SessionFilter,
        pairs: &[(&str, &str)],
        requests: &[&str],
    ) -> Vec<Value> {
        let mut picked = rows(
            &read::<SpendLogSessionsPicked>(
                &self.database.client,
                &self.database.config,
                &SpendLogPickedSessions {
                    sessions,
                    picked_sessions: pairs.iter().map(|pair| pair.0.into()).collect(),
                    picked_api_keys: pairs.iter().map(|pair| pair.1.into()).collect(),
                    picked_requests: requests.iter().map(|&request| request.into()).collect(),
                },
            )
            .await
            .unwrap(),
        );
        picked.sort_by_key(|row| row["request_id"].as_str().unwrap().to_owned());
        picked
    }

    async fn count(&self, sessions: SessionFilter) -> u64 {
        total(
            &read::<SpendLogSessionsCount>(
                &self.database.client,
                &self.database.config,
                &SpendLogSessionCount {
                    sessions,
                    limit: 100,
                },
            )
            .await
            .unwrap(),
        )
    }

    async fn insert(&self, rows: Vec<BTreeMap<String, Value>>) {
        let storage = self.database.config.storage();
        insert_rows(
            &self.database.client,
            storage.writer(),
            storage.database(),
            rows,
        )
        .await
        .unwrap();
    }
}

fn rows(body: &str) -> Vec<Value> {
    serde_json::from_str::<Value>(body).unwrap()["data"]
        .as_array()
        .unwrap()
        .clone()
}

/// The `(session key, api key)` a row of a page of sessions stands for.
fn session_of(row: &Value) -> (&str, &str) {
    let session = row["session_id"].as_str().unwrap();
    let key = if session.is_empty() {
        row["request_id"].as_str().unwrap()
    } else {
        session
    };
    (key, row["api_key"].as_str().unwrap())
}

fn ids(rows: &[Value]) -> Vec<&str> {
    rows.iter()
        .map(|row| row["request_id"].as_str().unwrap())
        .collect()
}

fn integer(value: &Value) -> i64 {
    match value {
        Value::String(text) => text.parse::<i64>().unwrap(),
        other => other.as_i64().unwrap(),
    }
}

fn after(row: &Value, sessions: SessionFilter, limit: u64) -> SpendLogSessionPage {
    let session = row["session_id"].as_str().unwrap();
    SpendLogSessionPage {
        sessions,
        has_cursor: 1,
        cursor_ms: integer(&row["last_activity_ms"]),
        cursor_session: if session.is_empty() {
            row["request_id"].as_str().unwrap().into()
        } else {
            session.into()
        },
        cursor_api_key: row["api_key"].as_str().unwrap().into(),
        limit,
        offset: 0,
    }
}

/// Newest session first: `chat` under `key-2` (`k1`), the lone `l1`, `agent` (shown by `g1`, the
/// agent request that ended last), `chat` under `key-1` (shown by `s2`, its newest request that
/// is not an MCP call) and the lone `l2`. `s0` belongs to `chat` under `key-1` before the window.
#[fixture]
async fn sessions(#[future(awt)] database: Database) -> Sessions {
    let start = (OffsetDateTime::now_utc().unix_timestamp_nanos() / 1_000_000) as i64 - 3_600_000;
    ensure_schema(&database.client, &database.config)
        .await
        .unwrap();
    let seeded = Sessions { database, start };
    seeded
        .insert(vec![
            spend_row("s0", start - 5_000, json!({"call_type":"acompletion","team_id":"team-1","api_key":"key-1",
                "session_id":"chat","status":"success","model":"gpt","spend":4.0,"prompt_tokens":1,"completion_tokens":1,"total_tokens":2})),
            spend_row("s1", start + 1_000, json!({"call_type":"acompletion","team_id":"team-1","api_key":"key-1",
                "session_id":"chat","status":"success","model":"gpt","cache_hit":true,"spend":1.0,
                "prompt_tokens":10,"completion_tokens":5,"total_tokens":15})),
            spend_row("s2", start + 3_000, json!({"call_type":"acompletion","team_id":"team-1","api_key":"key-1",
                "session_id":"chat","status":"failure","model":"claude","spend":2.0,
                "prompt_tokens":20,"completion_tokens":10,"total_tokens":30})),
            spend_row("s3", start + 4_000, json!({"call_type":"call_mcp_tool","team_id":"team-1","api_key":"key-1",
                "session_id":"chat","status":"success","model":"","spend":0.5,"total_tokens":0})),
            spend_row("g1", start + 2_000, json!({"call_type":"asend_message","team_id":"team-1","api_key":"key-1",
                "session_id":"agent","status":"success","model":"gpt","spend":0.1,"total_tokens":50,"end_time":start + 8_000})),
            spend_row("g2", start + 2_500, json!({"call_type":"asend_message","team_id":"team-1","api_key":"key-1",
                "session_id":"agent","status":"success","model":"gpt","spend":0.1,"total_tokens":60})),
            spend_row("g3", start + 5_000, json!({"call_type":"acompletion","team_id":"team-1","api_key":"key-1",
                "session_id":"agent","status":"failure","model":"gpt","spend":0.3,"total_tokens":70})),
            spend_row("l1", start + 6_000, json!({"call_type":"acompletion","team_id":"team-1","api_key":"key-1",
                "status":"success","model":"gpt","spend":3.0,"total_tokens":40})),
            spend_row("l2", start + 500, json!({"call_type":"acompletion","team_id":"team-2","api_key":"key-2",
                "status":"","model":"gpt","spend":0.05,"total_tokens":5})),
            spend_row("k1", start + 7_000, json!({"call_type":"acompletion","team_id":"team-2","api_key":"key-2",
                "session_id":"chat","status":"success","model":"gpt","spend":0.2,"total_tokens":25})),
        ])
        .await;
    seeded
}

#[rstest]
#[tokio::test]
async fn session_page_shows_each_session_once_by_its_representative(
    #[future(awt)] sessions: Sessions,
) {
    let page = sessions
        .page(SpendLogSessionPage {
            sessions: sessions.filter(),
            limit: 1000,
            ..SpendLogSessionPage::default()
        })
        .await;
    assert_eq!(
        ids(&page),
        ["req-k1", "req-l1", "req-g1", "req-s2", "req-l2"]
    );
    assert_eq!(sessions.count(sessions.filter()).await, 5);
    let agent = &page[2];
    assert_eq!(integer(&agent["last_activity_ms"]), sessions.start + 5_000);
    assert_eq!(integer(&agent["start_ms"]), sessions.start + 2_000);
    assert_eq!(agent.get("start_time"), None);
    assert_eq!(agent["session_id"], "agent");
    sessions.database.close().await;
}

#[rstest]
#[tokio::test]
async fn session_holding_only_mcp_calls_is_shown_by_its_newest_call(
    #[future(awt)] sessions: Sessions,
) {
    sessions
        .insert(vec![
            spend_row(
                "t1",
                sessions.start + 8_000,
                json!({"call_type":"list_mcp_tools","team_id":"team-1",
                "api_key":"key-1","session_id":"tools","status":"success"}),
            ),
            spend_row(
                "t2",
                sessions.start + 8_500,
                json!({"call_type":"call_mcp_tool","team_id":"team-1",
                "api_key":"key-1","session_id":"tools","status":"success"}),
            ),
        ])
        .await;
    let page = sessions
        .page(SpendLogSessionPage {
            sessions: sessions.filter(),
            limit: 1,
            ..SpendLogSessionPage::default()
        })
        .await;
    assert_eq!(ids(&page), ["req-t2"]);
    sessions.database.close().await;
}

#[rstest]
#[tokio::test]
async fn request_stored_twice_is_one_request_of_its_session(#[future(awt)] sessions: Sessions) {
    sessions
        .insert(vec![
            spend_row(
                "s2",
                sessions.start + 3_000,
                json!({"call_type":"acompletion","team_id":"team-1","api_key":"key-1",
                "session_id":"chat","status":"failure","model":"claude","spend":2.0,
                "prompt_tokens":20,"completion_tokens":10,"total_tokens":30}),
            ),
            spend_row(
                "l1",
                sessions.start + 6_000,
                json!({"call_type":"acompletion","team_id":"team-1","api_key":"key-1",
                "status":"success","model":"gpt","spend":3.0,"total_tokens":40}),
            ),
        ])
        .await;
    let page = sessions
        .page(SpendLogSessionPage {
            sessions: sessions.filter(),
            limit: 1000,
            ..SpendLogSessionPage::default()
        })
        .await;
    assert_eq!(
        ids(&page),
        ["req-k1", "req-l1", "req-g1", "req-s2", "req-l2"]
    );
    assert_eq!(sessions.count(sessions.filter()).await, 5);
    assert_eq!(integer(&page[3]["session_total_count"]), 3);
    assert_eq!(page[3]["session_total_spend"], json!(3.5));
    assert_eq!(integer(&page[1]["session_total_count"]), 1);
    assert_eq!(page[1]["session_total_spend"].as_f64(), Some(3.0));
    sessions.database.close().await;
}

#[rstest]
#[tokio::test]
async fn session_pages_follow_each_other_without_overlap(#[future(awt)] sessions: Sessions) {
    let first = sessions
        .page(SpendLogSessionPage {
            sessions: sessions.filter(),
            limit: 2,
            ..SpendLogSessionPage::default()
        })
        .await;
    let by_cursor = sessions.page(after(&first[1], sessions.filter(), 2)).await;
    let by_number = sessions
        .page(SpendLogSessionPage {
            sessions: sessions.filter(),
            limit: 2,
            offset: 2,
            ..SpendLogSessionPage::default()
        })
        .await;
    let last = sessions
        .page(after(&by_cursor[1], sessions.filter(), 2))
        .await;
    assert_eq!(ids(&first), ["req-k1", "req-l1"]);
    assert_eq!(ids(&by_cursor), ["req-g1", "req-s2"]);
    assert_eq!(ids(&by_number), ["req-g1", "req-s2"]);
    assert_eq!(ids(&last), ["req-l2"]);
    sessions.database.close().await;
}

#[rstest]
#[tokio::test]
async fn oldest_first_session_pages_continue_after_the_cursor(#[future(awt)] sessions: Sessions) {
    let read_page = async |page: SpendLogSessionPage| {
        sessions.page_in::<SpendLogSessionsOldestFirst>(page).await
    };
    let first = read_page(SpendLogSessionPage {
        sessions: sessions.filter(),
        limit: 2,
        ..SpendLogSessionPage::default()
    })
    .await;
    let rest = read_page(after(&first[1], sessions.filter(), 1000)).await;
    assert_eq!(ids(&first), ["req-l2", "req-s2"]);
    assert_eq!(ids(&rest), ["req-g1", "req-l1", "req-k1"]);
    sessions.database.close().await;
}

#[rstest]
#[case::summed_spend_of_the_session("spend", &["req-s2", "req-l1", "req-g1", "req-k1", "req-l2"])]
#[case::tokens_of_the_representative("total_tokens", &["req-g1", "req-l1", "req-s2", "req-k1", "req-l2"])]
#[case::model_of_the_representative_then_session_key("model", &["req-l2", "req-l1", "req-k1", "req-g1", "req-s2"])]
#[tokio::test]
async fn session_page_sorts_sessions(
    #[future(awt)] sessions: Sessions,
    #[case] sort_by: &str,
    #[case] expected: &[&str],
) {
    let mut filter = sessions.filter();
    filter.filter.sort_by = sort_by.into();
    let page = sessions
        .page(SpendLogSessionPage {
            sessions: filter,
            limit: 1000,
            ..SpendLogSessionPage::default()
        })
        .await;
    assert_eq!(ids(&page), expected);
    sessions.database.close().await;
}

#[rstest]
#[case::failed_representative("failure", &["req-s2"])]
#[case::success_includes_a_representative_without_status("success", &["req-k1", "req-l1", "req-g1", "req-l2"])]
#[tokio::test]
async fn session_status_reads_the_representative_not_each_request(
    #[future(awt)] sessions: Sessions,
    #[case] status: &str,
    #[case] expected: &[&str],
) {
    let mut filter = sessions.filter();
    filter.session_status = status.into();
    let page = sessions
        .page(SpendLogSessionPage {
            sessions: SessionFilter {
                session_status: status.into(),
                ..sessions.filter()
            },
            limit: 1000,
            ..SpendLogSessionPage::default()
        })
        .await;
    assert_eq!(ids(&page), expected);
    assert_eq!(sessions.count(filter).await, expected.len() as u64);
    sessions.database.close().await;
}

#[rstest]
#[tokio::test]
async fn session_is_represented_by_a_request_the_filter_keeps(#[future(awt)] sessions: Sessions) {
    let mut filter = sessions.filter();
    filter.filter.has_model = 1;
    filter.filter.model = "gpt".into();
    filter.filter.has_api_key = 1;
    filter.filter.api_key = "key-1".into();
    let page = sessions
        .page(SpendLogSessionPage {
            sessions: filter,
            limit: 1000,
            ..SpendLogSessionPage::default()
        })
        .await;
    assert_eq!(ids(&page), ["req-l1", "req-g1", "req-s1"]);
    sessions.database.close().await;
}

#[rstest]
#[tokio::test]
async fn session_totals_add_up_the_requests_inside_the_window(#[future(awt)] sessions: Sessions) {
    let page = sessions
        .page(SpendLogSessionPage {
            sessions: sessions.filter(),
            limit: 1000,
            ..SpendLogSessionPage::default()
        })
        .await;
    let (agent, chat) = (&page[2], &page[3]);
    assert_eq!(chat["request_id"], "req-s2");
    assert_eq!(integer(&chat["session_total_count"]), 3);
    assert_eq!(chat["session_total_spend"], json!(3.5));
    assert_eq!(integer(&chat["session_total_duration_ms"]), 750);
    assert_eq!(integer(&chat["mcp_tool_call_count"]), 1);
    assert_eq!(chat["mcp_tool_call_spend"], json!(0.5));
    assert_eq!(integer(&chat["session_cache_hit_count"]), 1);
    assert_eq!(integer(&chat["session_llm_count"]), 2);
    assert_eq!(integer(&chat["session_agent_count"]), 0);
    assert_eq!(integer(&chat["session_total_prompt_tokens"]), 30);
    assert_eq!(integer(&chat["session_total_completion_tokens"]), 15);
    assert_eq!(integer(&chat["session_total_tokens"]), 45);
    assert_eq!(chat["session_models"], json!(["claude", "gpt"]));
    assert_eq!(integer(&agent["session_agent_count"]), 2);
    assert_eq!(integer(&agent["session_llm_count"]), 1);
    assert_eq!(integer(&agent["mcp_tool_call_count"]), 0);
    assert_eq!(integer(&page[0]["session_total_count"]), 1);
    assert_eq!(chat.get("session_model_set"), None);
    sessions.database.close().await;
}

#[rstest]
#[tokio::test]
async fn session_totals_add_up_the_requests_the_filter_keeps_and_count_every_request(
    #[future(awt)] sessions: Sessions,
) {
    let mut filter = sessions.filter();
    filter.filter.has_model = 1;
    filter.filter.model = "gpt".into();
    filter.filter.session_id = "chat".into();
    filter.filter.has_api_key = 1;
    filter.filter.api_key = "key-1".into();
    let page = sessions
        .page(SpendLogSessionPage {
            sessions: filter,
            limit: 1000,
            ..SpendLogSessionPage::default()
        })
        .await;
    assert_eq!(ids(&page), ["req-s1"]);
    assert_eq!(integer(&page[0]["session_total_count"]), 3);
    assert_eq!(page[0]["session_total_spend"].as_f64(), Some(1.0));
    assert_eq!(page[0]["session_models"], json!(["gpt"]));
    assert_eq!(
        integer(&page[0]["last_activity_ms"]),
        sessions.start + 1_000
    );
    sessions.database.close().await;
}

#[rstest]
#[tokio::test]
async fn sessions_sorted_by_spend_follow_the_spend_each_row_shows(
    #[future(awt)] sessions: Sessions,
) {
    let mut filter = sessions.filter();
    filter.filter.sort_by = "spend".into();
    let page = sessions
        .page(SpendLogSessionPage {
            sessions: filter,
            limit: 1000,
            ..SpendLogSessionPage::default()
        })
        .await;
    let shown: Vec<f64> = page
        .iter()
        .map(|row| row["session_total_spend"].as_f64().unwrap())
        .collect();
    assert_eq!(shown, [3.5, 3.0, 0.5, 0.2, 0.05]);
    sessions.database.close().await;
}

#[rstest]
#[tokio::test]
async fn session_models_stop_at_eleven_in_name_order(#[future(awt)] sessions: Sessions) {
    sessions
        .insert(
            (0..13)
                .map(|index| {
                    spend_row(
                        &format!("m{index:02}"),
                        sessions.start + 9_000 + index,
                        json!({"call_type":"acompletion","team_id":"team-1","api_key":"key-1",
                            "session_id":"models","status":"success","model":format!("model-{:02}", 12 - index)}),
                    )
                })
                .collect(),
        )
        .await;
    let page = sessions
        .page(SpendLogSessionPage {
            sessions: sessions.filter(),
            limit: 1,
            ..SpendLogSessionPage::default()
        })
        .await;
    let expected: Vec<String> = (0..11).map(|index| format!("model-{index:02}")).collect();
    assert_eq!(page[0]["session_models"], json!(expected));
    sessions.database.close().await;
}

#[rstest]
#[tokio::test]
async fn picked_sessions_are_the_rows_the_page_shows_for_them(#[future(awt)] sessions: Sessions) {
    let mut page = sessions
        .page(SpendLogSessionPage {
            sessions: sessions.filter(),
            limit: 1000,
            ..SpendLogSessionPage::default()
        })
        .await;
    page.sort_by_key(|row| row["request_id"].as_str().unwrap().to_owned());
    let picked = sessions
        .picked(
            sessions.filter(),
            &[
                ("chat", "key-1"),
                ("chat", "key-2"),
                ("agent", "key-1"),
                ("req-l1", "key-1"),
                ("req-l2", "key-2"),
            ],
        )
        .await;
    assert_eq!(picked, page);
    sessions.database.close().await;
}

#[rstest]
#[case::session_under_one_of_its_keys(&[("chat", "key-2")], &["req-k1"])]
#[case::session_and_key_named_in_different_pairs(&[("chat", "key-3"), ("other", "key-1")], &[])]
#[case::request_without_a_session(&[("req-l1", "key-1")], &["req-l1"])]
#[case::request_inside_a_session_is_not_a_session(&[("req-s2", "key-1")], &[])]
#[case::session_outside_the_window(&[("before", "key-1")], &[])]
#[tokio::test]
async fn picked_sessions_are_named_by_session_and_key(
    #[future(awt)] sessions: Sessions,
    #[case] pairs: &[(&str, &str)],
    #[case] expected: &[&str],
) {
    sessions
        .insert(vec![spend_row(
            "b1",
            sessions.start - 1_000,
            json!({"call_type":"acompletion","team_id":"team-1","api_key":"key-1",
            "session_id":"before","status":"success"}),
        )])
        .await;
    let picked = sessions.picked(sessions.filter(), pairs).await;
    assert_eq!(ids(&picked), expected);
    sessions.database.close().await;
}

#[rstest]
#[tokio::test]
async fn picked_session_counts_a_request_stored_twice_once(#[future(awt)] sessions: Sessions) {
    sessions
        .insert(vec![spend_row(
            "s2",
            sessions.start + 3_000,
            json!({"call_type":"acompletion","team_id":"team-1","api_key":"key-1",
            "session_id":"chat","status":"failure","model":"claude","spend":2.0,
            "prompt_tokens":20,"completion_tokens":10,"total_tokens":30}),
        )])
        .await;
    let picked = sessions
        .picked(sessions.filter(), &[("chat", "key-1")])
        .await;
    assert_eq!(ids(&picked), ["req-s2"]);
    assert_eq!(integer(&picked[0]["session_total_count"]), 3);
    assert_eq!(picked[0]["session_total_spend"], json!(3.5));
    sessions.database.close().await;
}

#[rstest]
#[tokio::test]
async fn picked_session_is_totalled_over_the_requests_the_filter_keeps(
    #[future(awt)] sessions: Sessions,
) {
    let mut filter = sessions.filter();
    filter.filter.has_model = 1;
    filter.filter.model = "gpt".into();
    let picked = sessions.picked(filter, &[("chat", "key-1")]).await;
    assert_eq!(ids(&picked), ["req-s1"]);
    assert_eq!(integer(&picked[0]["session_total_count"]), 3);
    assert_eq!(picked[0]["session_total_spend"].as_f64(), Some(1.0));
    assert_eq!(
        integer(&picked[0]["last_activity_ms"]),
        sessions.start + 1_000
    );
    sessions.database.close().await;
}

#[rstest]
#[tokio::test]
async fn picked_session_holds_a_request_named_like_it(#[future(awt)] sessions: Sessions) {
    sessions
        .insert(vec![spend_row(
            "twin",
            sessions.start + 9_000,
            json!({"call_type":"acompletion","team_id":"team-1","api_key":"key-1",
            "session_id":"req-l1","status":"success","spend":1.0}),
        )])
        .await;
    let page = sessions
        .page(SpendLogSessionPage {
            sessions: sessions.filter(),
            limit: 1,
            ..SpendLogSessionPage::default()
        })
        .await;
    let picked = sessions
        .picked(sessions.filter(), &[("req-l1", "key-1")])
        .await;
    assert_eq!(picked, page);
    assert_eq!(integer(&picked[0]["session_total_count"]), 2);
    sessions.database.close().await;
}

#[rstest]
#[tokio::test]
async fn session_a_filter_keeps_one_request_of_is_counted_whole_by_name_inside_the_window(
    #[future(awt)] sessions: Sessions,
) {
    let mut filter = sessions.filter();
    filter.filter.has_model = 1;
    filter.filter.model = "claude".into();
    let page = sessions
        .page(SpendLogSessionPage {
            sessions: filter,
            limit: 1000,
            ..SpendLogSessionPage::default()
        })
        .await;
    assert_eq!(ids(&page), ["req-s2"]);
    assert_eq!(integer(&page[0]["session_total_count"]), 3);
    assert_eq!(page[0]["session_total_spend"].as_f64(), Some(2.0));
    sessions.database.close().await;
}

async fn session_requests(sessions: &Sessions, session_id: &str, offset: u64) -> Vec<Value> {
    rows(
        &read::<SpendLogsOfSession>(
            &sessions.database.client,
            &sessions.database.config,
            &SpendLogSessionRequests {
                session_id: session_id.into(),
                start_ms: 0,
                end_ms: sessions.start + 86_400_000,
                limit: 2,
                offset,
            },
        )
        .await
        .unwrap(),
    )
}

async fn session_request_count(sessions: &Sessions, session_id: &str, limit: u64) -> u64 {
    total(
        &read::<SpendLogsOfSessionCount>(
            &sessions.database.client,
            &sessions.database.config,
            &SpendLogSessionRequestCount {
                session_id: session_id.into(),
                start_ms: 0,
                end_ms: sessions.start + 86_400_000,
                limit,
            },
        )
        .await
        .unwrap(),
    )
}

#[rstest]
#[case::first_page("chat", 0, &["req-k1", "req-s3"])]
#[case::later_page("chat", 2, &["req-s2", "req-s1"])]
#[case::last_page_reaches_before_the_logs_page_window("chat", 4, &["req-s0"])]
#[case::name_is_exact_not_a_substring("cha", 0, &[])]
#[tokio::test]
async fn session_drawer_reads_every_request_of_the_session_newest_first(
    #[future(awt)] sessions: Sessions,
    #[case] session_id: &str,
    #[case] offset: u64,
    #[case] expected: &[&str],
) {
    sessions
        .insert(vec![spend_row(
            "s2",
            sessions.start + 3_000,
            json!({"call_type":"acompletion","team_id":"team-1","api_key":"key-1",
            "session_id":"chat","status":"failure","model":"claude","spend":2.0}),
        )])
        .await;
    assert_eq!(
        ids(&session_requests(&sessions, session_id, offset).await),
        expected
    );
    sessions.database.close().await;
}

#[rstest]
#[case::every_request_stored_twice_counted_once("chat", 100, 5)]
#[case::stops_at_the_cap("chat", 3, 3)]
#[case::unknown_session("cha", 100, 0)]
#[tokio::test]
async fn session_drawer_count_stops_at_its_cap(
    #[future(awt)] sessions: Sessions,
    #[case] session_id: &str,
    #[case] limit: u64,
    #[case] expected: u64,
) {
    sessions
        .insert(vec![spend_row(
            "s1",
            sessions.start + 1_000,
            json!({"call_type":"acompletion","team_id":"team-1","api_key":"key-1",
            "session_id":"chat","status":"success","model":"gpt","spend":1.0}),
        )])
        .await;
    assert_eq!(
        session_request_count(&sessions, session_id, limit).await,
        expected
    );
    sessions.database.close().await;
}

/// The drawer finds a session's rows through the `session_id` skip index instead of scanning
/// the table, so it reads the few granules that hold them.
#[rstest]
#[tokio::test]
async fn session_drawer_reads_only_the_granules_that_hold_the_session(
    #[future(awt)] database: Database,
) {
    ensure_schema(&database.client, &database.config)
        .await
        .unwrap();
    let name = database.config.storage().database().to_owned();
    database
        .execute(&format!(
            "INSERT INTO `{name}`.spend_logs (request_id, team_id, api_key, session_id, \
             start_time, end_time) SELECT concat('req-', toString(number)), 'team-1', 'key-1', \
             if(number IN (100, 150000), 'needle', concat('hay-', toString(number))), \
             now64(3) - toIntervalSecond(number), now64(3) - toIntervalSecond(number) \
             FROM numbers(200000)"
        ))
        .await;
    let page = rows(
        &read::<SpendLogsOfSession>(
            &database.client,
            &database.config,
            &SpendLogSessionRequests {
                session_id: "needle".into(),
                start_ms: 0,
                end_ms: i64::from(i32::MAX) * 1_000,
                limit: 50,
                offset: 0,
            },
        )
        .await
        .unwrap(),
    );
    assert_eq!(ids(&page), ["req-100", "req-150000"]);
    database.execute("SYSTEM FLUSH LOGS").await;
    let read = database
        .read(&format!(
            "SELECT read_rows FROM system.query_log WHERE type = 'QueryFinish' \
             AND has(databases, '{name}') AND query LIKE '%ORDER BY start_time DESC, request_id ASC%' \
             ORDER BY event_time_microseconds DESC LIMIT 1"
        ))
        .await;
    assert!(
        integer(&read["data"][0]["read_rows"]) < 200_000 / 4,
        "{read}"
    );
    database.close().await;
}

/// A page of a thousand sessions reads them by name through the `session_id` skip index, which
/// rules out most granules even when that many names are asked for at once.
#[rstest]
#[tokio::test]
async fn page_of_a_thousand_sessions_reads_a_small_part_of_the_table(
    #[future(awt)] database: Database,
) {
    const ROWS: u64 = 2_000_000;
    ensure_schema(&database.client, &database.config)
        .await
        .unwrap();
    let name = database.config.storage().database().to_owned();
    database
        .execute(&format!(
            "INSERT INTO `{name}`.spend_logs (request_id, team_id, api_key, session_id, \
             start_time, end_time) SELECT concat('req-', toString(number)), 'team-1', 'key-1', \
             concat(if(number < 1000, 'target-', 'hay-'), toString(number)), \
             now64(3) - toIntervalMillisecond(number * 30), \
             now64(3) - toIntervalMillisecond(number * 30) FROM numbers({ROWS})"
        ))
        .await;
    let targets: Vec<String> = (0..1000).map(|index| format!("target-{index}")).collect();
    let pairs: Vec<(&str, &str)> = targets
        .iter()
        .map(|target| (target.as_str(), "key-1"))
        .collect();
    let sessions = Sessions { database, start: 0 };
    let picked = sessions
        .picked_by(
            SessionFilter {
                filter: SpendLogFilter {
                    start_ms: 0,
                    end_ms: i64::from(i32::MAX) * 1_000,
                    ..SpendLogFilter::default()
                },
                ..SessionFilter::default()
            },
            &pairs,
            &[],
        )
        .await;
    assert_eq!(picked.len(), 1000);
    sessions.database.execute("SYSTEM FLUSH LOGS").await;
    let read = sessions
        .database
        .read(&format!(
            "SELECT read_rows FROM system.query_log WHERE type = 'QueryFinish' \
             AND has(databases, '{name}') AND query LIKE '%arrayZip%' \
             ORDER BY event_time_microseconds DESC LIMIT 1"
        ))
        .await;
    assert!(
        integer(&read["data"][0]["read_rows"]) < ROWS as i64 / 4,
        "{read}"
    );
    sessions.database.close().await;
}

/// More sessions than a URL can name, each under its own key, read whole by name.
#[rstest]
#[tokio::test]
async fn page_of_hundreds_of_sessions_is_read_whole_by_name(#[future(awt)] sessions: Sessions) {
    const MANY: usize = 700;
    sessions
        .insert(
            (0..MANY)
                .map(|index| {
                    spend_row(
                        &format!("many-{index:04}"),
                        sessions.start + 9_000,
                        json!({"call_type":"acompletion","team_id":"team-3",
                            "api_key":format!("{index:064x}"),
                            "session_id":format!("session-{index:032}"),"status":"success"}),
                    )
                })
                .collect(),
        )
        .await;
    let page = sessions
        .page(SpendLogSessionPage {
            sessions: sessions.filter(),
            limit: 1000,
            ..SpendLogSessionPage::default()
        })
        .await;
    assert_eq!(page.len(), MANY + 5);
    assert_eq!(
        page.iter()
            .filter(|row| integer(&row["session_total_count"]) == 1)
            .count(),
        MANY + 3
    );
    sessions.database.close().await;
}

#[derive(serde::Serialize)]
struct NoParameters {}

/// A read that runs for longer than any test waits for it.
struct Endless;

impl Query for Endless {
    type Params = NoParameters;
    type Row = Value;

    const SQL: &'static str =
        "SELECT count() FROM numbers_mt(1000000000000) WHERE NOT ignore(sipHash64(number))";
}

#[rstest]
#[tokio::test]
async fn read_the_caller_gives_up_on_stops_running_in_clickhouse(
    #[future(awt)] database: Database,
) {
    ensure_schema(&database.client, &database.config)
        .await
        .unwrap();
    let abandoned = tokio::time::timeout(
        Duration::from_millis(1_500),
        read::<Endless>(&database.client, &database.config, &NoParameters {}),
    )
    .await;
    assert!(abandoned.is_err());
    let running = async || {
        integer(
            &database
                .read(
                    "SELECT count() AS total FROM system.processes \
                     WHERE query LIKE '%numbers_mt(1000000000000)%' \
                     AND query NOT LIKE '%system.processes%'",
                )
                .await["data"][0]["total"],
        )
    };
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while running().await != 0 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    assert_eq!(running().await, 0);
    database.close().await;
}

const DENSE_ROWS: usize = 30_000;
const DENSE_STEP_MS: i64 = 7;
const DENSE_MODELS: [&str; 3] = ["claude", "gemini", "gpt"];

struct DenseRow {
    id: String,
    start: i64,
    end: i64,
    first_token: Option<i64>,
    spend_units: i64,
    total_tokens: i64,
    model: &'static str,
}

impl DenseRow {
    fn new(index: usize, window_start: i64) -> Self {
        let mix = |salt: u64| {
            let seed = (index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (salt << 56);
            let mixed = (seed ^ (seed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            ((mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB) >> 33) as i64
        };
        let start = window_start + (index / 2) as i64 * DENSE_STEP_MS;
        let duration = 200 + mix(1) % 3_800;
        let end = start + duration;
        Self {
            id: format!("req-{index:06}"),
            start,
            end,
            first_token: match index % 11 {
                0 => None,
                1 => Some(end),
                _ => Some(start + 1 + mix(2) % (duration - 1)),
            },
            spend_units: mix(3) % 2_000,
            total_tokens: 6 + mix(4) % 795,
            model: DENSE_MODELS[(mix(5) % 3) as usize],
        }
    }

    fn insert(&self) -> BTreeMap<String, Value> {
        let mut row = spend_row(
            self.id.trim_start_matches("req-"),
            self.start,
            json!({"call_type":"acompletion","team_id":"team-1","api_key":"key-1","status":"success",
                "model":self.model,"spend":self.spend_units as f64 / 1024.0,
                "total_tokens":self.total_tokens,"end_time":self.end}),
        );
        row.extend(
            self.first_token
                .map(|at| ("completion_start_time".to_owned(), json!(at))),
        );
        row
    }

    /// Whether the row has no time to first token, then the number and the model `sort_by` reads.
    fn sort_key(&self, sort_by: &str) -> (bool, i64, &'static str) {
        match sort_by {
            "spend" => (false, self.spend_units, ""),
            "total_tokens" => (false, self.total_tokens, ""),
            "endTime" => (false, self.end, ""),
            "request_duration_ms" => (false, self.end - self.start, ""),
            "ttft_ms" => (
                self.first_token.is_none_or(|at| at == self.end),
                self.first_token.unwrap_or(0) - self.start,
                "",
            ),
            "model" => (false, 0, self.model),
            _ => (false, self.start, ""),
        }
    }
}

/// A database holding one team's requests, two to a start time, written as one part of
/// `DENSE_ROWS` rows.
struct Dense {
    database: Database,
    rows: Vec<DenseRow>,
}

impl Dense {
    fn window(&self, sort_by: &str) -> SpendLogFilter {
        SpendLogFilter {
            start_ms: self.rows[0].start,
            end_ms: self.rows[self.rows.len() - 1].start,
            sort_by: sort_by.into(),
            ..SpendLogFilter::default()
        }
    }

    /// The request ids of one page in the order `order` gives two rows in the ascending sort.
    fn expected(
        &self,
        descending: bool,
        offset: u64,
        limit: u64,
        order: impl Fn(&DenseRow, &DenseRow, bool) -> std::cmp::Ordering,
    ) -> Vec<&str> {
        let mut sorted = self.rows.iter().collect::<Vec<_>>();
        sorted.sort_by(|left, right| order(left, right, descending));
        sorted
            .into_iter()
            .skip(offset as usize)
            .take(limit as usize)
            .map(|row| row.id.as_str())
            .collect()
    }
}

fn directed(ordering: std::cmp::Ordering, descending: bool) -> std::cmp::Ordering {
    if descending {
        ordering.reverse()
    } else {
        ordering
    }
}

#[fixture]
async fn dense(#[future(awt)] database: Database) -> Dense {
    let window_start =
        (OffsetDateTime::now_utc().unix_timestamp_nanos() / 1_000_000) as i64 - 3_600_000;
    ensure_schema(&database.client, &database.config)
        .await
        .unwrap();
    let storage = database.config.storage();
    let rows = (0..DENSE_ROWS)
        .map(|index| DenseRow::new(index, window_start))
        .collect::<Vec<_>>();
    insert_rows(
        &database.client,
        storage.writer(),
        storage.database(),
        rows.iter().map(DenseRow::insert).collect(),
    )
    .await
    .unwrap();
    Dense { database, rows }
}

#[rstest]
#[tokio::test]
async fn spend_log_page_deep_in_large_parts_follows_the_sort(
    #[future(awt)] dense: Dense,
    #[values(
        "startTime",
        "spend",
        "total_tokens",
        "endTime",
        "request_duration_ms",
        "model",
        "ttft_ms"
    )]
    sort_by: &str,
    #[values(true, false)] descending: bool,
) {
    let offset = 4_950;
    let page = SpendLogPage {
        filter: dense.window(sort_by),
        limit: 50,
        offset,
    };
    let (client, config) = (&dense.database.client, &dense.database.config);
    let body = if descending {
        read::<SpendLogsNewestFirst>(client, config, &page).await
    } else {
        read::<SpendLogsOldestFirst>(client, config, &page).await
    }
    .unwrap();
    let expected = dense.expected(descending, offset, 50, |left, right, descending| {
        let (left_key, right_key) = (left.sort_key(sort_by), right.sort_key(sort_by));
        left_key
            .0
            .cmp(&right_key.0)
            .then(directed(
                (left_key.1, left_key.2, left.start).cmp(&(right_key.1, right_key.2, right.start)),
                descending,
            ))
            .then(left.id.cmp(&right.id))
    });
    assert_eq!(request_ids(&body), expected);
    dense.database.close().await;
}

#[rstest]
#[tokio::test]
async fn session_page_deep_in_large_parts_follows_the_sort(
    #[future(awt)] dense: Dense,
    #[values(
        "startTime",
        "spend",
        "total_tokens",
        "endTime",
        "request_duration_ms",
        "model",
        "ttft_ms"
    )]
    sort_by: &str,
    #[values(true, false)] descending: bool,
) {
    let offset = 4_950;
    let page = SpendLogSessionPage {
        sessions: SessionFilter {
            filter: dense.window(sort_by),
            ..SessionFilter::default()
        },
        limit: 50,
        offset,
        ..SpendLogSessionPage::default()
    };
    let (client, config) = (&dense.database.client, &dense.database.config);
    let body = if descending {
        read::<SpendLogSessionsNewestFirst>(client, config, &page).await
    } else {
        read::<SpendLogSessionsOldestFirst>(client, config, &page).await
    }
    .unwrap();
    let expected = dense.expected(descending, offset, 50, |left, right, descending| {
        let (left_key, right_key) = (left.sort_key(sort_by), right.sort_key(sort_by));
        left_key.0.cmp(&right_key.0).then(directed(
            (left_key.1, left_key.2, &left.id).cmp(&(right_key.1, right_key.2, &right.id)),
            descending,
        ))
    });
    let picked: Vec<String> = rows(&body)
        .iter()
        .map(|pick| pick["session_key"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(picked, expected);
    dense.database.close().await;
}
