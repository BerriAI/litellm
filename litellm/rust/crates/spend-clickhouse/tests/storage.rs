use std::{collections::BTreeMap, time::Duration};

use litellm_http::Client;
use litellm_spend_clickhouse::{
    Config, Error, SpendLogCount, SpendLogFilter, SpendLogLookup, SpendLogPage, SpendLogPayload,
    SpendLogsCount, SpendLogsNewestFirst, SpendLogsOldestFirst, ensure_schema, insert_rows, read,
};
use litellm_storage_clickhouse::{execute_read, execute_statement};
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
            {"version":14,"copies":1},{"version":15,"copies":1},{"version":16,"copies":1}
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
#[case::max_spend(|filter: &mut SpendLogFilter| { filter.has_max_spend = 1; filter.max_spend = 1.0 }, &["req-d", "req-a"])]
#[case::zero_min_spend_drops_unknown_cost(
    |filter: &mut SpendLogFilter| filter.has_min_spend = 1,
    &["req-d", "req-b", "req-a"]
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
#[case::session_exact(
    |filter: &mut SpendLogFilter| { filter.session_exact = 1; filter.session_id = "sess-beta".into() },
    &["req-b"]
)]
#[case::session_exact_is_not_a_substring(
    |filter: &mut SpendLogFilter| { filter.session_exact = 1; filter.session_id = "beta".into() },
    &[]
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
