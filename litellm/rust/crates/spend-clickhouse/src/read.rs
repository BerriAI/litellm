//! Bounded reads of `spend_logs` for the proxy Logs page: one page of rows, a capped count of
//! the same filter, and the stored prompt and response of one request.
//!
//! Every statement is static. A filter the caller leaves unset is sent with its `has_*` flag at 0,
//! or as its empty value (`''` or `[]`) where it has no flag, which the shared `WHERE` reads as
//! "match every row". A flagged filter sent blank matches the rows whose column is empty.
//!
//! `spend_logs` is a `ReplacingMergeTree`, so a request its writer retried is stored twice until
//! the parts merge. The page and the count read `FINAL` to see each request once.
//!
//! `used_client_oauth_token` is the one filter that parses `metadata`, so it costs a read of that
//! column for every row the other filters leave.

use litellm_http::Client;
use litellm_storage_clickhouse::{Query, ReadLimits, fetch_json};
use serde::{Deserialize, Serialize};

use crate::{Config, Error};

const PAGE_RESPONSE_BYTES: usize = 32 * 1024 * 1024;

/// The Logs page filter. Timestamps are unix milliseconds and both window bounds are inclusive.
#[derive(Debug, Default, Deserialize, Serialize)]
pub struct SpendLogFilter {
    pub start_ms: i64,
    pub end_ms: i64,
    pub has_api_key: u8,
    pub api_key: String,
    pub has_team_id: u8,
    pub team_id: String,
    pub has_user_id: u8,
    pub user_id: String,
    /// Matches a row by its `request_id` or its `litellm_call_id`.
    pub request_id: String,
    pub has_model: u8,
    pub model: String,
    pub has_model_id: u8,
    pub model_id: String,
    pub has_model_group: u8,
    pub model_group: String,
    pub has_end_user: u8,
    pub end_user: String,
    /// Matches a row by the alias of its key, or by its `api_key` being this value.
    pub has_key_alias: u8,
    pub key_alias: String,
    /// A case-sensitive substring of `session_id`, or the whole of it when `session_exact` is 1.
    pub session_id: String,
    pub session_exact: u8,
    /// `success` also matches rows written without a status.
    pub status: String,
    /// `hit`, `miss` or unset.
    pub cache_hit: String,
    /// A case-sensitive substring of a non-empty `error_str`.
    pub has_error_message: u8,
    pub error_message: String,
    pub has_min_spend: u8,
    pub min_spend: f64,
    pub has_max_spend: u8,
    pub max_spend: f64,
    pub excluded_api_keys: Vec<String>,
    /// The call types a span type names. Empty leaves the span type unfiltered.
    pub span_call_types: Vec<String>,
    /// 1 keeps the rows outside `span_call_types`, 0 the rows inside.
    pub span_excluded: u8,
    /// Matches a row whose `request_id`, `litellm_call_id`, `api_key`, `team_id`, `user`,
    /// `end_user`, `session_id` or `model_id` is this value.
    pub has_search: u8,
    pub search: String,
    /// 1 lets `search` find a row by its `request_id` outside the window.
    pub search_all_time: u8,
    /// `true` or `false`, as the writer stores `used_client_oauth_token` in `metadata`, or unset.
    pub used_client_oauth_token: String,
    /// `spend`, `total_tokens`, `endTime`, `request_duration_ms`, `model` or `ttft_ms`. Anything
    /// else sorts by start time alone.
    pub sort_by: String,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct SpendLogPage {
    #[serde(flatten)]
    pub filter: SpendLogFilter,
    pub limit: u64,
    pub offset: u64,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct SpendLogCount {
    #[serde(flatten)]
    pub filter: SpendLogFilter,
    /// The count stops here, so a wide window costs no more than this many matching rows.
    pub limit: u64,
}

/// One request by `request_id` at any time, or by `litellm_call_id` inside an inclusive window.
#[derive(Debug, Deserialize, Serialize)]
pub struct SpendLogLookup {
    pub request_id: String,
    pub start_ms: i64,
    pub end_ms: i64,
}

macro_rules! window {
    () => {
        "start_time >= fromUnixTimestamp64Milli({start_ms:Int64}) \
         AND start_time <= fromUnixTimestamp64Milli({end_ms:Int64})"
    };
}

/// The rows a read may touch: the window, or any time for a `search` that names a `request_id`.
macro_rules! scan_window {
    () => {
        concat!(
            "((",
            window!(),
            ") OR ({search_all_time:UInt8} = 1 AND request_id = {search:String}))"
        )
    };
}

macro_rules! filter {
    () => {
        concat!(
            scan_window!(),
            " AND ({has_team_id:UInt8} = 0 OR team_id = {team_id:String}) \
             AND ({has_api_key:UInt8} = 0 OR api_key = {api_key:String}) \
             AND ({has_user_id:UInt8} = 0 OR `user` = {user_id:String}) \
             AND ({request_id:String} = '' OR request_id = {request_id:String} \
                  OR litellm_call_id = {request_id:String}) \
             AND ({has_model:UInt8} = 0 OR model = {model:String}) \
             AND ({has_model_id:UInt8} = 0 OR model_id = {model_id:String}) \
             AND ({has_model_group:UInt8} = 0 OR model_group = {model_group:String}) \
             AND ({has_end_user:UInt8} = 0 OR end_user = {end_user:String}) \
             AND ({has_key_alias:UInt8} = 0 OR api_key = {key_alias:String} \
                  OR ({key_alias:String} != '' AND key_alias = {key_alias:String})) \
             AND ({session_id:String} = '' \
                  OR ({session_exact:UInt8} = 1 AND session_id = {session_id:String}) \
                  OR ({session_exact:UInt8} = 0 AND position(session_id, {session_id:String}) > 0)) \
             AND ({status:String} = '' OR status = {status:String} \
                  OR ({status:String} = 'success' AND status = '')) \
             AND ({cache_hit:String} = '' OR ({cache_hit:String} = 'hit' AND cache_hit) \
                  OR ({cache_hit:String} = 'miss' AND NOT cache_hit)) \
             AND ({has_error_message:UInt8} = 0 \
                  OR (error_str != '' AND position(error_str, {error_message:String}) > 0)) \
             AND ({has_min_spend:UInt8} = 0 OR spend >= {min_spend:Float64}) \
             AND ({has_max_spend:UInt8} = 0 OR spend <= {max_spend:Float64}) \
             AND NOT has({excluded_api_keys:Array(String)}, api_key) \
             AND (empty({span_call_types:Array(String)}) \
                  OR has({span_call_types:Array(String)}, call_type) != {span_excluded:UInt8}) \
             AND ({has_search:UInt8} = 0 OR request_id = {search:String} \
                  OR litellm_call_id = {search:String} OR api_key = {search:String} \
                  OR team_id = {search:String} OR `user` = {search:String} \
                  OR end_user = {search:String} OR session_id = {search:String} \
                  OR model_id = {search:String}) \
             AND ({used_client_oauth_token:String} = '' OR JSONExtractRaw(metadata, \
                  'used_client_oauth_token') = {used_client_oauth_token:String})"
        )
    };
}

/// One `ORDER BY` for every sort the Logs page offers. A row with no time to first token sorts
/// last in both directions, and start time then the sorting key break ties.
macro_rules! order {
    ($direction:literal) => {
        concat!(
            " ORDER BY ({sort_by:String} = 'ttft_ms' AND (completion_start_time IS NULL \
             OR completion_start_time = end_time)) ASC, \
             multiIf({sort_by:String} = 'spend', ifNull(spend, 0), \
             {sort_by:String} = 'total_tokens', toFloat64(total_tokens), \
             {sort_by:String} = 'endTime', toFloat64(toUnixTimestamp64Milli(end_time)), \
             {sort_by:String} = 'request_duration_ms', \
             toFloat64(toUnixTimestamp64Milli(end_time) - toUnixTimestamp64Milli(start_time)), \
             {sort_by:String} = 'ttft_ms', \
             toFloat64(ifNull(toUnixTimestamp64Milli(completion_start_time), 0) \
             - toUnixTimestamp64Milli(start_time)), 0.) ",
            $direction,
            ", if({sort_by:String} = 'model', model, '') ",
            $direction,
            ", start_time ",
            $direction,
            ", request_id ASC, team_id ASC"
        )
    };
}

/// The page's keys are picked first from the narrow sorting-key columns, then the wide columns
/// (`metadata` above all) are read for those keys only.
macro_rules! page {
    ($direction:literal) => {
        concat!(
            "SELECT request_id, litellm_call_id, call_type, api_key, spend, total_tokens, \
             prompt_tokens, completion_tokens, \
             toUnixTimestamp64Milli(start_time) AS start_ms, \
             toUnixTimestamp64Milli(end_time) AS end_ms, \
             toUnixTimestamp64Milli(completion_start_time) AS completion_start_ms, \
             model, model_id, model_group, custom_llm_provider, api_base, user, metadata, \
             cache_hit, request_tags, team_id, organization_id, end_user, session_id, status, \
             error_str \
             FROM spend_logs FINAL WHERE ",
            scan_window!(),
            " AND (team_id, start_time, request_id) IN (\
             SELECT team_id, start_time, request_id FROM spend_logs FINAL WHERE ",
            filter!(),
            order!($direction),
            " LIMIT {limit:UInt64} OFFSET {offset:UInt64})",
            order!($direction)
        )
    };
}

const PAGE_LIMITS: ReadLimits = ReadLimits {
    result_rows: 1000,
    response_bytes: PAGE_RESPONSE_BYTES,
    execution_seconds: 10,
};

pub struct SpendLogsNewestFirst;

impl Query for SpendLogsNewestFirst {
    type Params = SpendLogPage;
    type Row = serde_json::Value;

    const READ_LIMITS: ReadLimits = PAGE_LIMITS;
    const SQL: &'static str = page!("DESC");
}

pub struct SpendLogsOldestFirst;

impl Query for SpendLogsOldestFirst {
    type Params = SpendLogPage;
    type Row = serde_json::Value;

    const READ_LIMITS: ReadLimits = PAGE_LIMITS;
    const SQL: &'static str = page!("ASC");
}

pub struct SpendLogsCount;

impl Query for SpendLogsCount {
    type Params = SpendLogCount;
    type Row = serde_json::Value;

    const SQL: &'static str = concat!(
        "SELECT count() AS total FROM (SELECT 1 FROM spend_logs FINAL WHERE ",
        filter!(),
        " LIMIT {limit:UInt64})"
    );
}

pub struct SpendLogPayload;

impl Query for SpendLogPayload {
    type Params = SpendLogLookup;
    type Row = serde_json::Value;

    const READ_LIMITS: ReadLimits = ReadLimits {
        result_rows: 1,
        response_bytes: PAGE_RESPONSE_BYTES,
        execution_seconds: 10,
    };
    const SQL: &'static str = concat!(
        "SELECT request_id, messages, response FROM spend_logs \
         WHERE request_id = {request_id:String} OR (litellm_call_id = {request_id:String} AND ",
        window!(),
        ") ORDER BY request_id = {request_id:String} DESC, start_time DESC, end_time DESC LIMIT 1"
    );
}

/// Runs one of this module's queries on the reader connection and returns ClickHouse's JSON body.
pub async fn read<Q: Query>(
    client: &Client,
    config: &Config,
    params: &Q::Params,
) -> Result<String, Error> {
    Ok(fetch_json::<Q>(client, config.storage().reader(), params).await?)
}
