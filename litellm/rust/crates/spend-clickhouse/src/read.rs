//! Bounded reads of `spend_logs` for the proxy Logs page: one page of rows or of sessions, a
//! capped count of the same filter, and the stored prompt and response of one request.
//!
//! Every statement is static. A filter the caller leaves unset is sent with its `has_*` flag at 0,
//! or as its empty value (`''` or `[]`) where it has no flag, which the shared `WHERE` reads as
//! "match every row". A flagged filter sent blank matches the rows whose column is empty.
//!
//! `spend_logs` is a `ReplacingMergeTree`, so a request its writer retried is stored twice until
//! the parts merge. Every page and count reads `FINAL` to see each request once.
//!
//! A session is the requests that share a `session_id` and an `api_key`. A request without a
//! `session_id` is a session of its own. A page of sessions totals each session over the requests
//! the window and the filter keep, which are the requests the page is sorted by.
//!
//! A page of sessions is read in two statements. The first picks the page's sessions from the
//! narrow columns alone, which may be from a narrower window than the one asked of it, the newest
//! part of a large window. The second reads the picked sessions by name over the whole window,
//! finding their rows without `FINAL` first, where the `session_id` skip index applies, and
//! totals each one.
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
    /// A case-sensitive substring of `session_id`.
    pub session_id: String,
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

/// What a page of sessions adds to the filter. `filter.status` stays unset: a session is kept by
/// the status of the request that represents it, not by the status of each request in it.
#[derive(Debug, Default, Deserialize, Serialize)]
pub struct SessionFilter {
    #[serde(flatten)]
    pub filter: SpendLogFilter,
    /// `success` also matches a representative written without a status. Unset keeps every session.
    pub session_status: String,
    /// The latest of these represents its session, ahead of any other request.
    pub agent_call_types: Vec<String>,
    /// These represent a session only when it holds nothing else.
    pub mcp_call_types: Vec<String>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
pub struct SpendLogSessionPage {
    #[serde(flatten)]
    pub sessions: SessionFilter,
    /// 1 starts the page after the session the three `cursor_*` values name, in page order.
    pub has_cursor: u8,
    pub cursor_ms: i64,
    pub cursor_session: String,
    pub cursor_api_key: String,
    pub limit: u64,
    pub offset: u64,
}

#[derive(Debug, Default, Deserialize, Serialize)]
pub struct SpendLogSessionCount {
    #[serde(flatten)]
    pub sessions: SessionFilter,
    /// The count stops here, so a wide window reports no more than this many sessions.
    pub limit: u64,
}

/// The sessions to read whole: `picked_sessions[i]` under the key `picked_api_keys[i]`.
#[derive(Debug, Default, Deserialize, Serialize)]
pub struct SpendLogPickedSessions {
    #[serde(flatten)]
    pub sessions: SessionFilter,
    pub picked_sessions: Vec<String>,
    pub picked_api_keys: Vec<String>,
}

/// The requests of one session inside an inclusive window, newest first.
#[derive(Debug, Deserialize, Serialize)]
pub struct SpendLogSessionRequests {
    pub session_id: String,
    pub start_ms: i64,
    pub end_ms: i64,
    pub limit: u64,
    pub offset: u64,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct SpendLogSessionRequestCount {
    pub session_id: String,
    pub start_ms: i64,
    pub end_ms: i64,
    /// The count stops here, so a long session costs no more than this many requests.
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
             AND ({session_id:String} = '' OR position(session_id, {session_id:String}) > 0) \
             AND ({status:String} = '' OR status = {status:String} \
                  OR ({status:String} = 'success' AND status = '')) \
             AND ({cache_hit:String} = '' OR ({cache_hit:String} = 'hit' AND cache_hit) \
                  OR ({cache_hit:String} = 'miss' AND NOT cache_hit)) \
             AND ({has_error_message:UInt8} = 0 \
                  OR (error_str != '' AND position(error_str, {error_message:String}) > 0)) \
             AND ({has_min_spend:UInt8} = 0 OR ifNull(spend, 0) >= {min_spend:Float64}) \
             AND ({has_max_spend:UInt8} = 0 OR ifNull(spend, 0) <= {max_spend:Float64}) \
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
///
/// The model key of the other sorts is `materialize('')` because ClickHouse 26.9 returns the
/// wrong rows for a page thousands deep when a constant string sits between two sorting keys
/// that vary.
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
            ", if({sort_by:String} = 'model', model, materialize('')) ",
            $direction,
            ", start_time ",
            $direction,
            ", request_id ASC, team_id ASC"
        )
    };
}

macro_rules! columns {
    () => {
        "request_id, litellm_call_id, call_type, api_key, spend, total_tokens, \
         prompt_tokens, completion_tokens, \
         toUnixTimestamp64Milli(start_time) AS start_ms, \
         toUnixTimestamp64Milli(end_time) AS end_ms, \
         toUnixTimestamp64Milli(completion_start_time) AS completion_start_ms, \
         model, model_id, model_group, custom_llm_provider, api_base, user, metadata, \
         cache_hit, request_tags, team_id, organization_id, end_user, session_id, status, \
         error_str"
    };
}

/// The page's keys are picked first from the narrow sorting-key columns, then the wide columns
/// (`metadata` above all) are read for those keys only.
macro_rules! page {
    ($direction:literal) => {
        concat!(
            "SELECT ",
            columns!(),
            " FROM spend_logs FINAL WHERE ",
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

macro_rules! session_key {
    () => {
        "if(session_id = '', request_id, session_id)"
    };
}

/// Smallest first, the request that represents its session: the agent request that ended last,
/// else the newest request that is not an MCP call, else the newest request.
macro_rules! representative_order {
    () => {
        "(NOT has({agent_call_types:Array(String)}, call_type), \
         if(has({agent_call_types:Array(String)}, call_type), \
         -toUnixTimestamp64Milli(end_time), 0), \
         has({mcp_call_types:Array(String)}, call_type), \
         -toUnixTimestamp64Milli(start_time), request_id)"
    };
}

/// What `representative` holds of the request that represents a session: its key, its status,
/// and the values `session_order!` sorts the session by.
macro_rules! representative_fields {
    () => {
        "(team_id, start_time, request_id, status, \
         multiIf({sort_by:String} = 'total_tokens', toFloat64(total_tokens), \
         {sort_by:String} = 'endTime', toFloat64(toUnixTimestamp64Milli(end_time)), \
         {sort_by:String} = 'request_duration_ms', \
         toFloat64(toUnixTimestamp64Milli(end_time) - toUnixTimestamp64Milli(start_time)), \
         {sort_by:String} = 'ttft_ms', \
         toFloat64(ifNull(toUnixTimestamp64Milli(completion_start_time), 0) \
         - toUnixTimestamp64Milli(start_time)), 0.), \
         if({sort_by:String} = 'model', toString(model), ''), \
         completion_start_time IS NULL OR completion_start_time = end_time)"
    };
}

/// Sessions sort by their newest request by default and by `session_total_spend` for `spend`.
/// Every other sort reads the representative, as `order!` reads a request.
macro_rules! session_order {
    ($direction:literal) => {
        concat!(
            " ORDER BY ({sort_by:String} = 'ttft_ms' AND representative.7) ASC, \
             multiIf({sort_by:String} = 'spend', session_total_spend, {sort_by:String} = 'model', 0., \
             {sort_by:String} IN ('total_tokens', 'endTime', 'request_duration_ms', 'ttft_ms'), \
             representative.5, toFloat64(last_activity_ms)) ",
            $direction,
            ", representative.6 ",
            $direction,
            ", session_key ",
            $direction,
            ", session_api_key ",
            $direction
        )
    };
}

/// One row per session the filter leaves requests of, with only what the page is sorted, kept and
/// paged by. `$after` is the comparison that puts a session after the cursor in `$direction`.
macro_rules! sessions {
    ($direction:literal, $after:literal) => {
        concat!(
            "SELECT ",
            session_key!(),
            " AS session_key, api_key AS session_api_key, \
             toUnixTimestamp64Milli(max(start_time)) AS last_activity_ms, \
             sum(ifNull(spend, 0)) AS session_total_spend, argMin(",
            representative_fields!(),
            ", ",
            representative_order!(),
            ") AS representative FROM spend_logs FINAL WHERE ",
            filter!(),
            " GROUP BY session_key, session_api_key \
             HAVING ({session_status:String} = '' \
             OR if(representative.4 = '', 'success', representative.4) = {session_status:String}) \
             AND ({has_cursor:UInt8} = 0 OR (last_activity_ms, session_key, session_api_key) ",
            $after,
            " ({cursor_ms:Int64}, {cursor_session:String}, {cursor_api_key:String}))",
            session_order!($direction),
            " LIMIT {limit:UInt64} OFFSET {offset:UInt64}"
        )
    };
}

/// The named sessions, each with every request of it inside the window counted in
/// `session_total_count`, the requests the filter keeps added up in the other totals, and the
/// columns of the kept request that represents it. The rows that may belong to the sessions are
/// found without `FINAL`, where the `session_id` and `request_id` skip indexes apply, then only
/// those rows are read `FINAL`.
macro_rules! picked_sessions {
    () => {
        concat!(
            "SELECT representative.1 AS request_id, representative.2 AS litellm_call_id, \
             representative.3 AS call_type, representative.4 AS api_key, \
             representative.5 AS spend, representative.6 AS total_tokens, \
             representative.7 AS prompt_tokens, representative.8 AS completion_tokens, \
             toUnixTimestamp64Milli(representative.9) AS start_ms, \
             toUnixTimestamp64Milli(representative.10) AS end_ms, \
             toUnixTimestamp64Milli(representative.11) AS completion_start_ms, \
             representative.12 AS model, representative.13 AS model_id, \
             representative.14 AS model_group, representative.15 AS custom_llm_provider, \
             representative.16 AS api_base, representative.17 AS user, \
             representative.18 AS metadata, representative.19 AS cache_hit, \
             representative.20 AS request_tags, representative.21 AS team_id, \
             representative.22 AS organization_id, representative.23 AS end_user, \
             representative.24 AS session_id, representative.25 AS status, \
             representative.26 AS error_str, last_activity_ms, session_total_count, \
             session_total_spend, session_total_duration_ms, mcp_tool_call_count, \
             mcp_tool_call_spend, session_cache_hit_count, session_llm_count, \
             session_agent_count, session_total_prompt_tokens, \
             session_total_completion_tokens, session_total_tokens, \
             arraySlice(arraySort(session_model_set), 1, 11) AS session_models \
             FROM (WITH (",
            filter!(),
            ") AS kept SELECT ",
            session_key!(),
            " AS session_key, api_key AS session_api_key, \
             toUnixTimestamp64Milli(maxIf(start_time, kept)) AS last_activity_ms, \
             count() AS session_total_count, \
             sumIf(ifNull(spend, 0), kept) AS session_total_spend, \
             sumIf(toUnixTimestamp64Milli(end_time) - toUnixTimestamp64Milli(start_time), kept) \
             AS session_total_duration_ms, \
             countIf(kept AND has({mcp_call_types:Array(String)}, call_type)) AS mcp_tool_call_count, \
             sumIf(ifNull(spend, 0), kept AND has({mcp_call_types:Array(String)}, call_type)) \
             AS mcp_tool_call_spend, \
             countIf(kept AND cache_hit) AS session_cache_hit_count, \
             countIf(kept AND NOT has({mcp_call_types:Array(String)}, call_type) \
             AND NOT has({agent_call_types:Array(String)}, call_type)) AS session_llm_count, \
             countIf(kept AND has({agent_call_types:Array(String)}, call_type)) AS session_agent_count, \
             sumIf(prompt_tokens, kept) AS session_total_prompt_tokens, \
             sumIf(completion_tokens, kept) AS session_total_completion_tokens, \
             sumIf(total_tokens, kept) AS session_total_tokens, \
             groupUniqArrayIf(leftUTF8(toString(model), 256), kept AND model != '') \
             AS session_model_set, \
             argMinIf((request_id, litellm_call_id, call_type, api_key, spend, total_tokens, \
             prompt_tokens, completion_tokens, start_time, end_time, completion_start_time, model, \
             model_id, model_group, custom_llm_provider, api_base, user, metadata, cache_hit, \
             request_tags, team_id, organization_id, end_user, session_id, status, error_str), ",
            representative_order!(),
            ", kept) AS representative FROM spend_logs FINAL WHERE ",
            scan_window!(),
            " AND (team_id, start_time, request_id) IN (\
             SELECT team_id, start_time, request_id FROM spend_logs WHERE ",
            scan_window!(),
            " AND session_id IN {picked_sessions:Array(String)} \
             UNION ALL SELECT team_id, start_time, request_id FROM spend_logs WHERE ",
            scan_window!(),
            " AND session_id = '' AND request_id IN {picked_sessions:Array(String)}) \
             GROUP BY session_key, session_api_key \
             HAVING countIf(kept) > 0 AND has(arrayZip({picked_sessions:Array(String)}, \
             {picked_api_keys:Array(String)}), (session_key, session_api_key)))"
        )
    };
}

/// The rows of one session inside the window, found by `session_id` without `FINAL` first, where
/// the `session_id` skip index applies, then read `FINAL`.
macro_rules! session_requests {
    () => {
        concat!(
            " FROM spend_logs FINAL WHERE ",
            window!(),
            " AND session_id = {session_id:String} AND (team_id, start_time, request_id) IN (\
             SELECT team_id, start_time, request_id FROM spend_logs WHERE ",
            window!(),
            " AND session_id = {session_id:String})"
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

/// A page of sessions is read one past the largest page, to tell whether another follows.
const SESSION_PAGE_LIMITS: ReadLimits = ReadLimits {
    result_rows: 1001,
    response_bytes: PAGE_RESPONSE_BYTES,
    execution_seconds: 10,
};

pub struct SpendLogSessionsNewestFirst;

impl Query for SpendLogSessionsNewestFirst {
    type Params = SpendLogSessionPage;
    type Row = serde_json::Value;

    const READ_LIMITS: ReadLimits = SESSION_PAGE_LIMITS;
    const SQL: &'static str = sessions!("DESC", "<");
}

pub struct SpendLogSessionsOldestFirst;

impl Query for SpendLogSessionsOldestFirst {
    type Params = SpendLogSessionPage;
    type Row = serde_json::Value;

    const READ_LIMITS: ReadLimits = SESSION_PAGE_LIMITS;
    const SQL: &'static str = sessions!("ASC", ">");
}

/// The page rows of the named sessions, in no order.
pub struct SpendLogSessionsPicked;

impl Query for SpendLogSessionsPicked {
    type Params = SpendLogPickedSessions;
    type Row = serde_json::Value;

    const READ_LIMITS: ReadLimits = SESSION_PAGE_LIMITS;
    const SQL: &'static str = picked_sessions!();
}

pub struct SpendLogSessionsCount;

impl Query for SpendLogSessionsCount {
    type Params = SpendLogSessionCount;
    type Row = serde_json::Value;

    const SQL: &'static str = concat!(
        "SELECT count() AS total FROM (SELECT argMin(status, ",
        representative_order!(),
        ") AS outcome FROM spend_logs FINAL WHERE ",
        filter!(),
        " GROUP BY ",
        session_key!(),
        ", api_key HAVING {session_status:String} = '' \
         OR if(outcome = '', 'success', outcome) = {session_status:String} \
         LIMIT {limit:UInt64})"
    );
}

pub struct SpendLogsOfSession;

impl Query for SpendLogsOfSession {
    type Params = SpendLogSessionRequests;
    type Row = serde_json::Value;

    const READ_LIMITS: ReadLimits = PAGE_LIMITS;
    const SQL: &'static str = concat!(
        "SELECT ",
        columns!(),
        session_requests!(),
        " ORDER BY start_time DESC, request_id ASC, team_id ASC \
         LIMIT {limit:UInt64} OFFSET {offset:UInt64}"
    );
}

pub struct SpendLogsOfSessionCount;

impl Query for SpendLogsOfSessionCount {
    type Params = SpendLogSessionRequestCount;
    type Row = serde_json::Value;

    const SQL: &'static str = concat!(
        "SELECT count() AS total FROM (SELECT 1",
        session_requests!(),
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
