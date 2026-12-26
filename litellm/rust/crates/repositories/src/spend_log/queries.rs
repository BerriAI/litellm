//! Sums of `LiteLLM_SpendLogs.spend` for one key, team or user since a window start
//!
//! The spend log ledger's statements on `LiteLLM_SpendLogs` and `LiteLLM_SpendLogDelivery` sit here too,
//! mirroring the Python ledger writer (`SpendLogsRepository._insert_ledger`).

use std::time::Duration;

use chrono::NaiveDateTime;
use serde_json::{Value, value::RawValue};
use sqlx::{PgExecutor, types::Json};

use litellm_db::Error;

use super::SpendLogOwner;

macro_rules! window_spend_sql {
    ($column:literal) => {
        concat!(
            r#"SELECT COALESCE(SUM(spend), 0) FROM "LiteLLM_SpendLogs" WHERE "#,
            $column,
            r#" = $1 AND "startTime" >= $2"#
        )
    };
}

pub(super) async fn window_spend(
    executor: impl PgExecutor<'_>,
    owner: SpendLogOwner,
    owner_id: &str,
    since: NaiveDateTime,
) -> Result<f64, Error> {
    let sql = match owner {
        SpendLogOwner::Key => window_spend_sql!("api_key"),
        SpendLogOwner::Team => window_spend_sql!("team_id"),
        SpendLogOwner::User => window_spend_sql!(r#""user""#),
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "The column comes from matching SpendLogOwner, so the SQL is one of three static strings"
    )]
    let query = sqlx::query_scalar::<_, f64>(sql);
    Ok(query.bind(owner_id).bind(since).fetch_one(executor).await?)
}

/// Inserts the request logs in `records` (a JSON array of `LiteLLM_SpendLogs` rows), skipping
/// any `request_id` already stored, and returns the ids it inserted.
pub(super) async fn insert_spend_log_rows(
    executor: impl PgExecutor<'_>,
    records: Json<Box<RawValue>>,
) -> Result<Vec<String>, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/insert_spend_log_rows.sql",
        records as _
    )
    .fetch_all(executor)
    .await?)
}

/// The one-based positions in `records` (a JSON array of `LiteLLM_SpendLogs` rows) of the rows
/// already stored under their `request_id`: the same key, times, spend, and tokens, compared as
/// stored.
pub(super) async fn stored_spend_logs(
    executor: impl PgExecutor<'_>,
    records: Json<Box<RawValue>>,
) -> Result<Vec<i64>, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/select_stored_spend_logs.sql",
        records as _
    )
    .fetch_all(executor)
    .await?)
}

/// Inserts the deliveries in `payloads` (a JSON array of delivery rows), skipping any
/// `delivery_id` already stored, and returns the ids it accepted.
pub(super) async fn insert_spend_log_deliveries(
    executor: impl PgExecutor<'_>,
    payloads: Value,
) -> Result<Vec<String>, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/insert_spend_log_deliveries.sql",
        payloads
    )
    .fetch_all(executor)
    .await?)
}

/// Which of the settle-once `request_ids` a pre-ledger cost row already charged.
pub(super) async fn spend_log_jobs_charged_by_legacy(
    executor: impl PgExecutor<'_>,
    request_ids: &[String],
) -> Result<Vec<String>, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/select_spend_log_jobs_charged_by_legacy.sql",
        request_ids
    )
    .fetch_all(executor)
    .await?)
}

/// Removes the deliveries in `delivery_ids`.
pub(super) async fn delete_spend_log_deliveries(
    executor: impl PgExecutor<'_>,
    delivery_ids: &[String],
) -> Result<(), Error> {
    sqlx::query_file!(
        "src/spend_log/queries/delete_spend_log_deliveries.sql",
        delivery_ids
    )
    .execute(executor)
    .await?;
    Ok(())
}

/// A table whose charge is one statement per row: `spend` raised on the row its key names, and
/// nothing written when no such row is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::VariantArray)]
pub(super) enum BalanceTable {
    Organization,
    OrganizationMembership,
    Team,
    User,
    Project,
    Tag,
    ModelAccessGroupBudget,
    Agent,
    CustomerOrganization,
    CustomerTeam,
    CustomerMember,
    AppGroup,
    AppGroupCustomerOrg,
    App,
    AppCustomerOrg,
    AppCustomerMember,
}

macro_rules! add_spend_sql {
    ($table:literal, $key:literal) => {
        concat!(
            r#"UPDATE ""#,
            $table,
            r#"" SET spend = spend + $3 WHERE ""#,
            $key,
            r#"" = $1 AND $2::text IS NULL"#
        )
    };
    ($table:literal, $key:literal, $second:literal) => {
        concat!(
            r#"UPDATE ""#,
            $table,
            r#"" SET spend = spend + $3 WHERE ""#,
            $key,
            r#"" = $1 AND ""#,
            $second,
            r#"" = $2"#
        )
    };
}

/// Adds `spend` to the row of `table` that `key` names, with `second` for a table keyed on two
/// columns, and returns how many rows it changed.
pub(super) async fn add_spend(
    executor: impl PgExecutor<'_>,
    table: BalanceTable,
    key: &str,
    second: Option<&str>,
    spend: f64,
) -> Result<u64, Error> {
    let sql = match table {
        BalanceTable::Organization => {
            add_spend_sql!("LiteLLM_OrganizationTable", "organization_id")
        }
        BalanceTable::OrganizationMembership => {
            add_spend_sql!(
                "LiteLLM_OrganizationMembership",
                "organization_id",
                "user_id"
            )
        }
        BalanceTable::Team => add_spend_sql!("LiteLLM_TeamTable", "team_id"),
        BalanceTable::User => add_spend_sql!("LiteLLM_UserTable", "user_id"),
        BalanceTable::Project => add_spend_sql!("LiteLLM_ProjectTable", "project_id"),
        BalanceTable::Tag => add_spend_sql!("LiteLLM_TagTable", "tag_name"),
        BalanceTable::ModelAccessGroupBudget => {
            add_spend_sql!("LiteLLM_ModelAccessGroupBudgetTable", "access_group_name")
        }
        BalanceTable::Agent => add_spend_sql!("LiteLLM_AgentsTable", "agent_id"),
        BalanceTable::CustomerOrganization => {
            add_spend_sql!("LiteLLM_CustomerOrganizationTable", "customer_org_id")
        }
        BalanceTable::CustomerTeam => {
            add_spend_sql!("LiteLLM_CustomerTeamTable", "customer_team_id")
        }
        BalanceTable::CustomerMember => {
            add_spend_sql!("LiteLLM_CustomerMemberTable", "customer_member_id")
        }
        BalanceTable::AppGroup => add_spend_sql!("LiteLLM_AppGroupTable", "app_group_id"),
        BalanceTable::AppGroupCustomerOrg => {
            add_spend_sql!(
                "LiteLLM_AppGroupCustomerOrgTable",
                "app_group_id",
                "customer_org_id"
            )
        }
        BalanceTable::App => add_spend_sql!("LiteLLM_AppTable", "app_id"),
        BalanceTable::AppCustomerOrg => {
            add_spend_sql!("LiteLLM_AppCustomerOrgTable", "app_id", "customer_org_id")
        }
        BalanceTable::AppCustomerMember => {
            add_spend_sql!(
                "LiteLLM_AppCustomerMemberTable",
                "app_id",
                "customer_member_id"
            )
        }
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "The table and key columns come from matching BalanceTable, so the SQL is one of its static strings"
    )]
    let query = sqlx::query(sql);
    Ok(query
        .bind(key)
        .bind(second)
        .bind(spend)
        .execute(executor)
        .await?
        .rows_affected())
}

/// A daily spend table, with `TeamWide` for `LiteLLM_DailyTeamSpend` while the wider unique key
/// of an older release is still in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::VariantArray)]
pub(super) enum DailyTable {
    Agent,
    CustomerMember,
    EndUser,
    Organization,
    Tag,
    Team,
    TeamWide,
    User,
}

macro_rules! daily_counters {
    () => {
        "prompt_tokens, completion_tokens, api_requests, successful_requests, failed_requests, \
         cache_read_input_tokens, cache_creation_input_tokens, compression_saved_tokens, \
         total_response_time_ms, timed_requests, spend, compression_savings_spend, \
         prompt_caching_savings_spend, gateway_injected_caching_savings_spend, \
         autorouter_savings_spend, guardrail_spend, customer_margin_spend"
    };
}

macro_rules! daily_counter_types {
    () => {
        "prompt_tokens bigint, completion_tokens bigint, api_requests bigint, \
         successful_requests bigint, failed_requests bigint, cache_read_input_tokens bigint, \
         cache_creation_input_tokens bigint, compression_saved_tokens bigint, \
         total_response_time_ms bigint, timed_requests bigint, spend float8, \
         compression_savings_spend float8, prompt_caching_savings_spend float8, \
         gateway_injected_caching_savings_spend float8, autorouter_savings_spend float8, \
         guardrail_spend float8, customer_margin_spend float8"
    };
}

macro_rules! daily_counter_updates {
    () => {
        "prompt_tokens = stored.prompt_tokens + EXCLUDED.prompt_tokens, \
         completion_tokens = stored.completion_tokens + EXCLUDED.completion_tokens, \
         api_requests = stored.api_requests + EXCLUDED.api_requests, \
         successful_requests = stored.successful_requests + EXCLUDED.successful_requests, \
         failed_requests = stored.failed_requests + EXCLUDED.failed_requests, \
         cache_read_input_tokens = stored.cache_read_input_tokens + EXCLUDED.cache_read_input_tokens, \
         cache_creation_input_tokens = stored.cache_creation_input_tokens + EXCLUDED.cache_creation_input_tokens, \
         compression_saved_tokens = stored.compression_saved_tokens + EXCLUDED.compression_saved_tokens, \
         total_response_time_ms = stored.total_response_time_ms + EXCLUDED.total_response_time_ms, \
         timed_requests = stored.timed_requests + EXCLUDED.timed_requests, \
         spend = stored.spend + EXCLUDED.spend, \
         compression_savings_spend = stored.compression_savings_spend + EXCLUDED.compression_savings_spend, \
         prompt_caching_savings_spend = stored.prompt_caching_savings_spend + EXCLUDED.prompt_caching_savings_spend, \
         gateway_injected_caching_savings_spend = stored.gateway_injected_caching_savings_spend + EXCLUDED.gateway_injected_caching_savings_spend, \
         autorouter_savings_spend = stored.autorouter_savings_spend + EXCLUDED.autorouter_savings_spend, \
         guardrail_spend = stored.guardrail_spend + EXCLUDED.guardrail_spend, \
         customer_margin_spend = stored.customer_margin_spend + EXCLUDED.customer_margin_spend"
    };
}

/// `build_bulk_upsert` from `litellm/proxy/db/daily_spend_bulk_upsert.py` as one static statement
/// per table: the rows arrive as a JSON array in the order of their conflict keys. A table is
/// keyed on its entity and the shared key columns, with `$wider` naming any further columns of
/// its unique key, or on `id` alone.
macro_rules! daily_upsert_sql {
    ($table:literal, $entity:literal) => {
        daily_upsert_sql!($table, $entity, "", "", "", "")
    };
    ($table:literal, $entity:literal, $wider:literal, $extra:literal, $extra_types:literal, $extra_updates:literal) => {
        daily_upsert_sql!(
            @sql $table,
            $entity,
            concat!($entity, " text"),
            concat!(
                $entity,
                ", date, api_key, model, custom_llm_provider, mcp_namespaced_tool_name, endpoint",
                $wider
            ),
            $extra,
            $extra_types,
            $extra_updates
        )
    };
    (@sql $table:literal, $identity:expr, $identity_types:expr, $conflict:expr, $extra:literal, $extra_types:literal, $extra_updates:literal) => {
        concat!(
            r#"INSERT INTO ""#,
            $table,
            r#"" AS stored (id, "#,
            $identity,
            ", date, api_key, model, custom_llm_provider, mcp_namespaced_tool_name, endpoint, model_group, ",
            daily_counters!(),
            $extra,
            ", updated_at) SELECT charged.*, NOW() AT TIME ZONE 'UTC' ",
            "FROM jsonb_to_recordset($1::jsonb) AS charged(id text, ",
            $identity_types,
            ", date text, api_key text, model text, custom_llm_provider text, ",
            "mcp_namespaced_tool_name text, endpoint text, model_group text, ",
            daily_counter_types!(),
            $extra_types,
            ") ON CONFLICT (",
            $conflict,
            ") DO UPDATE SET ",
            daily_counter_updates!(),
            $extra_updates,
            ", updated_at = NOW() AT TIME ZONE 'UTC'"
        )
    };
}

/// Adds the daily spend `rows` (a JSON array in the order of their conflict keys) to `table`,
/// creating the rows it does not hold yet.
pub(super) async fn add_daily_spend(
    executor: impl PgExecutor<'_>,
    table: DailyTable,
    rows: Value,
) -> Result<(), Error> {
    let sql = match table {
        DailyTable::Agent => daily_upsert_sql!("LiteLLM_DailyAgentSpend", "agent_id"),
        DailyTable::CustomerMember => daily_upsert_sql!(
            @sql "LiteLLM_DailyCustomerMemberSpend",
            "customer_member_id, customer_team_id, customer_org_id, app_id, app_group_id",
            "customer_member_id text, customer_team_id text, customer_org_id text, app_id text, app_group_id text",
            "id",
            ", cache_cost, priced_cache_tokens",
            ", cache_cost float8, priced_cache_tokens bigint",
            ", cache_cost = stored.cache_cost + EXCLUDED.cache_cost, priced_cache_tokens = stored.priced_cache_tokens + EXCLUDED.priced_cache_tokens"
        ),
        DailyTable::EndUser => daily_upsert_sql!("LiteLLM_DailyEndUserSpend", "end_user_id"),
        DailyTable::Organization => {
            daily_upsert_sql!("LiteLLM_DailyOrganizationSpend", "organization_id")
        }
        DailyTable::Tag => daily_upsert_sql!(
            "LiteLLM_DailyTagSpend",
            "tag",
            "",
            ", request_id",
            ", request_id text",
            ", request_id = COALESCE(EXCLUDED.request_id, stored.request_id)"
        ),
        DailyTable::Team => daily_upsert_sql!("LiteLLM_DailyTeamSpend", "team_id"),
        DailyTable::TeamWide => {
            daily_upsert_sql!(
                "LiteLLM_DailyTeamSpend",
                "team_id",
                ", user_id, ai_tool",
                "",
                "",
                ""
            )
        }
        DailyTable::User => daily_upsert_sql!("LiteLLM_DailyUserSpend", "user_id"),
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "The table and its columns come from matching DailyTable, so the SQL is one of its static strings"
    )]
    let query = sqlx::query(sql);
    query.bind(rows).execute(executor).await?;
    Ok(())
}

macro_rules! window_seed_sql {
    ($column:literal) => {
        concat!(
            r#"SELECT COALESCE(SUM(spend), 0.0), COALESCE(SUM(spend) FILTER (WHERE $3::timestamp IS NULL "#,
            r#"OR EXISTS (SELECT 1 FROM "LiteLLM_SpendLogDelivery" delivery WHERE delivery.request_id = "LiteLLM_SpendLogs".request_id) "#,
            r#"OR "startTime" < $3::timestamp), 0.0) FROM "LiteLLM_SpendLogs" WHERE "#,
            $column,
            r#" = $1 AND "startTime" >= $2 AND NOT EXISTS (SELECT 1 FROM "LiteLLM_SpendLogDelivery" delivery "#,
            r#"WHERE delivery.request_id = "LiteLLM_SpendLogs".request_id AND delivery.state IN ('pending', 'parked'))"#
        )
    };
}

/// `spend_logs_seed_totals`: what `owner_id` logged since `window_start`, and the part of it
/// logged before `batch_started_at` or settled by a delivery. Without a batch start both are the
/// whole sum. A log whose delivery is still pending is left out, since applying it adds it later.
pub(super) async fn window_seed_totals(
    executor: impl PgExecutor<'_>,
    owner: SpendLogOwner,
    owner_id: &str,
    window_start: NaiveDateTime,
    batch_started_at: Option<NaiveDateTime>,
) -> Result<(f64, f64), Error> {
    let sql = match owner {
        SpendLogOwner::Key => window_seed_sql!("api_key"),
        SpendLogOwner::Team => window_seed_sql!("team_id"),
        SpendLogOwner::User => window_seed_sql!(r#""user""#),
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "The column comes from matching SpendLogOwner, so the SQL is one of three static strings"
    )]
    let query = sqlx::query_as::<_, (f64, f64)>(sql);
    Ok(query
        .bind(owner_id)
        .bind(window_start)
        .bind(batch_started_at)
        .fetch_one(executor)
        .await?)
}

/// `SET LOCAL lock_timeout`, so a charge waiting on a row another writer holds gives up after
/// `timeout` instead of holding its connection. `SET` takes no bind parameter, and
/// `set_config(..., true)` pins the connection behind AWS RDS Proxy, so the whole milliseconds
/// are written into the statement.
pub(super) async fn set_charge_lock_timeout(
    executor: impl PgExecutor<'_>,
    timeout: Duration,
) -> Result<(), Error> {
    let sql = format!("SET LOCAL lock_timeout = {}", timeout.as_millis());
    #[expect(
        clippy::disallowed_methods,
        reason = "SET takes no bind parameter, and the only text added is an integer"
    )]
    let query = sqlx::query(sqlx::AssertSqlSafe(sql));
    query.execute(executor).await?;
    Ok(())
}

/// Takes the team's advisory lock for the rest of the transaction, as the team roster writers do.
pub(super) async fn lock_charged_team(
    executor: impl PgExecutor<'_>,
    team_id: &str,
) -> Result<(), Error> {
    sqlx::query_file_scalar!("src/spend_log/queries/lock_charged_team.sql", team_id)
        .fetch_one(executor)
        .await?;
    Ok(())
}

/// Adds `spend` to the key's spend and lifetime spend and stamps when it was last used.
pub(super) async fn add_key_spend(
    executor: impl PgExecutor<'_>,
    token: &str,
    spend: f64,
) -> Result<(), Error> {
    sqlx::query_file!("src/spend_log/queries/add_key_spend.sql", token, spend)
        .execute(executor)
        .await?;
    Ok(())
}

/// Adds `spend` to the end user's row, creating it unblocked when there is none.
pub(super) async fn add_end_user_spend(
    executor: impl PgExecutor<'_>,
    user_id: &str,
    spend: f64,
) -> Result<(), Error> {
    sqlx::query_file!(
        "src/spend_log/queries/add_end_user_spend.sql",
        user_id,
        spend
    )
    .execute(executor)
    .await?;
    Ok(())
}

/// Adds each member's spend in `members` (a JSON array of `user_id`, `team_id` and `spend`) to
/// their team membership, creating the row only for a user still on the team's roster.
pub(super) async fn add_team_member_spend(
    executor: impl PgExecutor<'_>,
    members: Value,
) -> Result<(), Error> {
    sqlx::query_file!("src/spend_log/queries/add_team_member_spend.sql", members)
        .execute(executor)
        .await?;
    Ok(())
}

/// Adds the `rows` (a JSON array) to `LiteLLM_DailyModelUsage`.
pub(super) async fn add_model_usage(
    executor: impl PgExecutor<'_>,
    rows: Value,
) -> Result<(), Error> {
    sqlx::query_file!("src/spend_log/queries/add_model_usage.sql", rows)
        .execute(executor)
        .await?;
    Ok(())
}

/// Adds the `rows` (a JSON array) to `LiteLLM_DailyGuardrailUsageUnits`.
pub(super) async fn add_guardrail_usage_units(
    executor: impl PgExecutor<'_>,
    rows: Value,
) -> Result<(), Error> {
    sqlx::query_file!("src/spend_log/queries/add_guardrail_usage_units.sql", rows)
        .execute(executor)
        .await?;
    Ok(())
}

/// Which of the budget windows named by the three parallel lists already have a row.
pub(super) async fn stored_budget_windows(
    executor: impl PgExecutor<'_>,
    entity_types: &[String],
    entity_ids: &[String],
    window_durations: &[String],
) -> Result<Vec<(String, String, String)>, Error> {
    Ok(sqlx::query_file!(
        "src/spend_log/queries/select_stored_budget_windows.sql",
        entity_types,
        entity_ids,
        window_durations
    )
    .fetch_all(executor)
    .await?
    .into_iter()
    .map(|row| (row.entity_type, row.entity_id, row.window_duration))
    .collect())
}

/// One budget window's charge: a new row starts at `opening_spend`, a row on this window or a
/// later one gains `spend`, and a row on an earlier window rolls forward to `opening_spend`.
pub(super) struct BudgetWindowCharge<'a> {
    pub entity_type: &'a str,
    pub entity_id: &'a str,
    pub window_duration: &'a str,
    pub window_start: NaiveDateTime,
    pub opening_spend: f64,
    pub spend: f64,
}

pub(super) async fn add_budget_window_spend(
    executor: impl PgExecutor<'_>,
    charge: BudgetWindowCharge<'_>,
) -> Result<(), Error> {
    sqlx::query_file!(
        "src/spend_log/queries/add_budget_window_spend.sql",
        charge.entity_type,
        charge.entity_id,
        charge.window_duration,
        charge.window_start,
        charge.opening_spend,
        charge.spend
    )
    .execute(executor)
    .await?;
    Ok(())
}

/// Whether `LiteLLM_DailyTeamSpend` still carries the wider unique key of an older release,
/// which a team upsert then has to name.
pub(super) async fn wide_team_spend_key(executor: impl PgExecutor<'_>) -> Result<bool, Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/select_wide_team_spend_key.sql")
            .fetch_one(executor)
            .await?,
    )
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use chrono::NaiveDateTime;
    use rstest::rstest;
    use sqlx::{PgPool, Postgres, Transaction};

    use super::{BalanceTable, SpendLogOwner, add_spend, wide_team_spend_key, window_spend};
    use crate::test_support::database_pool;

    /// One log owned by `owner` in the column under test, with `other` in the other two owner columns. The column
    /// goes into the request id so the cases, which run at once, never wait on each other's primary key.
    async fn insert_spend_log(
        tx: &mut Transaction<'_, Postgres>,
        column: SpendLogOwner,
        request_id: &str,
        owner: &str,
        other: &str,
        spend: f64,
        start_time: &str,
    ) -> Result<(), sqlx::Error> {
        let (api_key, team_id, user) = match column {
            SpendLogOwner::Key => (owner, other, other),
            SpendLogOwner::Team => (other, owner, other),
            SpendLogOwner::User => (other, other, owner),
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        let result = sqlx::query(
            r#"
            INSERT INTO "LiteLLM_SpendLogs"
                (request_id, call_type, api_key, team_id, "user", spend, "startTime", "endTime")
            VALUES ($1, 'acompletion', $2, $3, $4, $5, $6::timestamp, $6::timestamp)
            "#,
        )
        .bind(format!("{request_id}-{column:?}"))
        .bind(api_key)
        .bind(team_id)
        .bind(user)
        .bind(spend)
        .bind(start_time)
        .execute(&mut **tx)
        .await;
        result.map(|_| ())
    }

    fn window_start() -> Result<NaiveDateTime, chrono::ParseError> {
        NaiveDateTime::parse_from_str("2026-08-01 00:00:00", "%Y-%m-%d %H:%M:%S")
    }

    #[rstest]
    #[case::key(SpendLogOwner::Key)]
    #[case::team(SpendLogOwner::Team)]
    #[case::user(SpendLogOwner::User)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn sums_only_the_owners_column_from_the_window_start_on(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] column: SpendLogOwner,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        for (request_id, owner, other, spend, start_time) in [
            (
                "window-before",
                "window-owner",
                "window-x",
                100.0,
                "2026-07-31 23:59:59.999",
            ),
            (
                "window-at-start",
                "window-owner",
                "window-x",
                1.25,
                "2026-08-01 00:00:00",
            ),
            (
                "window-inside",
                "window-owner",
                "window-x",
                2.5,
                "2026-08-03 12:00:00",
            ),
            (
                "window-other-column",
                "window-x",
                "window-owner",
                50.0,
                "2026-08-02 00:00:00",
            ),
        ] {
            insert_spend_log(&mut tx, column, request_id, owner, other, spend, start_time).await?;
        }

        assert_eq!(
            window_spend(&mut *tx, column, "window-owner", window_start()?).await?,
            3.75
        );
        Ok(())
    }

    #[rstest]
    #[case::key(SpendLogOwner::Key)]
    #[case::team(SpendLogOwner::Team)]
    #[case::user(SpendLogOwner::User)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn no_rows_in_the_window_is_zero(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] column: SpendLogOwner,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_spend_log(
            &mut tx,
            column,
            "window-old",
            "window-quiet-owner",
            "window-x",
            9.0,
            "2026-07-01 00:00:00",
        )
        .await?;
        let since = window_start()?;

        assert_eq!(
            window_spend(&mut *tx, column, "window-quiet-owner", since).await?,
            0.0
        );
        assert_eq!(
            window_spend(&mut *tx, column, "window-missing-owner", since).await?,
            0.0
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_balance_with_no_stored_row_is_left_unwritten(
        #[values(
            BalanceTable::Organization,
            BalanceTable::OrganizationMembership,
            BalanceTable::Team,
            BalanceTable::User,
            BalanceTable::Project,
            BalanceTable::Tag,
            BalanceTable::ModelAccessGroupBudget,
            BalanceTable::Agent,
            BalanceTable::CustomerOrganization,
            BalanceTable::CustomerTeam,
            BalanceTable::CustomerMember,
            BalanceTable::AppGroup,
            BalanceTable::AppGroupCustomerOrg,
            BalanceTable::App,
            BalanceTable::AppCustomerOrg,
            BalanceTable::AppCustomerMember
        )]
        table: BalanceTable,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        assert_eq!(
            add_spend(&mut *tx, table, "no-such-row", Some("no-such-member"), 0.5).await?,
            0
        );
        tx.rollback().await?;
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn the_wide_team_key_is_absent_from_a_migrated_schema(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        assert!(!wide_team_spend_key(&mut *tx).await?);
        tx.rollback().await?;
        Ok(())
    }
}
