use super::{PartitionInfo, RetentionCutoff, StorageTotals};
use chrono::NaiveDateTime;
use litellm_db::Error;

pub(super) async fn delete_expired(
    executor: impl sqlx::PgExecutor<'_>,
    cutoff: &RetentionCutoff,
    limit: i64,
) -> Result<u64, Error> {
    macro_rules! batch {
        ($path:literal, $boundary:expr) => {
            sqlx::query_file!($path, $boundary, limit)
                .execute(executor)
                .await?
                .rows_affected()
        };
    }
    Ok(match cutoff {
        RetentionCutoff::Logs(value) => batch!("src/retention/queries/delete_logs.sql", value),
        RetentionCutoff::ToolIndex(value) => {
            batch!("src/retention/queries/delete_tool_index.sql", value)
        }
        RetentionCutoff::GuardrailIndex(value) => {
            batch!("src/retention/queries/delete_guardrail_index.sql", value)
        }
        RetentionCutoff::RouterSession(value) => {
            batch!("src/retention/queries/delete_router_session.sql", value)
        }
        RetentionCutoff::RouterUserSession(value) => batch!(
            "src/retention/queries/delete_router_user_session.sql",
            value
        ),
        RetentionCutoff::RouterDay(value) => {
            batch!("src/retention/queries/delete_router_day.sql", value)
        }
        RetentionCutoff::Health(value) => batch!("src/retention/queries/delete_health.sql", value),
        RetentionCutoff::TagDay(value) => batch!("src/retention/queries/delete_tag_day.sql", value),
    })
}
pub(super) async fn count_expired(
    executor: impl sqlx::PgExecutor<'_>,
    cutoff: &RetentionCutoff,
    limit: i64,
) -> Result<i64, Error> {
    macro_rules! batch {
        ($path:literal, $boundary:expr) => {
            sqlx::query_file_scalar!($path, $boundary, limit)
                .fetch_one(executor)
                .await?
        };
    }
    Ok(match cutoff {
        RetentionCutoff::Logs(value) => batch!("src/retention/queries/count_logs.sql", value),
        RetentionCutoff::ToolIndex(value) => {
            batch!("src/retention/queries/count_tool_index.sql", value)
        }
        RetentionCutoff::GuardrailIndex(value) => {
            batch!("src/retention/queries/count_guardrail_index.sql", value)
        }
        RetentionCutoff::RouterSession(value) => {
            batch!("src/retention/queries/count_router_session.sql", value)
        }
        RetentionCutoff::RouterUserSession(value) => {
            batch!("src/retention/queries/count_router_user_session.sql", value)
        }
        RetentionCutoff::RouterDay(value) => {
            batch!("src/retention/queries/count_router_day.sql", value)
        }
        RetentionCutoff::Health(value) => batch!("src/retention/queries/count_health.sql", value),
        RetentionCutoff::TagDay(value) => batch!("src/retention/queries/count_tag_day.sql", value),
    })
}
pub(super) async fn measure_storage(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<StorageTotals, Error> {
    Ok(sqlx::query_file_as!(
        StorageTotals,
        "src/retention/queries/measure_storage.sql",
        &[
            "LiteLLM_SpendLogs".to_owned(),
            "LiteLLM_SpendLogToolIndex".to_owned()
        ]
    )
    .fetch_one(executor)
    .await?)
}
pub(super) async fn analyze(executor: impl sqlx::PgExecutor<'_>) -> Result<(), Error> {
    sqlx::query_file!("src/retention/queries/analyze.sql")
        .execute(executor)
        .await?;
    Ok(())
}
pub(super) async fn load_size_state(
    executor: impl sqlx::PgExecutor<'_>,
    param: &str,
) -> Result<Option<String>, Error> {
    Ok(
        sqlx::query_file_scalar!("src/retention/queries/load_size_state.sql", param)
            .fetch_optional(executor)
            .await?
            .flatten(),
    )
}
pub(super) async fn save_size_state(
    executor: impl sqlx::PgExecutor<'_>,
    param: &str,
    state: &str,
) -> Result<(), Error> {
    sqlx::query_file!("src/retention/queries/save_size_state.sql", param, state)
        .execute(executor)
        .await?;
    Ok(())
}
pub(super) async fn size_step_cutoff(
    executor: impl sqlx::PgExecutor<'_>,
    offset: i64,
) -> Result<Option<NaiveDateTime>, Error> {
    Ok(
        sqlx::query_file_scalar!("src/retention/queries/size_step_cutoff.sql", offset)
            .fetch_optional(executor)
            .await?,
    )
}
pub(super) async fn is_partitioned(executor: impl sqlx::PgExecutor<'_>) -> Result<bool, Error> {
    Ok(
        sqlx::query_file_scalar!("src/retention/queries/is_partitioned.sql")
            .fetch_one(executor)
            .await?,
    )
}
pub(super) async fn list_partitions(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<PartitionInfo>, Error> {
    Ok(
        sqlx::query_file_as!(PartitionInfo, "src/retention/queries/list_partitions.sql")
            .fetch_all(executor)
            .await?,
    )
}
pub(super) async fn ensure_partition(executor: impl sqlx::PgExecutor<'_>) -> Result<(), Error> {
    sqlx::query_file!("src/retention/queries/ensure_partition.sql")
        .execute(executor)
        .await?;
    Ok(())
}
pub(super) async fn drop_partition(executor: impl sqlx::PgExecutor<'_>) -> Result<(), Error> {
    sqlx::query_file!("src/retention/queries/drop_partition.sql")
        .execute(executor)
        .await?;
    Ok(())
}
