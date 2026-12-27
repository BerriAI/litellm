//! Reads one `LiteLLM_BudgetWindowSpend` row, the spend the proxy has recorded against one budget window.

use chrono::NaiveDateTime;
use sqlx::PgExecutor;

use litellm_db::Error;

use crate::utc_timestamp;

/// When a budget window started and the spend recorded in it so far.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(serde::Serialize)]
pub struct BudgetWindowSpend {
    #[serde(with = "utc_timestamp")]
    window_start: NaiveDateTime,
    spend: f64,
}

pub(super) async fn find_window_spend(
    executor: impl PgExecutor<'_>,
    entity_type: &str,
    entity_id: &str,
    window_duration: &str,
) -> Result<Option<BudgetWindowSpend>, Error> {
    Ok(sqlx::query_file_as!(
        BudgetWindowSpend,
        "src/budget_window_spend/queries/find_window_spend.sql",
        entity_type,
        entity_id,
        window_duration,
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn open_window(
    executor: impl PgExecutor<'_>,
    entity_type: &str,
    entity_id: &str,
    window_duration: &str,
    start: NaiveDateTime,
    replaces: Option<NaiveDateTime>,
) -> Result<(), Error> {
    sqlx::query_file!(
        "src/budget_window_spend/queries/open_window.sql",
        entity_type,
        entity_id,
        window_duration,
        start,
        replaces,
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn records_by_entity_id_in_and_entity_type(
    executor: impl sqlx::PgExecutor<'_>,
    entity_id_in: &[String],
    entity_type: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/budget_window_spend/queries/records_by_entity_id_in_and_entity_type.sql",
        entity_id_in,
        entity_type
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn roll_window(
    executor: impl sqlx::PgExecutor<'_>,
    entity_type: &str,
    entity_id: &str,
    duration: &str,
    window_start: chrono::DateTime<chrono::Utc>,
    now: chrono::DateTime<chrono::Utc>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/budget_window_spend/queries/roll_window.sql",
        entity_type,
        entity_id,
        duration,
        window_start,
        now
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn existing_windows(
    executor: impl sqlx::PgExecutor<'_>,
    entity_types: &[String],
    entity_ids: &[String],
    durations: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/budget_window_spend/queries/existing_windows.sql",
        entity_types,
        entity_ids,
        durations
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn write_and_return_window(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::WriteAndReturnWindowParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::WriteAndReturnWindowParams {
        entity_type,
        entity_id,
        duration,
        window_start,
        opening_spend,
        increment,
        written_at,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/budget_window_spend/queries/write_and_return_window.sql",
        entity_type,
        entity_id,
        duration,
        window_start,
        opening_spend,
        increment,
        written_at
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn write_window(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::WriteWindowParams<'_>,
) -> Result<u64, litellm_db::Error> {
    let super::WriteWindowParams {
        entity_type,
        entity_id,
        duration,
        window_start,
        opening_spend,
        increment,
        written_at,
    } = input;
    Ok(sqlx::query_file!(
        "src/budget_window_spend/queries/write_window.sql",
        entity_type,
        entity_id,
        duration,
        window_start,
        opening_spend,
        increment,
        written_at
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn roll_spend_windows(
    executor: impl sqlx::PgExecutor<'_>,
    entity_type: &str,
    entity_id: &str,
    durations: &[String],
    starts: &[String],
    written_at: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/budget_window_spend/queries/roll_spend_windows.sql",
        entity_type,
        entity_id,
        durations,
        starts,
        written_at
    )
    .execute(executor)
    .await?
    .rows_affected())
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use rstest::rstest;
    use sqlx::PgPool;

    use super::find_window_spend;
    use crate::test_support::database_pool;

    #[rstest]
    #[case::unseen(None, false)]
    #[case::newer_window_won(Some(-1), false)]
    #[case::same_window(Some(0), true)]
    #[case::older_window(Some(1), true)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn opening_a_window_resets_only_spend_from_the_replaced_period(
        #[case] offset: Option<i64>,
        #[case] reset: bool,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        let start = chrono::DateTime::from_timestamp_millis(1_700_000_000_987)
            .ok_or("invalid fixture start")?
            .naive_utc();
        super::open_window(&mut *tx, "model", "owner", "1d", start, None).await?;
        #[expect(clippy::disallowed_methods, reason = "Seed spend between two independent opens")]
        sqlx::query(r#"UPDATE "LiteLLM_BudgetWindowSpend" SET spend = 8 WHERE entity_type = 'model' AND entity_id = 'owner' AND window_duration = '1d'"#)
            .execute(&mut *tx).await?;
        let next = start + chrono::TimeDelta::days(1);
        let observed = offset.map(|millis| start + chrono::TimeDelta::milliseconds(millis));
        super::open_window(&mut *tx, "model", "owner", "1d", next, observed).await?;
        let row = find_window_spend(&mut *tx, "model", "owner", "1d")
            .await?
            .ok_or("missing window")?;
        assert_eq!(row.window_start, if reset { next } else { start });
        assert_eq!(row.spend, if reset { 0.0 } else { 8.0 });
        Ok(())
    }

    #[rstest]
    #[case::exact_key("key", "tok-window", "30d", true)]
    #[case::other_duration("key", "tok-window", "1d", false)]
    #[case::other_entity_type("team", "tok-window", "30d", false)]
    #[case::other_entity_id("key", "tok-other", "30d", false)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn reads_only_the_row_at_its_primary_key(
        #[case] entity_type: &str,
        #[case] entity_id: &str,
        #[case] window_duration: &str,
        #[case] found: bool,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        sqlx::query(
            r#"
            INSERT INTO "LiteLLM_BudgetWindowSpend" (entity_type, entity_id, window_duration, window_start, spend, updated_at)
            VALUES ('key', 'tok-window', '30d', '2026-11-01 09:30:00.250', 4.5, now())
            "#,
        )
        .execute(&mut *tx)
        .await?;

        let window = find_window_spend(&mut *tx, entity_type, entity_id, window_duration).await?;

        assert_eq!(
            window
                .map(|window| serde_json::to_value(&window))
                .transpose()?,
            found.then(|| {
                serde_json::json!({"window_start": "2026-11-01T09:30:00.250+00:00", "spend": 4.5})
            })
        );
        Ok(())
    }
}
