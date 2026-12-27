//! Sums of `LiteLLM_SpendLogs.spend` for one key, team or user since a window start
//!
//! The spend log ledger's statements on `LiteLLM_SpendLogs` and `LiteLLM_SpendLogDelivery` sit here too,
//! mirroring the Python ledger writer (`SpendLogsRepository._insert_ledger`).

use chrono::NaiveDateTime;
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
    records: Json<impl serde::Serialize + Send + Sync>,
) -> Result<Vec<String>, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/insert_spend_log_rows.sql",
        records as _
    )
    .fetch_all(executor)
    .await?)
}

/// Inserts the deliveries in `payloads` (a JSON array of delivery rows), skipping any
/// `delivery_id` already stored, and returns the ids it accepted.
pub(super) async fn insert_spend_log_deliveries(
    executor: impl PgExecutor<'_>,
    payloads: impl serde::Serialize + Send + Sync,
) -> Result<Vec<String>, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/insert_spend_log_deliveries.sql",
        Json(payloads) as _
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

pub(super) async fn record_by_request_id(
    executor: impl sqlx::PgExecutor<'_>,
    request_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/record_by_request_id.sql", request_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn records_by_request_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    request_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/records_by_request_id_in.sql",
        request_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_start_time_desc(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/records_by_start_time_desc.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn branch_spend(
    executor: impl sqlx::PgExecutor<'_>,
    start_date: &str,
    end_date: &str,
    repositories: &serde_json::value::RawValue,
    casefold_repo: bool,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/branch_spend.sql",
        start_date,
        end_date,
        sqlx::types::Json(repositories) as _,
        casefold_repo
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn interaction_billed(
    executor: impl sqlx::PgExecutor<'_>,
    interaction_id: &str,
) -> Result<bool, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/interaction_billed.sql",
        interaction_id
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn key_window_seed(
    executor: impl sqlx::PgExecutor<'_>,
    entity_id: &str,
    start_at: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/key_window_seed.sql",
        entity_id,
        start_at
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn key_window_seed_before_batch(
    executor: impl sqlx::PgExecutor<'_>,
    entity_id: &str,
    start_at: chrono::DateTime<chrono::Utc>,
    before: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/key_window_seed_before_batch.sql",
        entity_id,
        start_at,
        before
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn team_window_seed(
    executor: impl sqlx::PgExecutor<'_>,
    entity_id: &str,
    start_at: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/team_window_seed.sql",
        entity_id,
        start_at
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn team_window_seed_before_batch(
    executor: impl sqlx::PgExecutor<'_>,
    entity_id: &str,
    start_at: chrono::DateTime<chrono::Utc>,
    before: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/team_window_seed_before_batch.sql",
        entity_id,
        start_at,
        before
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn user_window_seed(
    executor: impl sqlx::PgExecutor<'_>,
    entity_id: &str,
    start_at: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/user_window_seed.sql",
        entity_id,
        start_at
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn user_window_seed_before_batch(
    executor: impl sqlx::PgExecutor<'_>,
    entity_id: &str,
    start_at: chrono::DateTime<chrono::Utc>,
    before: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/user_window_seed_before_batch.sql",
        entity_id,
        start_at,
        before
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn take_over_zero_cost_log(
    executor: impl sqlx::PgExecutor<'_>,
    request_id: &str,
    call_type: &str,
    changes: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/spend_log/queries/take_over_zero_cost_log.sql",
        request_id,
        call_type,
        sqlx::types::Json(changes) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use chrono::NaiveDateTime;
    use rstest::rstest;
    use sqlx::{PgPool, Postgres, Transaction};

    use super::{SpendLogOwner, window_spend};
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
}

#[cfg(test)]
mod record_reads {
    use crate::test_support::{database_pool, projected_record, seed_record};
    use rstest::rstest;
    use sqlx::PgPool;
    use std::error::Error;

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn spend_log_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_SpendLogs" ("request_id", "call_type", "startTime", "endTime", "metadata")
                VALUES ($1::text, $1::text, TIMESTAMP '2026-01-02 10:11:12.345', TIMESTAMP '2026-01-02 10:11:12.345', '{"text":"A, 한","values":[null,2]}'::jsonb)
                RETURNING "request_id"::text
            "#, &key).await?;
        let row = projected_record(
            super::record_by_request_id(&mut *tx, &key).await?,
            "request_id",
            &id,
        )?;
        let data: serde_json::Value =
            serde_json::from_str(row["metadata"].as_str().ok_or("expected a JSON string")?)?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::record_by_request_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_request_id_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "request_id",
            &id,
        )?;
        assert!(
            super::records_by_request_id_in(&mut *tx, &[])
                .await?
                .is_empty()
        );
        projected_record(
            super::records_by_start_time_desc(&mut *tx).await?,
            "request_id",
            &id,
        )?;
        Ok(())
    }
}
