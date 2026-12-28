use chrono::NaiveDateTime;
use litellm_db::Error;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use sqlx::{PgExecutor, types::Json};

use crate::{RawJson, utc_timestamp};

#[derive(Clone, PartialEq, sqlx::FromRow, Serialize, veil::Redact)]
pub struct WorkflowRun {
    pub run_id: String,
    pub session_id: String,
    pub workflow_type: String,
    pub status: String,
    #[redact(with = "[REDACTED]")]
    pub created_by: Option<String>,
    #[serde(with = "utc_timestamp")]
    pub created_at: NaiveDateTime,
    #[serde(with = "utc_timestamp")]
    pub updated_at: NaiveDateTime,
    pub input: Option<RawJson>,
    pub output: Option<RawJson>,
    pub metadata: Option<RawJson>,
    pub events: Option<Json<Vec<WorkflowEvent>>>,
}

#[macro_rules_attribute::apply(crate::db_row)]
#[derive(Deserialize, Serialize)]
pub struct WorkflowEvent {
    pub event_id: String,
    pub run_id: String,
    pub event_type: String,
    pub step_name: String,
    pub sequence_number: i32,
    pub data: Option<RawJson>,
    #[serde(serialize_with = "utc_timestamp::serialize")]
    pub created_at: NaiveDateTime,
}

#[derive(Clone, PartialEq, sqlx::FromRow, Serialize, veil::Redact)]
pub struct WorkflowMessage {
    pub message_id: String,
    pub run_id: String,
    pub role: String,
    #[redact(with = "[REDACTED]")]
    pub content: String,
    pub sequence_number: i32,
    pub session_id: Option<String>,
    #[serde(with = "utc_timestamp")]
    pub created_at: NaiveDateTime,
}

pub(super) async fn set_status(
    executor: impl PgExecutor<'_>,
    run_id: &str,
    status: &str,
) -> Result<(), Error> {
    sqlx::query_file!("src/workflow/queries/set_status.sql", run_id, status)
        .fetch_one(executor)
        .await?;
    Ok(())
}

pub(super) async fn next_event(executor: impl PgExecutor<'_>, run_id: &str) -> Result<i64, Error> {
    Ok(
        sqlx::query_file_scalar!("src/workflow/queries/next_event.sql", run_id)
            .fetch_one(executor)
            .await?,
    )
}

pub(super) async fn next_message(
    executor: impl PgExecutor<'_>,
    run_id: &str,
) -> Result<i64, Error> {
    Ok(
        sqlx::query_file_scalar!("src/workflow/queries/next_message.sql", run_id)
            .fetch_one(executor)
            .await?,
    )
}

pub(super) async fn create(
    executor: impl PgExecutor<'_>,
    workflow_type: &str,
    created_by: &str,
    input_json: Option<&RawValue>,
    metadata: Option<&RawValue>,
) -> Result<WorkflowRun, Error> {
    Ok(sqlx::query_file_as!(
        WorkflowRun,
        "src/workflow/queries/create.sql",
        workflow_type,
        created_by,
        input_json.map(Json) as _,
        metadata.map(Json) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn find(
    executor: impl PgExecutor<'_>,
    run_id: &str,
    latest: bool,
) -> Result<Option<WorkflowRun>, Error> {
    Ok(
        sqlx::query_file_as!(WorkflowRun, "src/workflow/queries/find.sql", run_id, latest)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn runs(
    executor: impl PgExecutor<'_>,
    workflow_type: Option<&str>,
    statuses: Option<&[String]>,
    owner: Option<&str>,
    limit: i64,
) -> Result<Vec<WorkflowRun>, Error> {
    Ok(sqlx::query_file_as!(
        WorkflowRun,
        "src/workflow/queries/runs.sql",
        workflow_type,
        statuses,
        owner,
        limit
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn update(
    executor: impl PgExecutor<'_>,
    run_id: &str,
    status: Option<&str>,
    output: Option<&RawValue>,
    metadata: Option<&RawValue>,
) -> Result<Option<WorkflowRun>, Error> {
    Ok(sqlx::query_file_as!(
        WorkflowRun,
        "src/workflow/queries/update.sql",
        run_id,
        status,
        output.map(Json) as _,
        metadata.map(Json) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn append_event(
    executor: impl PgExecutor<'_>,
    run_id: &str,
    event_type: &str,
    step_name: &str,
    data: Option<&RawValue>,
    sequence_number: i64,
) -> Result<WorkflowEvent, Error> {
    Ok(sqlx::query_file_as!(
        WorkflowEvent,
        "src/workflow/queries/append_event.sql",
        run_id,
        event_type,
        step_name,
        data.map(Json) as _,
        sequence_number
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn append_message(
    executor: impl PgExecutor<'_>,
    run_id: &str,
    role: &str,
    content: &str,
    session_id: Option<&str>,
    sequence_number: i64,
) -> Result<WorkflowMessage, Error> {
    Ok(sqlx::query_file_as!(
        WorkflowMessage,
        "src/workflow/queries/append_message.sql",
        run_id,
        role,
        content,
        session_id,
        sequence_number
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn events(
    executor: impl PgExecutor<'_>,
    run_id: &str,
    limit: i64,
) -> Result<Vec<WorkflowEvent>, Error> {
    Ok(sqlx::query_file_as!(
        WorkflowEvent,
        "src/workflow/queries/events.sql",
        run_id,
        limit
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn messages(
    executor: impl PgExecutor<'_>,
    run_id: &str,
    limit: i64,
) -> Result<Vec<WorkflowMessage>, Error> {
    Ok(sqlx::query_file_as!(
        WorkflowMessage,
        "src/workflow/queries/messages.sql",
        run_id,
        limit
    )
    .fetch_all(executor)
    .await?)
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use rstest::rstest;
    use serde_json::{json, value::to_raw_value};
    use sqlx::{Acquire, PgPool};

    use super::*;
    use crate::test_support::database_pool;

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn run_filters_keep_the_owner_and_updates_preserve_unsent_fields(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let mut tx = database_pool?.begin().await?;
        let input = to_raw_value(&json!({"body": ["'콤마, $1", null]}))?;
        let kind = uuid::Uuid::new_v4().to_string();
        let row = create(&mut *tx, &kind, "owner", Some(&input), None).await?;
        create(&mut *tx, &kind, "elsewhere", None, None).await?;
        assert_ne!(row.run_id, row.session_id);
        assert!(row.events.is_none());
        let id = &row.run_id;
        let status = ["running".to_owned(), "paused".to_owned()];
        assert!(
            runs(&mut *tx, Some(&kind), Some(&status), Some("owner"), 2)
                .await?
                .is_empty()
        );
        let empty = to_raw_value(&json!({}))?;
        let updated = update(&mut *tx, id, Some("paused"), None, Some(&empty))
            .await?
            .ok_or("run missing")?;
        assert_eq!(updated.input, row.input);
        assert_eq!(serde_json::to_value(&updated.metadata)?, json!({}));
        assert_eq!(
            runs(&mut *tx, Some(&kind), Some(&status), Some("owner"), 2).await?,
            [updated]
        );
        assert_eq!(runs(&mut *tx, Some(&kind), None, None, 2).await?.len(), 2);
        assert_eq!(runs(&mut *tx, Some(&kind), None, None, 1).await?.len(), 1);
        assert!(find(&mut *tx, "unknown-run", true).await?.is_none());
        assert!(
            update(&mut *tx, "unknown-run", Some("paused"), None, None)
                .await?
                .is_none()
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn collisions_leave_each_stream_in_sequence_and_only_the_latest_event_is_included(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let mut tx = database_pool?.begin().await?;
        let run_id = create(&mut *tx, "workflow", "caller", None, None)
            .await?
            .run_id;
        let id = &run_id;
        let started = find(&mut *tx, id, true).await?.ok_or("run missing")?;
        assert!(started.events.ok_or("missing events")?.is_empty());
        let payload = to_raw_value(&json!({"value": [1, 2]}))?;
        let sequence = next_event(&mut *tx, id).await?;
        assert_eq!(sequence, 0);
        let first = append_event(&mut *tx, id, "step.started", "prepare", None, sequence).await?;
        set_status(&mut *tx, id, "running").await?;
        {
            let mut conflict = tx.begin().await?;
            let error = append_event(&mut *conflict, id, "other", "raced", None, sequence)
                .await
                .expect_err("duplicate sequence");
            assert_eq!(
                error.failure(),
                Some(litellm_db::DbFailure::UniqueViolation)
            );
            conflict.rollback().await?;
        }
        let second_sequence = next_event(&mut *tx, id).await?;
        assert_eq!(second_sequence, 1);
        let second = append_event(
            &mut *tx,
            id,
            "custom",
            "finish",
            Some(&payload),
            second_sequence,
        )
        .await?;
        assert_eq!(events(&mut *tx, id, 1).await?, [first]);
        assert_eq!(next_message(&mut *tx, id).await?, 0);
        let message = append_message(&mut *tx, id, "user", "hello", Some("session"), 0).await?;
        {
            let mut conflict = tx.begin().await?;
            let error = append_message(&mut *conflict, id, "user", "raced", None, 0)
                .await
                .expect_err("duplicate sequence");
            assert_eq!(
                error.failure(),
                Some(litellm_db::DbFailure::UniqueViolation)
            );
            conflict.rollback().await?;
        }
        assert_eq!(next_message(&mut *tx, id).await?, 1);
        assert_eq!(messages(&mut *tx, id, 10).await?, [message]);
        let detail = find(&mut *tx, id, true).await?.ok_or("run missing")?;
        assert_eq!(detail.status, "running");
        assert_eq!(detail.events.ok_or("missing latest event")?.0, [second]);
        assert!(
            find(&mut *tx, id, false)
                .await?
                .ok_or("run missing")?
                .events
                .is_none()
        );
        Ok(())
    }
}
