//! Reads `LiteLLM_TagTable` rows with their budgets, and the bounded list of tag names the registry caches.

use chrono::NaiveDateTime;
use sqlx::{PgExecutor, types::Json};

use litellm_db::Error;

use crate::{RawJson, budget::Budget, utc_timestamp};

/// One `LiteLLM_TagTable` row and the `LiteLLM_BudgetTable` row its `budget_id` names, if it exists.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(serde::Serialize)]
pub struct Tag {
    tag_name: String,
    description: Option<String>,
    models: Vec<String>,
    model_info: Option<RawJson>,
    spend: f64,
    budget_id: Option<String>,
    #[serde(with = "utc_timestamp")]
    created_at: NaiveDateTime,
    created_by: Option<String>,
    #[serde(with = "utc_timestamp")]
    updated_at: NaiveDateTime,
    litellm_budget_table: Option<Json<Budget>>,
}

/// The rows for `tag_names` that exist, in no particular order.
pub(super) async fn find_tags(
    executor: impl PgExecutor<'_>,
    tag_names: &[String],
) -> Result<Vec<Tag>, Error> {
    Ok(
        sqlx::query_file_as!(Tag, "src/tag/queries/find_tags.sql", tag_names)
            .fetch_all(executor)
            .await?,
    )
}

/// Up to `limit` tag names, in no particular order. The registry asks for one more than it can hold to
/// tell a full table from an overflowing one.
pub(super) async fn find_tag_names(
    executor: impl PgExecutor<'_>,
    limit: i64,
) -> Result<Vec<String>, Error> {
    Ok(
        sqlx::query_file_scalar!("src/tag/queries/find_tag_names.sql", limit)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_tag_name_in_with_budget(
    executor: impl sqlx::PgExecutor<'_>,
    tag_name_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/tag/queries/records_by_tag_name_in_with_budget.sql",
        tag_name_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_tag_name_in(
    executor: impl sqlx::PgExecutor<'_>,
    tag_name_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/tag/queries/records_by_tag_name_in.sql", tag_name_in)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn delete_by_tag_name(
    executor: impl sqlx::PgExecutor<'_>,
    tag_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/tag/queries/delete_by_tag_name.sql", tag_name)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn record_by_tag_name(
    executor: impl sqlx::PgExecutor<'_>,
    tag_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/tag/queries/record_by_tag_name.sql", tag_name)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn creation_times(
    executor: impl sqlx::PgExecutor<'_>,
    tag_names: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/tag/queries/creation_times.sql", tag_names)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn increment_spend(
    executor: impl sqlx::PgExecutor<'_>,
    tag_name: &str,
    cost: f64,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/tag/queries/increment_spend.sql", tag_name, cost)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn tags_with_budgets(
    executor: impl sqlx::PgExecutor<'_>,
    names: Option<&[String]>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/tag/queries/tags_with_budgets.sql", names)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn insert_tag(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/tag/queries/insert_tag.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn change_tag(
    executor: impl sqlx::PgExecutor<'_>,
    tag_name: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/tag/queries/change_tag.sql",
        tag_name,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn rows_for_spend_reset(
    executor: impl sqlx::PgExecutor<'_>,
    budget_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/tag/queries/rows_for_spend_reset.sql", budget_ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn reset_linked_spend(
    executor: impl sqlx::PgExecutor<'_>,
    budgets: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/tag/queries/reset_linked_spend.sql",
        sqlx::types::Json(budgets) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn lock_reset_rows(
    executor: impl sqlx::PgExecutor<'_>,
    budget_ids: &[String],
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!("src/tag/queries/lock_reset_rows.sql", budget_ids)
        .fetch_all(executor)
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use rstest::rstest;
    use sqlx::{PgPool, Postgres, Transaction};

    use super::{find_tag_names, find_tags};
    use crate::test_support::{database_pool, insert_budget};

    async fn insert_tags(tx: &mut Transaction<'_, Postgres>) -> Result<(), sqlx::Error> {
        insert_budget(tx, "tag-budget").await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        let result = sqlx::query(
            r#"
            INSERT INTO "LiteLLM_TagTable" (tag_name, description, models, model_info, spend, budget_id)
            VALUES ('tag-a', 'first', '{m1}', '{"id1": "m1"}', 1.5, 'tag-budget'),
                   ('tag-b', NULL, NULL, NULL, 0, NULL)
            "#,
        )
        .execute(&mut **tx)
        .await;
        result.map(|_| ())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn reads_requested_tags_with_budgets(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_tags(&mut tx).await?;

        let mut found = find_tags(
            &mut *tx,
            &[
                "tag-a".to_owned(),
                "tag-b".to_owned(),
                "tag-missing".to_owned(),
            ],
        )
        .await?;
        found.sort_by(|left, right| left.tag_name.cmp(&right.tag_name));

        assert_eq!(
            found
                .iter()
                .map(|tag| (
                    tag.tag_name.as_str(),
                    tag.description.as_deref(),
                    tag.models.clone(),
                    tag.model_info.as_ref().map(|info| info.get()),
                    tag.spend,
                    tag.litellm_budget_table
                        .as_ref()
                        .map(|budget| budget.budget_id.as_str()),
                ))
                .collect::<Vec<_>>(),
            vec![
                (
                    "tag-a",
                    Some("first"),
                    vec!["m1".to_owned()],
                    Some(r#"{"id1": "m1"}"#),
                    1.5,
                    Some("tag-budget"),
                ),
                ("tag-b", None, vec![], None, 0.0, None),
            ]
        );
        Ok(())
    }

    #[rstest]
    #[case::under_limit(10, 2)]
    #[case::at_limit(1, 1)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn tag_names_stop_at_limit(
        #[case] limit: i64,
        #[case] expected: usize,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture cleanup is outside the compile-checked query set"
        )]
        sqlx::query(r#"DELETE FROM "LiteLLM_TagTable""#)
            .execute(&mut *tx)
            .await?;
        insert_tags(&mut tx).await?;

        assert_eq!(find_tag_names(&mut *tx, limit).await?.len(), expected);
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
    async fn tag_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                WITH budget_row AS (
                    INSERT INTO "LiteLLM_BudgetTable" ("budget_id", "created_by", "updated_by")
                    VALUES ($1::text, $1::text, $1::text)
                    RETURNING "budget_id"
                ),
                tag_row AS (
                    INSERT INTO "LiteLLM_TagTable" ("tag_name", "model_info", "budget_id")
                    VALUES ($1::text, '{"text":"A, 한","values":[null,2]}'::jsonb, $1::text)
                    RETURNING "tag_name"
                )
                SELECT "tag_name"::text FROM tag_row
            "#,
            &key,
        )
        .await?;
        let row = projected_record(
            super::records_by_tag_name_in_with_budget(&mut *tx, std::slice::from_ref(&key)).await?,
            "tag_name",
            &id,
        )?;
        let data: serde_json::Value =
            serde_json::from_str(row["model_info"].as_str().ok_or("expected a JSON string")?)?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert_eq!(row["litellm_budget_table"]["budget_id"], key);
        assert!(
            super::records_by_tag_name_in_with_budget(&mut *tx, &[])
                .await?
                .is_empty()
        );
        projected_record(
            super::records_by_tag_name_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "tag_name",
            &id,
        )?;
        Ok(())
    }
}
