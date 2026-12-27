pub(super) async fn upsert_daily_user(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/daily_user_spend/queries/upsert_daily_user.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn keys_using_model(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::KeysUsingModelParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::KeysUsingModelParams {
        model,
        start,
        end,
        offset,
        take,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/daily_user_spend/queries/keys_using_model.sql",
        model,
        start,
        end,
        offset,
        take
    )
    .fetch_all(executor)
    .await?)
}
