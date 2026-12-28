pub(super) async fn usage_logs(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_ids: Option<&[String]>,
    policy_id: Option<&str>,
    start: Option<chrono::DateTime<chrono::Utc>>,
    end: Option<chrono::DateTime<chrono::Utc>>,
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log_guardrail_index/queries/usage_logs.sql",
        guardrail_ids,
        policy_id,
        start,
        end,
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

fn verdict(status: &str) -> (u8, &'static str) {
    let value = status.to_lowercase();
    if value == "not_run" {
        (0, "not_run")
    } else if value.contains("intervened") || value.contains("block") {
        (3, "blocked")
    } else if value.contains("flagged") || value.contains("fail") || value.contains("error") {
        (2, "flagged")
    } else {
        (1, "passed")
    }
}

fn legacy_verdict(text: &str, guardrail: &str) -> Option<(u8, &'static str)> {
    let metadata: serde_json::Value = serde_json::from_str(text).ok()?;
    metadata["guardrail_information"]
        .as_array()?
        .iter()
        .filter(|entry| {
            entry["guardrail_id"]
                .as_str()
                .filter(|id| !id.is_empty())
                .or_else(|| entry["guardrail_name"].as_str())
                == Some(guardrail)
        })
        .map(|entry| verdict(entry["guardrail_status"].as_str().unwrap_or_default()))
        .max()
}

pub(super) async fn usage_action_page(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_ids: Option<&[String]>,
    policy_id: Option<&str>,
    window: (
        Option<chrono::DateTime<chrono::Utc>>,
        Option<chrono::DateTime<chrono::Utc>>,
    ),
    action: &str,
    (take, skip): (i64, i64),
) -> Result<(Vec<(String, String)>, i64), litellm_db::Error> {
    use futures_util::TryStreamExt;

    let mut stream = sqlx::query_file!(
        "src/spend_log_guardrail_index/queries/usage_action_page.sql",
        guardrail_ids,
        policy_id,
        window.0,
        window.1
    )
    .fetch(executor);
    let mut matches = Vec::new();
    let mut total = 0;
    while let Some(row) = stream.try_next().await? {
        let best = match row.legacy {
            Some(text) => legacy_verdict(&text, &row.guardrail_id),
            None => row.statuses.iter().map(|s| verdict(s)).max(),
        };
        if best.map_or("passed", |(_, label)| label) != action {
            continue;
        }
        if total >= skip && total - skip < take {
            matches.push((row.request_id, row.guardrail_id));
        }
        total += 1;
    }
    Ok((matches, total))
}

pub(super) async fn usage_log_count(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_ids: Option<&[String]>,
    policy_id: Option<&str>,
    start: Option<chrono::DateTime<chrono::Utc>>,
    end: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log_guardrail_index/queries/usage_log_count.sql",
        guardrail_ids,
        policy_id,
        start,
        end
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn index_guardrails(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/spend_log_guardrail_index/queries/index_guardrails.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

#[cfg(test)]
mod tests {
    use super::usage_action_page;
    use crate::test_support::{database_pool, leave_utc, seed_record};
    use rstest::rstest;
    use sqlx::PgPool;
    use std::error::Error as StdError;

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_policy_pages_individual_guardrail_verdicts_on_the_same_request(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let mut tx = database_pool?.begin().await?;
        leave_utc(&mut tx).await?;
        let id = seed_record(
            &mut tx,
            r#"WITH log AS (
                INSERT INTO "LiteLLM_SpendLogs" (request_id, call_type, api_key, "startTime", "endTime", metadata)
                VALUES ($1, 'acompletion', $1, now(), now(), '{"guardrail_information":[
                    {"guardrail_id":"a","guardrail_status":"check_failed"},
                    {"guardrail_id":"b","guardrail_status":"error"},
                    {"guardrail_id":"c","guardrail_status":"error"},
                    {"guardrail_id":"c","guardrail_status":"BLOCKED"},
                    {"guardrail_id":"d","guardrail_status":"error"}
                ]}') RETURNING request_id
            )
            INSERT INTO "LiteLLM_SpendLogGuardrailIndex" (request_id, guardrail_id, policy_id, start_time)
            SELECT request_id, name, CASE WHEN name <> 'd' THEN request_id END, '2025-02-15 12:00:00'
            FROM log CROSS JOIN unnest(ARRAY['a','b','c','d']) AS name RETURNING request_id"#,
            &uuid::Uuid::new_v4().to_string(),
        ).await?;
        let stamp = "2025-02-15T12:00:00Z".parse()?;
        let window = (Some(stamp), Some(stamp));
        for (skip, expected) in [(0, "b"), (1, "a")] {
            let (rows, total) =
                usage_action_page(&mut *tx, None, Some(&id), window, "flagged", (1, skip)).await?;
            assert_eq!(total, 2);
            assert_eq!(rows, [(id.clone(), expected.to_owned())]);
        }
        let blocked = [String::from("c")];
        let (rows, total) = usage_action_page(
            &mut *tx,
            Some(&blocked),
            Some(&id),
            window,
            "blocked",
            (5, 0),
        )
        .await?;
        assert_eq!(total, 1);
        assert_eq!(rows, [(id, String::from("c"))]);
        Ok(())
    }
}
