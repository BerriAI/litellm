//! Flushes the rollup tally with additive upserts (design §8.26.3): two writers that flush the
//! same key add to each other, never overwrite.

use std::time::Duration;

use litellm_domain::request_log::Drained;
use sqlx::PgPool;

use crate::ids::to_uuid;

fn id_text<I: Into<ulid::Ulid>>(id: Option<I>) -> String {
    id.map(|i| to_uuid(i.into()).to_string())
        .unwrap_or_default()
}

/// Writes `drained` in one transaction; nothing is written when any statement fails, so the
/// caller can put the tally back and retry.
pub async fn flush_rollups(
    pool: &PgPool,
    drained: &Drained,
    statement_timeout: Duration,
) -> Result<(), sqlx::Error> {
    let mut tx = pool.begin().await?;
    sqlx::query!("SET LOCAL synchronous_commit = off")
        .execute(&mut *tx)
        .await?;
    sqlx::query_scalar!(
        "SELECT set_config('statement_timeout', $1, true)",
        format!("{}ms", statement_timeout.as_millis().max(1))
    )
    .fetch_one(&mut *tx)
    .await?;
    if !drained.requests.is_empty() {
        let k = &drained.requests;
        let day = k
            .iter()
            .map(|(key, _)| key.day.to_string())
            .collect::<Vec<String>>();
        let org = k
            .iter()
            .map(|(key, _)| id_text(key.org_id.map(|i| i.ulid())))
            .collect::<Vec<String>>();
        let team = k
            .iter()
            .map(|(key, _)| id_text(key.team_id.map(|i| i.ulid())))
            .collect::<Vec<String>>();
        let project = k
            .iter()
            .map(|(key, _)| id_text(key.project_id.map(|i| i.ulid())))
            .collect::<Vec<String>>();
        let key_id = k
            .iter()
            .map(|(key, _)| id_text(key.key_id.map(|i| i.ulid())))
            .collect::<Vec<String>>();
        let user = k
            .iter()
            .map(|(key, _)| id_text(key.user_id.map(|i| i.ulid())))
            .collect::<Vec<String>>();
        let end_user = k
            .iter()
            .map(|(key, _)| id_text(key.end_user_id.map(|i| i.ulid())))
            .collect::<Vec<String>>();
        let agent = k
            .iter()
            .map(|(key, _)| id_text(key.agent_id.map(|i| i.ulid())))
            .collect::<Vec<String>>();
        let group = k
            .iter()
            .map(|(key, _)| id_text(key.served_group_id.map(|i| i.ulid())))
            .collect::<Vec<String>>();
        let provider = k
            .iter()
            .map(|(key, _)| key.provider.clone().unwrap_or_default())
            .collect::<Vec<String>>();
        let deployment = k
            .iter()
            .map(|(key, _)| id_text(key.deployment_id.map(|i| i.ulid())))
            .collect::<Vec<String>>();
        let family = k
            .iter()
            .map(|(key, _)| key.route_family.as_str().to_owned())
            .collect::<Vec<String>>();
        let status = k
            .iter()
            .map(|(key, _)| i32::from(key.http_status))
            .collect::<Vec<i32>>();
        let cache_hit = k
            .iter()
            .map(|(key, _)| key.cache_hit)
            .collect::<Vec<bool>>();
        let kind = k
            .iter()
            .map(|(key, _)| key.client_kind.name().to_owned())
            .collect::<Vec<String>>();
        let n = |f: fn(&litellm_domain::request_log::RollupCounts) -> i64| {
            k.iter().map(|(_, c)| f(c)).collect::<Vec<i64>>()
        };
        let requests = n(|c| c.requests);
        let errors = n(|c| c.errors);
        let sampled = n(|c| c.sampled_logs);
        let duration = n(|c| c.duration_ms_sum);
        let ttft_sum = n(|c| c.ttft_ms_sum);
        let ttft_count = n(|c| c.ttft_count);
        let input = n(|c| c.input_tokens);
        let output = n(|c| c.output_tokens);
        let cache_read = n(|c| c.cache_read_tokens);
        let cache_write = n(|c| c.cache_write_tokens);
        sqlx::query!(
            r#"INSERT INTO request_rollups (day, org_id, team_id, project_id, key_id, user_id, end_user_id, agent_id,
                 served_group_id, provider, deployment_id, route_family, http_status, cache_hit, client_kind,
                 requests, errors, sampled_logs, duration_ms_sum, ttft_ms_sum, ttft_count, input_tokens,
                 output_tokens, cache_read_tokens, cache_write_tokens)
               SELECT t.day::date, NULLIF(t.org, '')::uuid, NULLIF(t.team, '')::uuid, NULLIF(t.project, '')::uuid,
                      NULLIF(t.key_id, '')::uuid, NULLIF(t.usr, '')::uuid, NULLIF(t.end_user, '')::uuid,
                      NULLIF(t.agent, '')::uuid, NULLIF(t.grp, '')::uuid, NULLIF(t.provider, ''),
                      NULLIF(t.deployment, '')::uuid, t.family, t.status::smallint, t.cache_hit, t.kind,
                      t.requests, t.errors, t.sampled, t.duration, t.ttft_sum, t.ttft_count, t.input, t.output,
                      t.cache_read, t.cache_write
                 FROM UNNEST($1::text[], $2::text[], $3::text[], $4::text[], $5::text[], $6::text[], $7::text[],
                             $8::text[], $9::text[], $10::text[], $11::text[], $12::text[], $13::int[], $14::bool[],
                             $15::text[], $16::bigint[], $17::bigint[], $18::bigint[], $19::bigint[], $20::bigint[],
                             $21::bigint[], $22::bigint[], $23::bigint[], $24::bigint[], $25::bigint[])
                      AS t(day, org, team, project, key_id, usr, end_user, agent, grp, provider, deployment, family,
                           status, cache_hit, kind, requests, errors, sampled, duration, ttft_sum, ttft_count, input,
                           output, cache_read, cache_write)
               ON CONFLICT (day, org_id, team_id, project_id, key_id, user_id, end_user_id, agent_id, served_group_id,
                            provider, deployment_id, route_family, http_status, cache_hit, client_kind)
               DO UPDATE SET requests = request_rollups.requests + EXCLUDED.requests,
                             errors = request_rollups.errors + EXCLUDED.errors,
                             sampled_logs = request_rollups.sampled_logs + EXCLUDED.sampled_logs,
                             duration_ms_sum = request_rollups.duration_ms_sum + EXCLUDED.duration_ms_sum,
                             ttft_ms_sum = request_rollups.ttft_ms_sum + EXCLUDED.ttft_ms_sum,
                             ttft_count = request_rollups.ttft_count + EXCLUDED.ttft_count,
                             input_tokens = request_rollups.input_tokens + EXCLUDED.input_tokens,
                             output_tokens = request_rollups.output_tokens + EXCLUDED.output_tokens,
                             cache_read_tokens = request_rollups.cache_read_tokens + EXCLUDED.cache_read_tokens,
                             cache_write_tokens = request_rollups.cache_write_tokens + EXCLUDED.cache_write_tokens"#,
            &day, &org, &team, &project, &key_id, &user, &end_user, &agent, &group, &provider, &deployment,
            &family, &status, &cache_hit, &kind, &requests, &errors, &sampled, &duration, &ttft_sum,
            &ttft_count, &input, &output, &cache_read, &cache_write,
        )
        .execute(&mut *tx)
        .await?;
    }
    if !drained.tools.is_empty() {
        let k = &drained.tools;
        let day = k
            .iter()
            .map(|(key, _)| key.day.to_string())
            .collect::<Vec<String>>();
        let server = k
            .iter()
            .map(|(key, _)| id_text(Some(key.mcp_server_id.ulid())))
            .collect::<Vec<String>>();
        let tool = k
            .iter()
            .map(|(key, _)| key.tool_name.clone())
            .collect::<Vec<String>>();
        let org = k
            .iter()
            .map(|(key, _)| id_text(key.org_id.map(|i| i.ulid())))
            .collect::<Vec<String>>();
        let team = k
            .iter()
            .map(|(key, _)| id_text(key.team_id.map(|i| i.ulid())))
            .collect::<Vec<String>>();
        let calls = k.iter().map(|(_, c)| c.calls).collect::<Vec<i64>>();
        let errors = k.iter().map(|(_, c)| c.errors).collect::<Vec<i64>>();
        let duration = k
            .iter()
            .map(|(_, c)| c.duration_ms_sum)
            .collect::<Vec<i64>>();
        sqlx::query!(
            r#"INSERT INTO tool_call_rollups (day, mcp_server_id, tool_name, org_id, team_id, calls, errors, duration_ms_sum)
               SELECT t.day::date, t.server::uuid, t.tool, NULLIF(t.org, '')::uuid, NULLIF(t.team, '')::uuid,
                      t.calls, t.errors, t.duration
                 FROM UNNEST($1::text[], $2::text[], $3::text[], $4::text[], $5::text[], $6::bigint[],
                             $7::bigint[], $8::bigint[])
                      AS t(day, server, tool, org, team, calls, errors, duration)
               ON CONFLICT (day, mcp_server_id, tool_name, org_id, team_id)
               DO UPDATE SET calls = tool_call_rollups.calls + EXCLUDED.calls,
                             errors = tool_call_rollups.errors + EXCLUDED.errors,
                             duration_ms_sum = tool_call_rollups.duration_ms_sum + EXCLUDED.duration_ms_sum"#,
            &day, &server, &tool, &org, &team, &calls, &errors, &duration,
        )
        .execute(&mut *tx)
        .await?;
    }
    tx.commit().await
}
