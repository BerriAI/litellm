WITH scoped AS NOT MATERIALIZED (
    SELECT r.*, CASE $6::jsonb ->> 'field' WHEN 'customer_member_id' THEN customer_member_id WHEN 'customer_team_id' THEN customer_team_id WHEN 'customer_org_id' THEN customer_org_id END AS scope_entity
    FROM "LiteLLM_DailyCustomerMemberSpend" r
    WHERE date >= $1::text AND date <= $2::text
      AND ($3::text[] IS NULL OR CASE $6::jsonb ->> 'field' WHEN 'customer_member_id' THEN customer_member_id WHEN 'customer_team_id' THEN customer_team_id WHEN 'customer_org_id' THEN customer_org_id END = ANY($3))
      AND (CASE $6::jsonb ->> 'field' WHEN 'customer_member_id' THEN customer_member_id WHEN 'customer_team_id' THEN customer_team_id WHEN 'customer_org_id' THEN customer_org_id END IS NULL OR CASE $6::jsonb ->> 'field' WHEN 'customer_member_id' THEN customer_member_id WHEN 'customer_team_id' THEN customer_team_id WHEN 'customer_org_id' THEN customer_org_id END <> ALL($4::text[]))
      AND ($5::text[] IS NULL OR api_key = ANY($5))
      AND (($6::jsonb ->> 'model') IS NULL OR model = ($6 ->> 'model')
           OR (($6 ->> 'model') = ($6 ->> 'unknown_model') AND NULLIF(model, '') IS NULL))
      AND (($6 ->> 'app') IS NULL OR app_id = ($6 ->> 'app'))
      AND (($6 ->> 'app_group') IS NULL OR app_group_id = ($6 ->> 'app_group'))
)
, activity AS NOT MATERIALIZED (SELECT * FROM scoped)
, expanded AS NOT MATERIALIZED (
    SELECT a.*, NULL::text AS activity_alias,
           CASE WHEN a.api_key = '' THEN 'Unattributed' ELSE COALESCE(vt.key_alias, dvt.key_alias) END AS recorded_alias,
           COALESCE(vt.user_id, dvt.user_id) AS recorded_user, u.user_email AS recorded_email,
           CASE WHEN $7 = 'daily_with_keys' AND jsonb_typeof(COALESCE(vt.metadata, dvt.metadata)) = 'object'
                THEN (COALESCE(vt.metadata, dvt.metadata) - $12::text[])::text END AS key_info,
           CASE WHEN jsonb_typeof(u.metadata) = 'object' THEN (u.metadata - $12)::text END AS user_info
    FROM activity a
    LEFT JOIN "LiteLLM_VerificationToken" vt ON vt.token = a.api_key AND ($7 = 'daily_with_users' OR a.api_key <> '')
    LEFT JOIN LATERAL (
        SELECT key_alias, user_id, metadata
        FROM "LiteLLM_DeletedVerificationToken" WHERE token = a.api_key
        ORDER BY deleted_at DESC LIMIT 1
    ) dvt ON vt.token IS NULL AND ($7 = 'daily_with_users' OR a.api_key <> '')
    LEFT JOIN "LiteLLM_UserTable" u ON u.user_id = COALESCE(vt.user_id, dvt.user_id)
    WHERE $7::text = 'daily' OR a.api_key <> ($6 ->> 'sentinel')
), grouped AS NOT MATERIALIZED (
    SELECT *, COALESCE(scope_entity, '') AS export_entity,
           CASE $7
               WHEN 'daily_with_keys' THEN CASE WHEN api_key = '' THEN ($6 ->> 'unattributed')
                                           WHEN api_key = ($6 ->> 'unattributed') OR api_key LIKE 'raw:%' THEN 'raw:' || api_key ELSE api_key END
               WHEN 'daily_with_users' THEN COALESCE(recorded_user, '')
               WHEN 'daily_with_models' THEN COALESCE(NULLIF(model, ''), $6 ->> 'unknown_model')
               ELSE ''
           END AS export_key
    FROM expanded
)
SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT date, export_entity AS entity_id, MAX(activity_alias) AS entity_alias,
           CASE WHEN $7 = 'daily_with_keys' THEN export_key END AS api_key,
           CASE WHEN $7 = 'daily_with_keys' THEN MAX(recorded_alias) END AS key_alias,
           MAX(recorded_user) AS user_id, MAX(recorded_email) AS user_email,
           COALESCE(MIN(key_info), '{}')::jsonb AS key_metadata,
           COALESCE(MIN(user_info), '{}')::jsonb AS user_metadata,
           CASE WHEN $7 = 'daily_with_models' THEN export_key END AS model,
           COALESCE(SUM(spend), 0)::float AS spend,
           0::float AS flat_cost,
           COALESCE(SUM(prompt_tokens), 0)::bigint AS prompt_tokens,
           COALESCE(SUM(completion_tokens), 0)::bigint AS completion_tokens,
           COALESCE(SUM(api_requests), 0)::bigint AS api_requests,
           COALESCE(SUM(successful_requests), 0)::bigint AS successful_requests,
           COALESCE(SUM(failed_requests), 0)::bigint AS failed_requests,
           COALESCE(SUM(cache_read_input_tokens), 0)::bigint AS cache_read_input_tokens,
           COALESCE(SUM(cache_creation_input_tokens), 0)::bigint AS cache_creation_input_tokens
    FROM grouped
    WHERE $8::text IS NULL OR (date, export_entity, export_key) > ($8, $9::text, $10::text)
    GROUP BY date, export_entity, export_key
    ORDER BY date, export_entity, export_key
    LIMIT $11
) result
