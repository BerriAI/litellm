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
SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT api_key, COALESCE(SUM(spend), 0)::float AS spend,
                    COALESCE(SUM(prompt_tokens), 0)::bigint AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0)::bigint AS completion_tokens,
                    (COALESCE(SUM(prompt_tokens), 0) + COALESCE(SUM(completion_tokens), 0))::bigint AS total_tokens,
                    COALESCE(SUM(api_requests), 0)::bigint AS api_requests,
                    COALESCE(SUM(successful_requests), 0)::bigint AS successful_requests,
                    COALESCE(SUM(failed_requests), 0)::bigint AS failed_requests,
                    COALESCE(SUM(cache_read_input_tokens), 0)::bigint AS cache_read_input_tokens,
                    COALESCE(SUM(cache_creation_input_tokens), 0)::bigint AS cache_creation_input_tokens
    FROM activity
    WHERE api_key <> ($6 ->> 'sentinel')
      AND (
          CASE WHEN api_key = '' THEN ($6 ->> 'unattributed')
          WHEN api_key = ($6 ->> 'unattributed') OR api_key LIKE 'raw:%' THEN 'raw:' || api_key ELSE api_key END ILIKE $7::text ESCAPE '\'
          OR api_key IN (
              SELECT v.token FROM "LiteLLM_VerificationToken" v
              LEFT JOIN "LiteLLM_UserTable" u ON u.user_id = v.user_id
              WHERE v.key_alias ILIKE $7 ESCAPE '\' OR v.user_id ILIKE $7 ESCAPE '\' OR u.user_email ILIKE $7 ESCAPE '\'
              UNION
              SELECT d.token FROM "LiteLLM_DeletedVerificationToken" d
              LEFT JOIN "LiteLLM_UserTable" u ON u.user_id = d.user_id
              WHERE d.key_alias ILIKE $7 ESCAPE '\' OR d.user_id ILIKE $7 ESCAPE '\' OR u.user_email ILIKE $7 ESCAPE '\'
          )
      )
    GROUP BY api_key ORDER BY SUM(spend::numeric) DESC, CASE WHEN api_key = '' THEN ($6 ->> 'unattributed')
          WHEN api_key = ($6 ->> 'unattributed') OR api_key LIKE 'raw:%' THEN 'raw:' || api_key ELSE api_key END
    LIMIT $8
) result
