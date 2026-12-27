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
, ranked AS (
    SELECT NULLIF(scope_entity, '') AS user_id, COALESCE(SUM(spend), 0)::float AS spend,
                                                COALESCE(SUM(prompt_tokens), 0)::bigint AS prompt_tokens,
                                                COALESCE(SUM(completion_tokens), 0)::bigint AS completion_tokens,
                                                (COALESCE(SUM(prompt_tokens), 0) + COALESCE(SUM(completion_tokens), 0))::bigint AS total_tokens,
                                                COALESCE(SUM(api_requests), 0)::bigint AS api_requests,
                                                COALESCE(SUM(successful_requests), 0)::bigint AS successful_requests,
                                                COALESCE(SUM(failed_requests), 0)::bigint AS failed_requests, SUM(spend::numeric) AS rank_spend
    FROM activity GROUP BY NULLIF(scope_entity, '')
)
SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT (SELECT COUNT(*) FROM ranked)::bigint AS total_users, page.*
    FROM (SELECT 1) AS one
    LEFT JOIN LATERAL (
        SELECT * FROM ranked ORDER BY rank_spend DESC, user_id ASC NULLS LAST
        LIMIT $7 OFFSET $8
    ) AS page ON TRUE
) result
