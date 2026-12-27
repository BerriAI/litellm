WITH scoped AS NOT MATERIALIZED (
    SELECT r.*, organization_id AS scope_entity
    FROM "LiteLLM_DailyOrganizationSpend" r
    WHERE date >= $1::text AND date <= $2::text
      AND ($3::text[] IS NULL OR organization_id = ANY($3))
      AND (organization_id IS NULL OR organization_id <> ALL($4::text[]))
      AND ($5::text[] IS NULL OR api_key = ANY($5))
      AND (($6::jsonb ->> 'model') IS NULL OR model = ($6 ->> 'model')
           OR (($6 ->> 'model') = ($6 ->> 'unknown_model') AND NULLIF(model, '') IS NULL))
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
