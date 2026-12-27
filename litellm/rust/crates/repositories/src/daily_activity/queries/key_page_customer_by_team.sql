WITH scoped AS NOT MATERIALIZED (
    SELECT r.*, end_user_id AS scope_entity
    FROM "LiteLLM_DailyEndUserSpend" r
    WHERE date >= $1::text AND date <= $2::text
      AND ($3::text[] IS NULL OR end_user_id = ANY($3))
      AND (end_user_id IS NULL OR end_user_id <> ALL($4::text[]))
      AND ($5::text[] IS NULL OR api_key = ANY($5))
      AND (($6::jsonb ->> 'model') IS NULL OR model = ($6 ->> 'model')
           OR (($6 ->> 'model') = ($6 ->> 'unknown_model') AND NULLIF(model, '') IS NULL))
)
, scoped_keys AS MATERIALIZED (
    SELECT DISTINCT api_key FROM scoped
), direct AS MATERIALIZED (
    SELECT s.api_key, k.token, k.team_id
    FROM scoped_keys s
    LEFT JOIN LATERAL (
        SELECT v.token, v.team_id FROM (
            SELECT token, team_id, 0 AS priority, NULL::timestamp AS deleted_at
            FROM "LiteLLM_VerificationToken"
            UNION ALL
            SELECT token, team_id, 1 AS priority, deleted_at
            FROM "LiteLLM_DeletedVerificationToken"
        ) v
        WHERE v.token = s.api_key ORDER BY priority, deleted_at DESC LIMIT 1
    ) k ON TRUE
), missing AS MATERIALIZED (
    SELECT api_key FROM direct WHERE token IS NULL AND api_key ~ '^[0-9a-f]{64}$'
), active_recovered AS MATERIALIZED (
    SELECT encode(sha256(convert_to(token, 'UTF8')), 'hex') AS digest, team_id
    FROM "LiteLLM_VerificationToken"
    WHERE EXISTS (SELECT 1 FROM missing)
      AND encode(sha256(convert_to(token, 'UTF8')), 'hex') = ANY(ARRAY(SELECT api_key FROM missing))
), still_missing AS MATERIALIZED (
    SELECT api_key FROM missing WHERE NOT EXISTS (
        SELECT 1 FROM active_recovered WHERE digest = missing.api_key
    )
), deleted_recovered AS MATERIALIZED (
    SELECT DISTINCT ON (token) encode(sha256(convert_to(token, 'UTF8')), 'hex') AS digest, team_id
    FROM "LiteLLM_DeletedVerificationToken"
    WHERE EXISTS (SELECT 1 FROM still_missing)
      AND encode(sha256(convert_to(token, 'UTF8')), 'hex') = ANY(ARRAY(SELECT api_key FROM still_missing))
    ORDER BY token, deleted_at DESC
), customer_keys AS MATERIALIZED (
    SELECT d.api_key, COALESCE(NULLIF(
        CASE WHEN d.token IS NOT NULL THEN d.team_id ELSE COALESCE(a.team_id, h.team_id) END,
        ''), 'Unassigned') AS team_id
    FROM direct d LEFT JOIN active_recovered a ON d.api_key = a.digest
    LEFT JOIN deleted_recovered h ON d.api_key = h.digest
), activity AS NOT MATERIALIZED (
    SELECT scoped.* FROM scoped
    WHERE ($6 -> 'team_ids') IS NULL OR api_key IN (
        SELECT api_key FROM customer_keys
        WHERE team_id IN (SELECT jsonb_array_elements_text($6 -> 'team_ids'))
    )
)
, ranked AS (
    SELECT api_key, COALESCE(SUM(spend), 0)::float AS spend,
                    COALESCE(SUM(prompt_tokens), 0)::bigint AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0)::bigint AS completion_tokens,
                    (COALESCE(SUM(prompt_tokens), 0) + COALESCE(SUM(completion_tokens), 0))::bigint AS total_tokens,
                    COALESCE(SUM(api_requests), 0)::bigint AS api_requests,
                    COALESCE(SUM(successful_requests), 0)::bigint AS successful_requests,
                    COALESCE(SUM(failed_requests), 0)::bigint AS failed_requests,
                    COALESCE(SUM(cache_read_input_tokens), 0)::bigint AS cache_read_input_tokens,
                    COALESCE(SUM(cache_creation_input_tokens), 0)::bigint AS cache_creation_input_tokens, SUM(spend::numeric) AS rank_spend
    FROM activity WHERE api_key <> ($6 ->> 'sentinel') GROUP BY api_key
)
SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT (SELECT COUNT(*) FROM ranked)::bigint AS total_api_keys, page.*
    FROM (SELECT 1) AS one
    LEFT JOIN LATERAL (
        SELECT * FROM ranked ORDER BY rank_spend DESC, CASE WHEN api_key = '' THEN ($6 ->> 'unattributed')
                                                       WHEN api_key = ($6 ->> 'unattributed') OR api_key LIKE 'raw:%' THEN 'raw:' || api_key ELSE api_key END
        LIMIT $7 OFFSET $8
    ) AS page ON TRUE
) result
