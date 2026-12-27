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
