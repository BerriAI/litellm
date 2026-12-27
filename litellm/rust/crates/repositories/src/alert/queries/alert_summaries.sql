SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT a.id::text, a.type, a.resource_type, a.created_at AT TIME ZONE 'UTC' AS created_at,
    LEFT(COALESCE(k.key_alias, t.team_alias, u.user_alias, a.evidence->>'provider_model',
        CASE WHEN a.resource_type = 'model' THEN a.resource_id ELSE a.resource_type END), 120) AS resource_name,
    CASE WHEN a.type = 'prompt_cache' THEN NULL ELSE jsonb_build_object(
        'value', a.evidence->'value', 'baseline', a.evidence->'baseline',
        'unit', a.evidence->'unit', 'sample_size', a.evidence->'sample_size') END AS evidence,
    (a.evidence->>'consecutive_misses')::bigint AS misses
FROM "LiteLLM_Alert" a
LEFT JOIN "LiteLLM_VerificationToken" k ON a.resource_type = 'key' AND k.token = a.resource_id
LEFT JOIN "LiteLLM_TeamTable" t ON a.resource_type = 'team' AND t.team_id = a.resource_id
LEFT JOIN "LiteLLM_UserTable" u ON a.resource_type = 'user' AND u.user_id = a.resource_id
WHERE a.id > $1 AND a.id <= $2 AND a.status = 'open' AND a.type = ANY($3::text[])
ORDER BY a.id DESC LIMIT 5
) AS result
