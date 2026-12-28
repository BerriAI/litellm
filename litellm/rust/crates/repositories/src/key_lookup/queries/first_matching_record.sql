SELECT to_jsonb(r) || jsonb_build_object(
    'expires', to_char(r."expires", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'aliases', r."aliases"::text,
    'config', r."config"::text,
    'router_settings', r."router_settings"::text,
    'permissions', r."permissions"::text,
    'metadata', r."metadata"::text,
    'budget_reset_at', to_char(r."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'allowed_cache_controls', COALESCE(to_jsonb(r."allowed_cache_controls"), '[]'::jsonb),
    'allowed_routes', COALESCE(to_jsonb(r."allowed_routes"), '[]'::jsonb),
    'allowed_ips', COALESCE(to_jsonb(r."allowed_ips"), '[]'::jsonb),
    'policies', COALESCE(to_jsonb(r."policies"), '[]'::jsonb),
    'access_group_ids', COALESCE(to_jsonb(r."access_group_ids"), '[]'::jsonb),
    'model_spend', r."model_spend"::text,
    'model_max_budget', r."model_max_budget"::text,
    'budget_fallbacks', r."budget_fallbacks"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'settings_updated_at', to_char(r."settings_updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'last_active', to_char(r."last_active", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'last_rotation_at', to_char(r."last_rotation_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'key_rotation_at', to_char(r."key_rotation_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'budget_limits', r."budget_limits"::text
) AS "row!: crate::RawJson"
FROM "LiteLLM_VerificationToken" AS r
WHERE (
    SELECT COALESCE(jsonb_agg(
        CASE f.op
            WHEN 'null' THEN v.item IS NULL
            WHEN 'equals' THEN v.item = f.arg
            WHEN 'lt' THEN v.item < f.arg
            WHEN 'lte' THEN v.item <= f.arg
            WHEN 'gt' THEN v.item > f.arg
            WHEN 'gte' THEN v.item >= f.arg
            WHEN 'like' THEN jsonb_typeof(v.item) = 'string' AND (v.item #>> '{}') LIKE (f.arg #>> '{}')
            WHEN 'ilike' THEN (v.item #>> '{}') ILIKE (f.arg #>> '{}')
            WHEN 'in' THEN v.item = ANY(ARRAY(SELECT jsonb_array_elements(f.arg)))
            WHEN 'inInsensitive' THEN lower(v.item #>> '{}') = ANY(
                ARRAY(SELECT lower(value) FROM jsonb_array_elements_text(f.arg))
            )
            WHEN 'hasEvery' THEN v.item @> f.arg
            WHEN 'hasSome' THEN v.item ?| ARRAY(SELECT jsonb_array_elements_text(f.arg))
            WHEN 'array_contains' THEN jsonb_typeof(v.item) = 'array' AND v.item @> f.arg
            WHEN 'array_starts_with' THEN v.item -> 0 = f.arg
            WHEN 'array_ends_with' THEN v.item -> -1 = f.arg
        END ORDER BY f.position
    ), '[]'::jsonb)
    FROM jsonb_to_recordset($1::jsonb -> 'terms') AS f(position integer, path text[], op text, arg jsonb)
    CROSS JOIN LATERAL (
        SELECT NULLIF(to_jsonb(r) #> f.path, 'null'::jsonb) AS item
        OFFSET 0
    ) AS v
) @@ ($1::jsonb ->> 'match')::jsonpath
LIMIT 1
