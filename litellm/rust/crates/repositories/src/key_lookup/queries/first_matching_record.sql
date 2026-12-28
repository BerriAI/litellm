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
            WHEN 'anyNull' THEN v.item IS NULL OR v.item = 'null'::jsonb
            WHEN 'equals' THEN v.item = v.arg
            WHEN 'lt' THEN CASE WHEN jsonb_typeof(v.item) = jsonb_typeof(v.arg) THEN v.item < v.arg END
            WHEN 'lte' THEN CASE WHEN jsonb_typeof(v.item) = jsonb_typeof(v.arg) THEN v.item <= v.arg END
            WHEN 'gt' THEN CASE WHEN jsonb_typeof(v.item) = jsonb_typeof(v.arg) THEN v.item > v.arg END
            WHEN 'gte' THEN CASE WHEN jsonb_typeof(v.item) = jsonb_typeof(v.arg) THEN v.item >= v.arg END
            WHEN 'ltInsensitive' THEN lower(v.item #>> '{}') < lower(v.arg #>> '{}')
            WHEN 'lteInsensitive' THEN lower(v.item #>> '{}') <= lower(v.arg #>> '{}')
            WHEN 'gtInsensitive' THEN lower(v.item #>> '{}') > lower(v.arg #>> '{}')
            WHEN 'gteInsensitive' THEN lower(v.item #>> '{}') >= lower(v.arg #>> '{}')
            WHEN 'like' THEN CASE WHEN jsonb_typeof(v.item) = 'string' THEN (v.item #>> '{}') LIKE (v.arg #>> '{}') END
            WHEN 'ilike' THEN (v.item #>> '{}') ILIKE (v.arg #>> '{}')
            WHEN 'in' THEN v.item = ANY(ARRAY(SELECT jsonb_array_elements(v.arg)))
            WHEN 'inInsensitive' THEN lower(v.item #>> '{}') = ANY(
                ARRAY(SELECT lower(value) FROM jsonb_array_elements_text(v.arg))
            )
            WHEN 'hasEvery' THEN v.item @> v.arg
            WHEN 'hasSome' THEN v.item ?| ARRAY(SELECT jsonb_array_elements_text(v.arg))
            WHEN 'array_contains' THEN CASE WHEN jsonb_typeof(v.item) = 'array' THEN v.item @> v.arg END
            WHEN 'array_starts_with' THEN CASE WHEN jsonb_typeof(v.item) = 'array' THEN v.item -> 0 = v.arg END
            WHEN 'array_ends_with' THEN CASE WHEN jsonb_typeof(v.item) = 'array' THEN v.item -> -1 = v.arg END
        END ORDER BY f.position
    ), '[]'::jsonb)
    FROM jsonb_to_recordset($1::jsonb -> 'terms') AS f(position integer, path text[], op text, arg jsonb)
    CROSS JOIN LATERAL (
        SELECT CASE f.path[1]
            WHEN 'aliases' THEN r."aliases" #> f.path[2:]
            WHEN 'config' THEN r."config" #> f.path[2:]
            WHEN 'router_settings' THEN r."router_settings" #> f.path[2:]
            WHEN 'permissions' THEN r."permissions" #> f.path[2:]
            WHEN 'metadata' THEN r."metadata" #> f.path[2:]
            WHEN 'model_spend' THEN r."model_spend" #> f.path[2:]
            WHEN 'model_max_budget' THEN r."model_max_budget" #> f.path[2:]
            WHEN 'budget_fallbacks' THEN r."budget_fallbacks" #> f.path[2:]
            WHEN 'budget_limits' THEN r."budget_limits" #> f.path[2:]
            ELSE NULLIF(to_jsonb(r) -> f.path[1], 'null'::jsonb)
        END AS item, COALESCE(f.arg, 'null'::jsonb) AS arg
        OFFSET 0
    ) AS v
) @@ ($1::jsonb ->> 'match')::jsonpath
LIMIT 1
