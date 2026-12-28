SELECT to_jsonb(r) || jsonb_build_object(
    'param_value', r."param_value"::text,
    'last_run_at', to_char(r."last_run_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_Config" AS r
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
            WHEN 'param_value' THEN r."param_value" #> f.path[2:]
            ELSE NULLIF(to_jsonb(r) -> f.path[1], 'null'::jsonb)
        END AS item, COALESCE(f.arg, 'null'::jsonb) AS arg
        OFFSET 0
    ) AS v
) @@ ($1::jsonb ->> 'match')::jsonpath
LIMIT 1
