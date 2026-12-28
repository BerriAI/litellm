SELECT to_jsonb(r) || jsonb_build_object(
    'param_value', r."param_value"::text,
    'last_run_at', to_char(r."last_run_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_Config" AS r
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
