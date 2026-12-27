SELECT to_jsonb(r) || jsonb_build_object(
    'param_value', r."param_value"::text,
    'last_run_at', to_char(r."last_run_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_Config" AS r
WHERE NOT EXISTS (
    SELECT 1 FROM jsonb_each($1::jsonb) AS predicate(column_name, expected)
    WHERE (to_jsonb(r) -> predicate.column_name) IS DISTINCT FROM predicate.expected
)
LIMIT 1
