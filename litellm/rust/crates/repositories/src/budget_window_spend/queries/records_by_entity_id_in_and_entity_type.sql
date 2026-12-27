SELECT to_jsonb(r) || jsonb_build_object(
    'window_start', to_char(r."window_start", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_BudgetWindowSpend" AS r
WHERE r."entity_id" = ANY($1::text[])
  AND r."entity_type" = $2
