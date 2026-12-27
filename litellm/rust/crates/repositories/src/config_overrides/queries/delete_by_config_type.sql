DELETE FROM "LiteLLM_ConfigOverrides" AS r
WHERE r."config_type" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'config_value', r."config_value"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
