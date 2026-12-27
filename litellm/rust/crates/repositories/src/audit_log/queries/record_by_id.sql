SELECT to_jsonb(r) || jsonb_build_object(
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'before_value', r."before_value"::text,
    'updated_values', r."updated_values"::text
) AS "row!: crate::RawJson"
FROM "LiteLLM_AuditLog" AS r
WHERE r."id" = $1
