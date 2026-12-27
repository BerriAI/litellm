INSERT INTO "LiteLLM_ConfigOverrides" AS r ("config_type", "config_value", "updated_at")
VALUES ($1, $2, (now() AT TIME ZONE 'UTC'))
ON CONFLICT ("config_type") DO UPDATE
SET "config_value" = EXCLUDED."config_value",
    "updated_at" = (now() AT TIME ZONE 'UTC')
RETURNING to_jsonb(r) || jsonb_build_object(
    'config_value', r."config_value"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
