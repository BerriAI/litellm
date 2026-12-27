INSERT INTO "LiteLLM_MCPServerOAuthClient" AS r ("server_id", "credentials", "updated_at")
VALUES ($1, $2, (now() AT TIME ZONE 'UTC'))
ON CONFLICT ("server_id") DO UPDATE
SET "credentials" = EXCLUDED."credentials",
    "updated_at" = (now() AT TIME ZONE 'UTC')
RETURNING to_jsonb(r) || jsonb_build_object(
    'credentials', r."credentials"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
