UPDATE "LiteLLM_MCPServerOAuthClient" AS r
SET "credentials" = $2,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."server_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'credentials', r."credentials"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
