UPDATE "LiteLLM_OrganizationMembership" AS r
SET "user_role" = $3,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."user_id" = $1
  AND r."organization_id" = $2
RETURNING to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
