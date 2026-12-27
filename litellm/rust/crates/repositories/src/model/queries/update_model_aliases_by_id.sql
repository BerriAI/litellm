UPDATE "LiteLLM_ModelTable" AS r
SET "aliases" = $2,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."id" = $1
RETURNING (to_jsonb(r) - 'aliases') || jsonb_build_object(
    'model_aliases', r."aliases"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
