DELETE FROM "LiteLLM_PolicyAttachmentTable" AS r
WHERE r."attachment_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'teams', COALESCE(to_jsonb(r."teams"), '[]'::jsonb),
    'keys', COALESCE(to_jsonb(r."keys"), '[]'::jsonb),
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'tags', COALESCE(to_jsonb(r."tags"), '[]'::jsonb),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
