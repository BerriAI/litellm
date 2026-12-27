DELETE FROM "LiteLLM_SkillsTable" AS r
WHERE r."skill_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'file_content', replace(encode(r."file_content", 'base64'), E'\n', ''),
    'metadata', r."metadata"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
