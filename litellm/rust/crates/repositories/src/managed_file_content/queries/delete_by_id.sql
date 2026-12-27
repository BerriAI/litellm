DELETE FROM "LiteLLM_ManagedFileContentTable" AS r
WHERE r."id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'content', replace(encode(r."content", 'base64'), E'\n', ''),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
