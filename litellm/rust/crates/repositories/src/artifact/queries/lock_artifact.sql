SELECT to_jsonb(result) || jsonb_build_object('updated_at', to_char(result."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson"
FROM (
SELECT storage_url, updated_at FROM "LiteLLM_ArtifactTable" WHERE artifact_id = $1 FOR UPDATE
) AS result
