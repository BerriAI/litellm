UPDATE "LiteLLM_SkillSubmission" AS r
SET ("status", "proposal_json", "scan_json", "archive_content") = (
    SELECT CASE WHEN $2::jsonb ? 'status' THEN v."status" ELSE r."status" END,
        CASE WHEN $2::jsonb ? 'proposal_json' THEN v."proposal_json" ELSE r."proposal_json" END,
        CASE WHEN $2::jsonb ? 'scan_json' THEN v."scan_json" ELSE r."scan_json" END,
        $3::bytea
    FROM jsonb_populate_record(NULL::"LiteLLM_SkillSubmission", $2::jsonb) AS v
)
WHERE r."id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'archive_content', replace(encode(r."archive_content", 'base64'), E'\n', ''),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'base_updated_at', to_char(r."base_updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'reviewed_at', to_char(r."reviewed_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
