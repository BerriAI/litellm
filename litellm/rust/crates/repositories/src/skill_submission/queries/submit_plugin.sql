INSERT INTO "LiteLLM_SkillSubmission" AS r ("plugin_name", "operation", "proposal_json", "submitted_by", "base_plugin_id", "base_updated_at", "id", "archive_content")
SELECT v."plugin_name",
        v."operation",
        v."proposal_json",
        v."submitted_by",
        v."base_plugin_id",
        v."base_updated_at",
        gen_random_uuid()::text,
        $2::bytea
FROM jsonb_populate_record(NULL::"LiteLLM_SkillSubmission", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'archive_content', replace(encode(r."archive_content", 'base64'), E'\n', ''),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'base_updated_at', to_char(r."base_updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'reviewed_at', to_char(r."reviewed_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
