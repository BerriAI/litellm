UPDATE "LiteLLM_SkillSubmission" AS r
SET ("scan_json") = (
    SELECT CASE WHEN $2::jsonb ? 'scan_json' THEN v."scan_json" ELSE r."scan_json" END
    FROM jsonb_populate_record(NULL::"LiteLLM_SkillSubmission", $2::jsonb) AS v
)
WHERE r."id" = $1
