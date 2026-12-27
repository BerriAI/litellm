UPDATE "LiteLLM_SkillSubmission" AS r
SET ("status", "reviewed_by", "reviewed_at", "rejection_reason") = (
    SELECT CASE WHEN $2::jsonb ? 'status' THEN v."status" ELSE r."status" END,
        CASE WHEN $2::jsonb ? 'reviewed_by' THEN v."reviewed_by" ELSE r."reviewed_by" END,
        CASE WHEN $2::jsonb ? 'reviewed_at' THEN v."reviewed_at" ELSE r."reviewed_at" END,
        CASE WHEN $2::jsonb ? 'rejection_reason' THEN v."rejection_reason" ELSE r."rejection_reason" END
    FROM jsonb_populate_record(NULL::"LiteLLM_SkillSubmission", $2::jsonb) AS v
)
WHERE r."id" = $1
