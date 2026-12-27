SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT COUNT(*) AS count,
       COALESCE(SUM(octet_length(proposal_json)
           + COALESCE(octet_length(archive_content), 0)), 0) AS storage_bytes
FROM "LiteLLM_SkillSubmission" WHERE submitted_by = $1 AND status = 'pending_review'
) AS result
