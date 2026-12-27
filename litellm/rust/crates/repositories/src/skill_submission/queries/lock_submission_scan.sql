SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT scan_json FROM "LiteLLM_SkillSubmission" WHERE id = $1 FOR UPDATE
) AS result
