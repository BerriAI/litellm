SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT id FROM "LiteLLM_SkillSubmission" WHERE id = $1 FOR UPDATE
) AS result
