SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT 1 AS present FROM "LiteLLM_AccessGroupTable" target JOIN "LiteLLM_AccessGroupTable" owner ON owner.access_group_id <> target.access_group_id WHERE target.access_group_id = $1 AND owner.access_group_name = $2
) AS result
