SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT access_group_id FROM "LiteLLM_AccessGroupTable"
WHERE access_group_id = ANY($1::TEXT[])
ORDER BY access_group_id COLLATE "C" FOR UPDATE
) AS result
