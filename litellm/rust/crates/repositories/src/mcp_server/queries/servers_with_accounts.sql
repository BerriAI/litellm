SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT server_id FROM "LiteLLM_MCPServerTable" s WHERE server_id = ANY($1::text[]) AND COALESCE(to_jsonb(s) -> 'additional_auth', 'null') NOT IN ('null', '[]')
) AS result
