SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT (to_jsonb(m) - ARRAY['conversation_id', 'seq', 'created_at'])::text AS message
FROM "LiteLLM_ChatUIMessage" m WHERE conversation_id = $1 ORDER BY seq
) AS result
