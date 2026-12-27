SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT jsonb_build_object(
    'chat', to_jsonb(c) - ARRAY['owner', 'active', 'created_at', 'updated_at'],
    'active', active
)::text AS state FROM "LiteLLM_ChatUIConversation" c WHERE owner = $1 AND id = $2 FOR UPDATE
) AS result
