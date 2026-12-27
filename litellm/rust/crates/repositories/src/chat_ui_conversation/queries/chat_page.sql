SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT id, title, default_model, a2a_agent_id, pinned, archived FROM "LiteLLM_ChatUIConversation" WHERE owner = $1 AND id > $2 ORDER BY id LIMIT $3
) AS result
