INSERT INTO "LiteLLM_ChatUIConversation" (
    owner, id, title, default_model, a2a_agent_id, pinned, archived, revision,
    a2a_context_id, a2a_task_id, active
) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11::jsonb)
ON CONFLICT (id) DO UPDATE SET
    title = EXCLUDED.title, default_model = EXCLUDED.default_model,
    pinned = EXCLUDED.pinned, archived = EXCLUDED.archived, revision = EXCLUDED.revision,
    a2a_context_id = EXCLUDED.a2a_context_id, a2a_task_id = EXCLUDED.a2a_task_id,
    active = EXCLUDED.active, updated_at = CURRENT_TIMESTAMP
WHERE "LiteLLM_ChatUIConversation".owner = EXCLUDED.owner
