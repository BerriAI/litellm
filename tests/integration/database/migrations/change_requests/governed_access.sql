-- Disposable pilot databases only. Build this index concurrently before live enablement.
CREATE INDEX governed_agent_group_assigned_keys_idx
    ON "LiteLLM_AccessGroupTable" USING GIN (assigned_key_ids);
