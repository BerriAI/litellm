UPDATE "LiteLLM_AgentIdentity" AS r
SET ("active", "revision", "last_authenticated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'active' THEN v."active" ELSE r."active" END,
        CASE WHEN $2::jsonb ? 'revision' THEN v."revision" ELSE r."revision" END,
        CASE WHEN $2::jsonb ? 'last_authenticated_at' THEN v."last_authenticated_at" ELSE r."last_authenticated_at" END
    FROM jsonb_populate_record(NULL::"LiteLLM_AgentIdentity", $2::jsonb) AS v
)
WHERE r."agent_id" = $1
