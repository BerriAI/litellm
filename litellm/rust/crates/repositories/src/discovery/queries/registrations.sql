SELECT to_jsonb(a) || jsonb_build_object('identity', to_jsonb(i)) AS "registration!: RawJson"
FROM "LiteLLM_AgentsTable" a
LEFT JOIN "LiteLLM_AgentIdentity" i USING (agent_id)
