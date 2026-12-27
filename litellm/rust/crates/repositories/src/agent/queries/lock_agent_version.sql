SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT agent_name, agent_card_params, litellm_params, static_headers, extra_headers, kill_switch, enabled, execution_mode, tpm_limit, rpm_limit, session_tpm_limit, session_rpm_limit, agent_id, version, created_by, updated_by, identity_managed, (updated_at AT TIME ZONE 'UTC')::text AS updated_at FROM "LiteLLM_AgentsTable" WHERE agent_id = $1 FOR NO KEY UPDATE
) AS result
