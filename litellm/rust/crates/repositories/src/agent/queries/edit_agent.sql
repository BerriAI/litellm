UPDATE "LiteLLM_AgentsTable" AS r
SET ("agent_name", "litellm_params", "agent_card_params", "static_headers", "extra_headers", "kill_switch", "access_group_ids", "object_permission_id", "identity_managed", "enabled", "execution_mode", "tpm_limit", "rpm_limit", "session_tpm_limit", "session_rpm_limit", "updated_at", "updated_by") = (
    SELECT CASE WHEN $2::jsonb ? 'agent_name' THEN v."agent_name" ELSE r."agent_name" END,
        CASE WHEN $2::jsonb ? 'litellm_params' THEN ($2::jsonb ->> 'litellm_params')::jsonb ELSE r."litellm_params" END,
        CASE WHEN $2::jsonb ? 'agent_card_params' THEN ($2::jsonb ->> 'agent_card_params')::jsonb ELSE r."agent_card_params" END,
        CASE WHEN $2::jsonb ? 'static_headers' THEN ($2::jsonb ->> 'static_headers')::jsonb ELSE r."static_headers" END,
        CASE WHEN $2::jsonb ? 'extra_headers' THEN v."extra_headers" ELSE r."extra_headers" END,
        CASE WHEN $2::jsonb ? 'kill_switch' THEN ($2::jsonb ->> 'kill_switch')::jsonb ELSE r."kill_switch" END,
        CASE WHEN $2::jsonb ? 'access_group_ids' THEN v."access_group_ids" ELSE r."access_group_ids" END,
        CASE WHEN $2::jsonb ? 'object_permission_id' THEN v."object_permission_id" ELSE r."object_permission_id" END,
        CASE WHEN $2::jsonb ? 'identity_managed' THEN v."identity_managed" ELSE r."identity_managed" END,
        CASE WHEN $2::jsonb ? 'enabled' THEN v."enabled" ELSE r."enabled" END,
        CASE WHEN $2::jsonb ? 'execution_mode' THEN v."execution_mode" ELSE r."execution_mode" END,
        CASE WHEN $2::jsonb ? 'tpm_limit' THEN v."tpm_limit" ELSE r."tpm_limit" END,
        CASE WHEN $2::jsonb ? 'rpm_limit' THEN v."rpm_limit" ELSE r."rpm_limit" END,
        CASE WHEN $2::jsonb ? 'session_tpm_limit' THEN v."session_tpm_limit" ELSE r."session_tpm_limit" END,
        CASE WHEN $2::jsonb ? 'session_rpm_limit' THEN v."session_rpm_limit" ELSE r."session_rpm_limit" END,
        CASE WHEN $2::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END
    FROM jsonb_populate_record(NULL::"LiteLLM_AgentsTable", $2::jsonb) AS v
)
WHERE r."agent_id" = $1
RETURNING (to_jsonb(r) - 'version') || jsonb_build_object(
    'litellm_params', r."litellm_params"::text,
    'agent_card_params', r."agent_card_params"::text,
    'static_headers', r."static_headers"::text,
    'extra_headers', COALESCE(to_jsonb(r."extra_headers"), '[]'::jsonb),
    'kill_switch', r."kill_switch"::text,
    'agent_access_groups', COALESCE(to_jsonb(r."agent_access_groups"), '[]'::jsonb),
    'access_group_ids', COALESCE(to_jsonb(r."access_group_ids"), '[]'::jsonb),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
