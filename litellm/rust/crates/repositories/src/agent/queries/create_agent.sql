INSERT INTO "LiteLLM_AgentsTable" AS r ("agent_id", "agent_name", "litellm_params", "agent_card_params", "static_headers", "extra_headers", "kill_switch", "access_group_ids", "object_permission_id", "identity_managed", "enabled", "execution_mode", "tpm_limit", "rpm_limit", "session_tpm_limit", "session_rpm_limit", "created_at", "created_by", "updated_at", "updated_by")
SELECT CASE WHEN $1::jsonb ? 'agent_id' THEN v."agent_id" ELSE gen_random_uuid()::text END,
        v."agent_name",
        ($1::jsonb ->> 'litellm_params')::jsonb,
        ($1::jsonb ->> 'agent_card_params')::jsonb,
        CASE WHEN $1::jsonb ? 'static_headers' THEN ($1::jsonb ->> 'static_headers')::jsonb ELSE '{}'::jsonb END,
        CASE WHEN $1::jsonb ? 'extra_headers' THEN v."extra_headers" ELSE '{}' END,
        ($1::jsonb ->> 'kill_switch')::jsonb,
        CASE WHEN $1::jsonb ? 'access_group_ids' THEN v."access_group_ids" ELSE '{}' END,
        v."object_permission_id",
        CASE WHEN $1::jsonb ? 'identity_managed' THEN v."identity_managed" ELSE false END,
        CASE WHEN $1::jsonb ? 'enabled' THEN v."enabled" ELSE true END,
        CASE WHEN $1::jsonb ? 'execution_mode' THEN v."execution_mode" ELSE 'autonomous' END,
        v."tpm_limit",
        v."rpm_limit",
        v."session_tpm_limit",
        v."session_rpm_limit",
        CASE WHEN $1::jsonb ? 'created_at' THEN v."created_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."created_by",
        CASE WHEN $1::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."updated_by"
FROM jsonb_populate_record(NULL::"LiteLLM_AgentsTable", $1::jsonb) AS v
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
