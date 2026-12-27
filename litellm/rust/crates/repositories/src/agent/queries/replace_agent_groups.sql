UPDATE "LiteLLM_AgentsTable" AS r
SET ("access_group_ids", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'access_group_ids' THEN v."access_group_ids" ELSE r."access_group_ids" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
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
