INSERT INTO "LiteLLM_DailyTeamSpend" (
    id, team_id, date, api_key, model, model_group, custom_llm_provider,
    mcp_namespaced_tool_name, endpoint, ptu_flat_cost, created_at, updated_at
)
SELECT gen_random_uuid()::text, charge.team_id, $1, $2, $3, charge.model_name,
       '', '', '', charge.flat_cost,
       date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC',
       date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC'
FROM jsonb_to_recordset($4::jsonb) AS charge(team_id text, model_name text, flat_cost double precision)
ON CONFLICT (team_id, date, api_key, model, custom_llm_provider, mcp_namespaced_tool_name, endpoint)
DO UPDATE SET model_group = EXCLUDED.model_group,
              ptu_flat_cost = EXCLUDED.ptu_flat_cost,
              updated_at = EXCLUDED.updated_at
