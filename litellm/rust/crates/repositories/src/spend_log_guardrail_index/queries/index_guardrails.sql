INSERT INTO "LiteLLM_SpendLogGuardrailIndex" (request_id, guardrail_id, policy_id, start_time)
SELECT request_id, guardrail_id, policy_id, start_time FROM jsonb_populate_recordset(NULL::"LiteLLM_SpendLogGuardrailIndex", $1)
ON CONFLICT DO NOTHING
