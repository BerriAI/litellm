INSERT INTO "LiteLLM_WorkflowMessage" (message_id, run_id, role, content, session_id, sequence_number, created_at)
VALUES (gen_random_uuid(), $1, $2, $3, $4, $5::bigint::integer, NOW() AT TIME ZONE 'UTC')
ON CONFLICT DO NOTHING
RETURNING message_id, run_id, role, content, sequence_number, session_id, created_at
