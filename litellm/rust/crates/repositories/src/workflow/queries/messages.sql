SELECT message_id, run_id, role, content, sequence_number, session_id, created_at
FROM "LiteLLM_WorkflowMessage"
WHERE run_id = $1
ORDER BY sequence_number
LIMIT $2
