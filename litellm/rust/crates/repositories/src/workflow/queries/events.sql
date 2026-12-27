SELECT event_id, run_id, event_type, step_name, sequence_number,
          data AS "data: RawJson", created_at
FROM "LiteLLM_WorkflowEvent"
WHERE run_id = $1
ORDER BY sequence_number
LIMIT $2
