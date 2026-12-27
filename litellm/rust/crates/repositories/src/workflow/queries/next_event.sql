SELECT COALESCE(MAX(sequence_number)::bigint + 1, 0) AS "next!"
FROM "LiteLLM_WorkflowEvent"
WHERE run_id = $1
