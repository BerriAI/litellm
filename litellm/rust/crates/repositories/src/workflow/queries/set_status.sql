UPDATE "LiteLLM_WorkflowRun" SET status = $2, updated_at = NOW() AT TIME ZONE 'UTC'
WHERE run_id = $1
RETURNING run_id
