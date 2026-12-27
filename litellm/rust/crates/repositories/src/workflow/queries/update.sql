UPDATE "LiteLLM_WorkflowRun"
SET status = COALESCE($2, status),
    output = COALESCE($3, output),
    metadata = COALESCE($4, metadata),
    updated_at = NOW() AT TIME ZONE 'UTC'
WHERE run_id = $1
RETURNING run_id, session_id, workflow_type, status, created_by, created_at, updated_at,
          input AS "input: RawJson", output AS "output: RawJson", metadata AS "metadata: RawJson",
          NULL::jsonb AS "events?: Json<Vec<WorkflowEvent>>"
