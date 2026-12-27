SELECT run_id, session_id, workflow_type, status, created_by, created_at, updated_at,
          input AS "input: RawJson", output AS "output: RawJson", metadata AS "metadata: RawJson",
          NULL::jsonb AS "events?: Json<Vec<WorkflowEvent>>"
FROM "LiteLLM_WorkflowRun"
WHERE ($1::text IS NULL OR workflow_type = $1)
  AND ($2::text[] IS NULL OR status = ANY($2))
  AND ($3::text IS NULL OR created_by = $3)
ORDER BY created_at DESC
LIMIT $4
