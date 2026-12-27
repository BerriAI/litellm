INSERT INTO "LiteLLM_WorkflowRun" (run_id, session_id, workflow_type, created_by, input, metadata, created_at, updated_at)
VALUES (gen_random_uuid(), gen_random_uuid(), $1, $2, $3, $4, NOW() AT TIME ZONE 'UTC', NOW() AT TIME ZONE 'UTC')
RETURNING run_id, session_id, workflow_type, status, created_by, created_at, updated_at,
          input AS "input: RawJson", output AS "output: RawJson", metadata AS "metadata: RawJson",
          NULL::jsonb AS "events?: Json<Vec<WorkflowEvent>>"
