SELECT run_id, session_id, workflow_type, status, created_by, created_at, updated_at,
          input AS "input: RawJson", output AS "output: RawJson", metadata AS "metadata: RawJson",
          CASE WHEN $2 THEN (
              SELECT COALESCE(jsonb_agg(latest), '[]'::jsonb)
              FROM (
                  SELECT event_id, run_id, event_type, step_name, sequence_number, data, created_at
                  FROM "LiteLLM_WorkflowEvent"
                  WHERE run_id = r.run_id
                  ORDER BY sequence_number DESC
                  LIMIT 1
              ) AS latest
          ) END AS "events?: Json<Vec<WorkflowEvent>>"
FROM "LiteLLM_WorkflowRun" AS r
WHERE r.run_id = $1
