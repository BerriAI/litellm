INSERT INTO "LiteLLM_WorkflowEvent" (event_id, run_id, event_type, step_name, data, sequence_number, created_at)
VALUES (gen_random_uuid(), $1, $2, $3, $4, $5::bigint::integer, NOW() AT TIME ZONE 'UTC')
ON CONFLICT DO NOTHING
RETURNING event_id, run_id, event_type, step_name, sequence_number,
          data AS "data: RawJson", created_at
