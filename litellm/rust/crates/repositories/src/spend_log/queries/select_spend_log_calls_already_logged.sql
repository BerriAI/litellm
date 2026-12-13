SELECT call.position AS "position!"
FROM unnest($1::text[], $2::timestamp[]) WITH ORDINALITY AS call(litellm_call_id, start_time, position)
WHERE EXISTS (
    SELECT 1 FROM "LiteLLM_SpendLogs" AS log
    WHERE log.litellm_call_id = call.litellm_call_id
      AND log."startTime" - call.start_time BETWEEN interval '-1 millisecond' AND interval '1 millisecond'
)
